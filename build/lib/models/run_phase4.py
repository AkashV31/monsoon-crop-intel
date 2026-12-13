"""Phase 4: GA vs grid vs random tuning of XGBoost, PyTorch LSTM, fuzzy drought risk score.

Run with ``python -m models.run_phase4`` (add ``--reuse-tuning`` to skip the ~15 min search and
reuse docs/results/phase4_tuning_history.csv). Requires Phase 3 to have run (analytics.model_backtest).
"""

from __future__ import annotations

import argparse
import json
import logging

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import viz
from common.config import PROJECT_ROOT, get_settings
from common.logging_setup import setup_logging
from models.backtest import backtest, eligible
from models.estimators import make_model
from models.fuzzy_drought import FuzzyDroughtModel, membership, risk_band
from models.lstm import LSTMForecaster, lstm_backtest
from models.metrics import bootstrap_mape_diff, full_score
from models.run_phase3 import markdown
from models.tuning import best_params, run_all
from pipelines import warehouse
from pipelines.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_features, monthly_departures

log = logging.getLogger(__name__)

LABELS = {"pred_persistence": "Naive: last year", "pred_trend": "Naive: causal trend",
          "pred_random_forest": "Random forest (Phase 3)", "pred_xgboost": "XGBoost, Phase 3 defaults",
          "pred_xgb_grid": "XGBoost, grid-search tuned", "pred_xgb_random": "XGBoost, random-search tuned",
          "pred_xgb_genetic": "XGBoost, GA tuned", "pred_lstm": "LSTM (PyTorch, 5-seed ensemble)"}
METHOD_COLOR = {"grid": 1, "random": 2, "genetic": 0}


def _years(pair: list[int]) -> list[int]:
    return list(range(pair[0], pair[1] + 1))


# ---------------------------------------------------------------- tuning
def tuning(df: pd.DataFrame, res_dir, reuse: bool) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Run (or reload) the three searches; return the history and each method's best parameters."""
    path = res_dir / "phase4_tuning_history.csv"
    if reuse and path.exists():
        hist = pd.read_csv(path)
        log.info("Reusing tuning history from %s", path)
    else:
        hist = pd.concat(run_all(df).values(), ignore_index=True)
        hist.to_csv(path, index=False)
    best = {m: best_params(hist[hist["method"] == m]) for m in ("grid", "random", "genetic")}
    return hist, best


def tuning_summary(hist: pd.DataFrame, budget: int) -> pd.DataFrame:
    """Best validation MAPE per method, and how many evaluations each needed to get within 0.1 pp of it."""
    rows = []
    overall = hist.loc[hist["method"] != "default", "score"].min()
    for m, h in hist.groupby("method"):
        h = h.sort_values("evaluation")
        best = h["score"].min()
        hit = h.loc[h["best_so_far"] <= overall + 0.1, "evaluation"]
        rows.append({"method": m, "evaluations": len(h), "best_val_MAPE": best,
                     "evals_to_within_0.1pp_of_overall_best": int(hit.iloc[0]) if len(hit) else None,
                     "best_after_50": h.loc[h["evaluation"] <= 50, "score"].min()})
    out = pd.DataFrame(rows)
    out.attrs["budget"] = budget
    return out


# ---------------------------------------------------------------- fuzzy
def causal_sensitivity(features: pd.DataFrame, before: int | None) -> pd.Series:
    """Per-state Spearman rho of yield anomaly vs seasonal departure, using years < ``before`` only."""
    f = features[features["has_rain"]]
    if before is not None:
        f = f[f["crop_year"] < before]
    rho = {s: spearmanr(g["monsoon_dep_pct"], g["target_log_anom"]).statistic
           for s, g in f.groupby("state") if len(g) >= 15}
    return pd.Series(rho, name="sensitivity")


def fuzzy_inputs(con) -> pd.DataFrame:
    """State-year seasonal departure and worst Jun-Sep month departure."""
    seasonal = con.execute("SELECT state, year, monsoon_departure_pct AS seasonal_dep, rain_low_confidence "
                           "FROM analytics.state_monsoon_rain WHERE monsoon_departure_pct IS NOT NULL").df()
    monthly = monthly_departures(con)
    monthly["worst_month_dep"] = monthly[["jun_dep_pct", "jul_dep_pct", "aug_dep_pct", "sep_dep_pct"]].min(axis=1)
    return seasonal.merge(monthly[["state", "year", "worst_month_dep"]], on=["state", "year"], how="inner")


def drought_table(con, model: FuzzyDroughtModel, sensitivity: pd.Series) -> pd.DataFrame:
    """Risk score for every state-year with rainfall (the API's drought endpoint reads this)."""
    x = fuzzy_inputs(con)
    default = float(sensitivity.median())
    x["sensitivity"] = x["state"].map(sensitivity)
    x["sensitivity_imputed"] = x["sensitivity"].isna()
    x["sensitivity"] = x["sensitivity"].fillna(default)
    x["risk_score"] = model.score_many(x["seasonal_dep"].clip(-100, 150), x["worst_month_dep"].clip(-100, 150),
                                       x["sensitivity"])
    x["risk_band"] = x["risk_score"].map(risk_band)
    return x.sort_values(["state", "year"]).reset_index(drop=True)


def fuzzy_validation(df: pd.DataFrame, con, model: FuzzyDroughtModel, test_years: list[int]) -> tuple:
    """Does the fuzzy score separate yield-loss years better than raw rainfall departure?

    Sensitivity is computed from years before the first test year only (no peeking).
    Returns (metric table, per-band table, scored rows).
    """
    thr = get_settings()["fuzzy_drought"]["loss_threshold_log"]
    risk = drought_table(con, model, causal_sensitivity(df, test_years[0]))
    rows = df[df["crop_year"].isin(test_years) & df["has_rain"]].merge(
        risk, left_on=["state", "crop_year"], right_on=["state", "year"], how="inner")
    rows["loss"] = (rows[TARGET] <= thr).astype(int)
    scores = {"Fuzzy risk score": rows["risk_score"],
              "Seasonal departure (negated)": -rows["seasonal_dep"],
              "Worst-month departure (negated)": -rows["worst_month_dep"]}
    metrics = []
    for name, s in scores.items():
        rho = spearmanr(s, rows[TARGET]).statistic
        metrics.append({"signal": name, "n": len(rows), "loss_events": int(rows["loss"].sum()),
                        "AUC_yield_loss": roc_auc_score(rows["loss"], s), "spearman_vs_anomaly": rho})
    bands = (rows.groupby("risk_band", observed=True)
             .agg(n=("loss", "size"), loss_rate=("loss", "mean"), median_anomaly_pct=(TARGET, "median"))
             .reindex(["low", "moderate", "high", "severe"]).reset_index())
    bands["median_anomaly_pct"] = 100 * (np.exp(bands["median_anomaly_pct"]) - 1)
    return pd.DataFrame(metrics), bands, rows


# ---------------------------------------------------------------- comparison
def comparison(pred: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    """Metrics on the common test rows with bootstrap CIs vs last-year persistence and vs random forest."""
    rows = []
    for col, label in LABELS.items():
        r = {"model": label, **full_score(pred, col)}
        for base, tag in (("pred_persistence", "last_year"), ("pred_random_forest", "RF")):
            if col != base:
                d, lo, hi = bootstrap_mape_diff(pred, col, base, "series", reps, seed)
                r[f"dMAPE_vs_{tag}"], r[f"dMAPE_vs_{tag}_CI"] = d, f"[{lo:+.1f}, {hi:+.1f}]"
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def figures(hist, comp, lstm_curves, fuzzy_model, bands, metrics, fig_dir) -> None:
    """Draw and save the Phase 4 charts (tuning convergence, model comparison, LSTM, fuzzy)."""
    viz.apply()

    # 1. Tuning convergence
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for m in ("grid", "random", "genetic"):
        h = hist[hist["method"] == m].sort_values("evaluation")
        label = {"grid": "Grid search", "random": "Random search", "genetic": "Genetic algorithm"}[m]
        ax.step(h["evaluation"], h["best_so_far"], where="post", color=viz.SERIES[METHOD_COLOR[m]], label=label)
    d = hist.loc[hist["method"] == "default", "score"].iloc[0]
    ax.axhline(d, color=viz.NEUTRAL, lw=1, ls="--")
    ax.text(hist["evaluation"].max(), d, "Phase 3 defaults", ha="right", va="bottom", fontsize=8.5, color=viz.INK_2)
    ax.set_xlabel("Model evaluations (each = 4-fold backtest on 2011–2014)")
    ax.set_ylabel("Best validation MAPE so far, %")
    ax.legend(loc="upper right")
    viz.titles(ax, "Hyper-parameter search: best score vs evaluations spent", "Same budget for every method; "
               "lower is better. Test years 2015–2022 never used here.")
    fig.tight_layout()
    fig.savefig(fig_dir / "phase4_tuning_convergence.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Model comparison on the shared test rows
    t = comp.sort_values("MAPE", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    colors = [viz.NEUTRAL if m.startswith("Naive") else (viz.SERIES[1] if m.startswith("LSTM") else viz.SERIES[0])
              for m in t["model"]]
    ax.barh(t["model"], t["MAPE"], color=colors, height=0.6)
    for y, (v, md) in enumerate(zip(t["MAPE"], t["MdAPE"], strict=True)):
        ax.text(v + 0.2, y, f"{v:.1f}%  (median {md:.1f}%)", va="center", fontsize=8.5, color=viz.INK)
    ax.set_xlim(0, t["MAPE"].max() * 1.35)
    ax.set_xlabel("MAPE, %  (lower is better)")
    ax.grid(axis="y", visible=False)
    viz.titles(ax, "Phase 4 models on the same 2015–2022 test rows",
               "Grey = naive baselines, orange = LSTM. Identical folds, target and rows for every model.")
    fig.tight_layout()
    fig.savefig(fig_dir / "phase4_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Fuzzy membership functions
    c = get_settings()["fuzzy_drought"]
    panels = [("seasonal_departure", "Seasonal departure, %", np.linspace(-100, 150, 501)),
              ("worst_month_departure", "Worst-month departure, %", np.linspace(-100, 150, 501)),
              ("sensitivity", "State rain sensitivity (ρ)", np.linspace(-1, 1, 401)),
              ("risk", "Drought risk score", np.linspace(0, 100, 401))]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, (key, xlabel, xs) in zip(axes, panels, strict=True):
        for i, (term, pts) in enumerate(c[key].items()):
            ax.plot(xs, membership(xs, pts), color=viz.SERIES[i], label=term.replace("_", " "))
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.02, 1.25)
        ax.legend(loc="upper center", ncols=2, fontsize=7.5)
    axes[0].set_ylabel("Membership")
    top = viz.fig_titles(fig, "Fuzzy drought-risk system: membership functions",
                         f"{len(c['rules'])} rules, {c['inference'].replace('_', '-')} inference, centroid defuzzification. "
                         "Input sets sum to 1 at every point. All shapes from config.")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(fig_dir / "phase4_fuzzy_memberships.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Fuzzy response curve + validation
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    xs = np.linspace(-70, 50, 121)
    for i, (sens, wm) in enumerate(((0.4, 0), (0.4, -50), (0.0, -50))):
        ys = fuzzy_model.score_many(xs, np.minimum(xs, 0) + wm if wm else xs, np.full_like(xs, sens))
        a1.plot(xs, ys, color=viz.SERIES[i],
                label=f"ρ = {sens:.1f}, " + ("no dry spell" if wm == 0 else f"worst month {wm}% lower"))
    a1.set_xlabel("Seasonal rainfall departure, %")
    a1.set_ylabel("Risk score (0–100)")
    a1.set_ylim(0, 100)
    a1.legend(loc="upper right", fontsize=8)
    a1.set_title("Risk rises with deficit, dry spells and sensitivity")
    b = bands.dropna(subset=["n"])
    a2.bar(b["risk_band"], 100 * b["loss_rate"], color=viz.SERIES[0], width=0.6)
    for x, (lr, n) in enumerate(zip(b["loss_rate"], b["n"], strict=True)):
        a2.text(x, 100 * lr + 1, f"{100 * lr:.0f}%\n(n={int(n)})", ha="center", va="bottom", fontsize=8.5)
    a2.set_ylabel("Share of crop-years with yield ≥10% below trend")
    a2.set_ylim(0, max(60, 100 * b["loss_rate"].max() * 1.35))
    auc = metrics.set_index("signal")["AUC_yield_loss"]
    a2.set_title(f"Validation 2015–2022: AUC {auc.iloc[0]:.2f} vs {auc.iloc[1]:.2f} for raw departure")
    a2.grid(axis="x", visible=False)
    top = viz.fig_titles(fig, "Fuzzy drought-risk score",
                         "Right: realised yield-loss rate by risk band, sensitivity estimated on pre-2015 years only.")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(fig_dir / "phase4_fuzzy_validation.png", bbox_inches="tight")
    plt.close(fig)

    # 5. LSTM learning curves
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for i, (_, g) in enumerate(lstm_curves.groupby("seed")):
        ax.plot(g["epoch"], g["val_mse"], color=viz.SERIES[0], alpha=0.35 + 0.1 * i, lw=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE (log anomaly)")
    viz.titles(ax, "LSTM validation loss, 2011–2014", "One line per seed. Trained on 2002–2010; the median "
               "early-stopping epoch is reused for every test fold.")
    fig.tight_layout()
    fig.savefig(fig_dir / "phase4_lstm_curves.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    """Run Phase 4: tuning comparison, LSTM, fuzzy drought risk; save results and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-tuning", action="store_true", help="reuse the saved tuning history")
    args = parser.parse_args()
    setup_logging()
    s = get_settings()
    m = s["modeling"]
    seed, reps = m["random_seed"], m["bootstrap_reps"]
    test_years, val_years = _years(m["test_years"]), _years(m["validation_years"])
    res_dir, art_dir, fig_dir = (PROJECT_ROOT / m["results_dir"], PROJECT_ROOT / m["artifacts_dir"],
                                 PROJECT_ROOT / "docs/figures")

    con = warehouse.connect()
    df = build_features(con)
    df["series"] = df["state"] + " | " + df["crop"]
    keys = ["state", "crop", "crop_year"]
    pred = con.execute("SELECT * FROM analytics.model_backtest").df()
    pred["series"] = pred["state"] + " | " + pred["crop"]

    # 4a. tuning
    hist, best = tuning(df, res_dir, args.reuse_tuning)
    summary = tuning_summary(hist, s["tuning"]["budget"])
    for method, params in best.items():
        p = backtest(df, test_years, models=["xgboost"], params={"xgboost": params})
        pred = pred.merge(p[keys + ["pred_xgboost"]].rename(columns={"pred_xgboost": f"pred_xgb_{method}"}), on=keys)

    # 4b. LSTM
    yields = con.execute("SELECT state, crop, crop_year, yield_t_ha FROM analytics.state_crop_year "
                         "WHERE NOT unit_suspect AND yield_t_ha > 0").df()
    rain = con.execute("SELECT state, year, monsoon_departure_pct AS monsoon_dep_pct "
                       "FROM analytics.state_monsoon_rain").df().merge(monthly_departures(con),
                                                                       on=["state", "year"], how="outer")
    forecaster = LSTMForecaster(df["crop"].unique().tolist(), df["state"].unique().tolist(), yields, rain)
    epochs, curves = forecaster.choose_epochs(df, val_years)
    pred = pred.merge(lstm_backtest(df, test_years, forecaster, epochs), on=keys)
    log.info("Phase 4 comparison rows: %d", len(pred))

    comp = comparison(pred, reps, seed)
    tuned = []
    for method in ("grid", "random", "genetic"):
        d, lo, hi = bootstrap_mape_diff(pred, f"pred_xgb_{method}", "pred_xgboost", "series", reps, seed)
        tuned.append({"method": method, "val_MAPE": summary.set_index("method").loc[method, "best_val_MAPE"],
                      "test_MAPE": full_score(pred, f"pred_xgb_{method}")["MAPE"],
                      "test_dMAPE_vs_default": d, "CI95": f"[{lo:+.1f}, {hi:+.1f}]", **best[method]})
    tuned = pd.DataFrame(tuned)

    # 4c. fuzzy drought risk
    fuzzy = FuzzyDroughtModel.from_config()
    metrics, bands, _ = fuzzy_validation(df, con, fuzzy, test_years)
    risk = drought_table(con, fuzzy, causal_sensitivity(df, None))
    warehouse.write_table(con, "analytics", "drought_risk", risk)
    warehouse.write_table(con, "analytics", "model_backtest_phase4", pred)
    con.close()

    # persist results + artifacts
    summary.to_csv(res_dir / "phase4_tuning_summary.csv", index=False)
    tuned.to_csv(res_dir / "phase4_tuned_xgboost.csv", index=False)
    comp.to_csv(res_dir / "phase4_results.csv", index=False)
    metrics.to_csv(res_dir / "phase4_fuzzy_validation.csv", index=False)
    bands.to_csv(res_dir / "phase4_fuzzy_bands.csv", index=False)
    curves.to_csv(res_dir / "phase4_lstm_curves.csv", index=False)
    md = ["# Phase 4 results\n", f"Common test rows: {len(pred)} (2015–2022 backtest, 2020 untestable). "
          f"LSTM epochs chosen on validation years: {epochs}.\n", "## Model comparison\n", markdown(comp.round(3)),
          f"\n## Tuning (budget = {s['tuning']['budget']} evaluations each)\n", markdown(summary.round(3)),
          "\n### Tuned parameters and test performance\n", markdown(tuned.round(4), ".4f"),
          "\n## Fuzzy drought risk validation\n", markdown(metrics.round(3)), "\n", markdown(bands.round(3))]
    (res_dir / "phase4_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # The tuned model shipped to the API is chosen by *validation* score, never by test score.
    winner = summary.set_index("method").drop(index="default")["best_val_MAPE"].idxmin()
    data = eligible(df)
    feats = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    joblib.dump(make_model("xgboost", best[winner]).fit(data[feats], data[TARGET]), art_dir / "xgboost_tuned_yield.joblib")
    forecaster.fit(data, epochs)
    torch.save({"state_dicts": [mm.state_dict() for mm in forecaster.models], "epochs": epochs,
                "crop_idx": forecaster.crop_idx, "state_idx": forecaster.state_idx}, art_dir / "lstm_yield.pt")
    (art_dir / "tuned_params.json").write_text(json.dumps({"chosen_by_validation": winner, **best}, indent=2),
                                               encoding="utf-8")

    figures(hist, comp, curves, fuzzy, bands, metrics, fig_dir)
    for frame in (comp, summary, tuned, metrics, bands):
        print(frame.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
