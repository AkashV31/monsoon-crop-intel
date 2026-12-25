"""Phase 3: features -> baselines -> ML / ARIMA backtest -> results table -> state clustering.

Run with ``python -m models.run_phase3``. Writes:
  * analytics.model_features, analytics.model_backtest, analytics.state_clusters (DuckDB)
  * docs/results/*.csv|md (results tables) and docs/figures/phase3_*.png
  * models/artifacts/*.joblib (final models refit on all years; the API serves the tuned one from Phase 4)
"""

from __future__ import annotations

import json
import logging

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance

from common import viz
from common.config import PROJECT_ROOT, get_settings
from common.logging_setup import setup_logging
from models.arima import arima_forecasts
from models.backtest import ML_MODELS, backtest, eligible
from models.clustering import cluster_states, state_profiles
from models.estimators import make_model
from models.metrics import bootstrap_mape_diff, full_score
from pipelines import warehouse
from pipelines.features import CATEGORICAL_FEATURES, HISTORY_FEATURES, NUMERIC_FEATURES, TARGET, build_features

log = logging.getLogger(__name__)

LABELS = {"pred_persistence": "Naive: last year", "pred_trend": "Naive: causal trend",
          "pred_ridge": "Ridge regression", "pred_random_forest": "Random forest",
          "pred_xgboost": "XGBoost", "pred_arima": "ARIMA (per series)",
          "pred_arimax": "ARIMAX (+ monsoon)",
          "pred_random_forest_norain": "Random forest, no rain features",
          "pred_xgboost_norain": "XGBoost, no rain features"}
BASELINES = ["pred_persistence", "pred_trend"]


def _dirs() -> tuple:
    m = get_settings()["modeling"]
    res, art, fig = PROJECT_ROOT / m["results_dir"], PROJECT_ROOT / m["artifacts_dir"], PROJECT_ROOT / "docs/figures"
    for d in (res, art, fig):
        d.mkdir(parents=True, exist_ok=True)
    return res, art, fig


def results_table(pred: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    """Metrics for every model on the common test set, with bootstrap CIs vs both naive baselines."""
    rows = []
    for col in LABELS:
        r = {"model": LABELS[col], **full_score(pred, col)}
        for base in BASELINES:
            if col != base:
                d, lo, hi = bootstrap_mape_diff(pred, col, base, "series", reps, seed)
                tag = "last_year" if base == "pred_persistence" else "trend"
                r[f"dMAPE_vs_{tag}"], r[f"dMAPE_vs_{tag}_CI"] = d, f"[{lo:+.1f}, {hi:+.1f}]"
        rows.append(r)
    return pd.DataFrame(rows)


def rain_ablation(pred: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    """Paired comparison of each tree model with vs without rainfall features (all rows and deficient years)."""
    rows = []
    for name in ("random_forest", "xgboost"):
        for label, g in (("All test rows", pred), ("Deficient monsoon", pred[pred["deficit_flag"] == 1])):
            d, lo, hi = bootstrap_mape_diff(g, f"pred_{name}", f"pred_{name}_norain", "series", reps, seed)
            rows.append({"model": LABELS[f"pred_{name}"], "subset": label, "n": len(g),
                         "MAPE_with_rain": full_score(g, f"pred_{name}")["MAPE"],
                         "MAPE_without_rain": full_score(g, f"pred_{name}_norain")["MAPE"],
                         "dMAPE": d, "CI95": f"[{lo:+.1f}, {hi:+.1f}]"})
    return pd.DataFrame(rows)


def subset_table(pred: pd.DataFrame) -> pd.DataFrame:
    """MAPE / MdAPE in sub-populations: deficient monsoons, low-confidence rain excluded, by crop."""
    subsets = {"All test rows": pred,
               "Deficient monsoon (<= -20%)": pred[pred["deficit_flag"] == 1],
               "Normal or wetter": pred[pred["deficit_flag"] == 0],
               "Excluding low-confidence rain": pred[~pred["rain_low_confidence"]]}
    for crop, g in pred.groupby("crop"):
        subsets[f"Crop: {crop}"] = g
    rows = []
    for name, g in subsets.items():
        row = {"subset": name, "n": len(g)}
        for col in LABELS:
            row[LABELS[col]] = full_score(g, col)["MAPE"]
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    """Small dependency-free markdown table writer."""
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def importance(df: pd.DataFrame, first_test: int, seed: int) -> pd.DataFrame:
    """Permutation importance of the XGBoost model: fit on years < first test year, score on test years."""
    data = eligible(df)
    feats = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train, test = data[data["crop_year"] < first_test], data[data["crop_year"] >= first_test]
    model = make_model("xgboost").fit(train[feats], train[TARGET])
    imp = permutation_importance(model, test[feats], test[TARGET], scoring="neg_mean_absolute_error",
                                 n_repeats=30, random_state=seed)
    return (pd.DataFrame({"feature": feats, "mae_increase": imp.importances_mean, "sd": imp.importances_std})
            .sort_values("mae_increase", ascending=False))


def figures(table: pd.DataFrame, pred: pd.DataFrame, imp: pd.DataFrame, clusters: pd.DataFrame,
            sil: pd.DataFrame, fig_dir) -> None:
    """Phase 3 charts (static PNGs for the README)."""
    viz.apply()

    # 1. MAPE by model, naive baselines in neutral grey
    t = table.sort_values("MAPE", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    colors = [viz.NEUTRAL if m.startswith("Naive") else viz.SERIES[0] for m in t["model"]]
    ax.barh(t["model"], t["MAPE"], color=colors, height=0.6)
    for y, (v, md) in enumerate(zip(t["MAPE"], t["MdAPE"], strict=True)):
        ax.text(v + 0.2, y, f"{v:.1f}%  (median {md:.1f}%)", va="center", fontsize=8.5, color=viz.INK)
    ax.set_xlabel("MAPE, %  (lower is better)")
    ax.set_xlim(0, t["MAPE"].max() * 1.35)
    ax.grid(axis="y", visible=False)
    viz.titles(ax, "Forecast error by model, 2015–2022 backtest",
               "Grey = naive baselines. Each year forecast using only earlier years. 2020 untestable (no rain data).")
    fig.tight_layout()
    fig.savefig(fig_dir / "phase3_model_mape.png", bbox_inches="tight")
    plt.close(fig)

    # 2. MAPE per test year: two baselines vs best ML model
    best = table[~table["model"].str.startswith("Naive")].sort_values("MAPE").iloc[0]["model"]
    best_col = {v: k for k, v in LABELS.items()}[best]
    cols = ["pred_persistence", "pred_trend", best_col]
    by_year = pred.groupby("crop_year").apply(
        lambda g: pd.Series({c: full_score(g, c)["MAPE"] for c in cols}), include_groups=False)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, c in enumerate(cols):
        ax.plot(by_year.index, by_year[c], marker="o", color=viz.SERIES[i], label=LABELS[c])
    ax.set_xticks(by_year.index)
    ax.set_ylabel("MAPE, %")
    ax.set_ylim(0, by_year.max().max() * 1.15)
    ax.legend(loc="upper left", ncols=3)
    viz.titles(ax, "Error by forecast year", f"{best} vs the two naive baselines. Gaps between lines are small "
               "relative to year-to-year swings.")
    fig.tight_layout()
    fig.savefig(fig_dir / "phase3_mape_by_year.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Permutation importance
    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(top["feature"], top["mae_increase"], xerr=top["sd"], color=viz.SERIES[0], height=0.6,
            error_kw={"ecolor": viz.INK_2, "lw": 0.8})
    ax.axvline(0, color=viz.AXIS, lw=0.8)
    ax.set_xlabel("Increase in MAE of log-anomaly when feature is shuffled")
    ax.grid(axis="y", visible=False)
    viz.titles(ax, "What the XGBoost model relies on",
               "Permutation importance on 2015–2022 (model fitted on 2002–2014). Bar = ±1 SD over 30 shuffles.")
    fig.tight_layout()
    fig.savefig(fig_dir / "phase3_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Clusters: silhouette by k + PCA map
    cols_x = [c for c in clusters.columns if c not in ("state", "cluster")]
    xs = (clusters[cols_x] - clusters[cols_x].mean()) / clusters[cols_x].std()
    pcs = PCA(n_components=2, random_state=0).fit(xs)
    xy = pcs.transform(xs)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 2.2]})
    a1.plot(sil["k"], sil["silhouette"], marker="o", color=viz.SERIES[0])
    a1.set_xlabel("k (number of clusters)")
    a1.set_ylabel("Silhouette score")
    a1.set_ylim(0, max(0.6, sil["silhouette"].max() * 1.2))
    a1.set_title("Silhouette by k")
    for c in sorted(clusters["cluster"].unique()):
        m = clusters["cluster"] == c
        a2.scatter(xy[m, 0], xy[m, 1], s=40, color=viz.SERIES[c], label=f"Cluster {c}")
        for (x, y), s in zip(xy[m], clusters.loc[m, "state"], strict=True):
            a2.annotate(s, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=viz.INK_2)
    a2.set_xlabel(f"PC1 ({pcs.explained_variance_ratio_[0]:.0%} of variance)")
    a2.set_ylabel(f"PC2 ({pcs.explained_variance_ratio_[1]:.0%})")
    a2.legend(loc="best")
    a2.set_title("States in profile space (PCA projection)")
    top_ = viz.fig_titles(fig, "K-Means clustering of states",
                          "Features: monsoon normal & variability, kharif crop mix, rain sensitivity, yield volatility.")
    fig.tight_layout(rect=(0, 0, 1, top_))
    fig.savefig(fig_dir / "phase3_state_clusters.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run the full Phase 3 workflow."""
    setup_logging()
    s = get_settings()
    m = s["modeling"]
    seed = m["random_seed"]
    test_years = list(range(m["test_years"][0], m["test_years"][1] + 1))
    res_dir, art_dir, fig_dir = _dirs()

    con = warehouse.connect()
    df = build_features(con)
    df["series"] = df["state"] + " | " + df["crop"]

    pred = backtest(df, test_years)
    # Ablation: same tree models without any rainfall input. Does rain add skill beyond history?
    norain = backtest(df, test_years, models=["random_forest", "xgboost"], numeric_features=HISTORY_FEATURES,
                      suffix="_norain")
    pred = pred.merge(norain[["state", "crop", "crop_year", "pred_random_forest_norain", "pred_xgboost_norain"]],
                      on=["state", "crop", "crop_year"])
    all_years = con.execute("SELECT state, crop, crop_year, yield_t_ha, monsoon_departure_pct AS monsoon_dep_pct "
                            "FROM analytics.state_crop_year WHERE NOT unit_suspect AND yield_t_ha > 0").df()
    arima = arima_forecasts(pred, test_years, m["arima_orders"], m["arima_min_obs"], all_years)
    pred = pred.merge(arima, on=["state", "crop", "crop_year"], how="left")
    n_all = len(pred)
    pred = pred.dropna(subset=[c for c in LABELS]).reset_index(drop=True)
    log.info("Common test set: %d of %d rows have every model's forecast", len(pred), n_all)

    table = results_table(pred, m["bootstrap_reps"], seed)
    ablation = rain_ablation(pred, m["bootstrap_reps"], seed)
    subsets = subset_table(pred)
    imp = importance(df, test_years[0], seed)
    profiles = state_profiles(con, df)
    clusters, sil, scaler, km = cluster_states(profiles)

    # Persist
    warehouse.write_table(con, "analytics", "model_features", df)
    keep = ["state", "crop", "crop_year", "area_ha", "yield_t_ha", "monsoon_dep_pct", "deficit_flag",
            "rain_low_confidence"] + list(LABELS)
    warehouse.write_table(con, "analytics", "model_backtest", pred[keep])
    warehouse.write_table(con, "analytics", "state_clusters", clusters)
    con.close()

    table.to_csv(res_dir / "phase3_results.csv", index=False)
    subsets.to_csv(res_dir / "phase3_subsets.csv", index=False)
    ablation.to_csv(res_dir / "phase3_rain_ablation.csv", index=False)
    imp.to_csv(res_dir / "phase3_feature_importance.csv", index=False)
    sil.to_csv(res_dir / "phase3_silhouette.csv", index=False)
    clusters.to_csv(res_dir / "phase3_state_clusters.csv", index=False)
    years = sorted(pred["crop_year"].unique())
    md = [f"# Phase 3 results\n\nExpanding-window backtest, test years {years} "
          f"({len(pred)} state-crop-years, {pred['series'].nunique()} series). "
          "dMAPE = model MAPE minus baseline MAPE (percentage points, negative = better), "
          f"95% CI from a {m['bootstrap_reps']}-rep cluster bootstrap over series.\n",
          markdown(table.round(3)), "\n## MAPE (%) by subset\n", markdown(subsets.round(1), ".1f"),
          "\n## Silhouette by k\n", markdown(sil.round(3)),
          "\n## State clusters\n", markdown(clusters.round(2), ".2f")]
    (res_dir / "phase3_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Final models refit on every eligible year, for the API.
    data = eligible(df)
    feats = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    for name in ML_MODELS:
        joblib.dump(make_model(name).fit(data[feats], data[TARGET]), art_dir / f"{name}_yield.joblib")
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": [c for c in profiles.columns if c != "state"]},
                art_dir / "state_kmeans.joblib")
    meta = {"features": feats, "target": TARGET, "train_years": [int(data.crop_year.min()), int(data.crop_year.max())],
            "backtest": table.set_index("model")[["MAE", "RMSE", "MAPE", "MdAPE"]].round(4).to_dict("index")}
    (art_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    figures(table, pred, imp, clusters, sil, fig_dir)
    print(table.round(3).to_string(index=False))
    print(subsets.round(1).to_string(index=False))
    print(ablation.round(2).to_string(index=False))
    print(imp.round(4).to_string(index=False))
    print(sil.round(3).to_string(index=False))
    print(clusters.sort_values("cluster").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
