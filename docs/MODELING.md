# Phase 3 — Features, baselines and models

Re-run everything with `make phase3` (or `python -m models.run_phase3`, about 5 minutes).
All tables come from [docs/results/](results/) and are regenerated on every run; nothing here is typed in by hand
except the interpretation.

## Forecasting task
* **Unit:** state × kharif crop × crop year (8 crops; series must average ≥ 10,000 ha; `unit_suspect` rows dropped).
* **When:** end of the year-t monsoon (October). Known: year-t rainfall, yields up to t−1. Not known: year-t yield.
* **Target:** `log(yield_t) − log(causal trend forecast_t)`. The trend is a log-linear fit on at most the
  previous 10 years, **only years before t** (fixes the Phase 2 leak where trends used all years).
  Forecast = trend × exp(predicted anomaly).

## Features ([pipelines/features.py](../pipelines/features.py))
| Group | Features |
|---|---|
| Yield history (causal) | `trend_slope`, `lag1_gap` / `lag2_gap` (last years' log yield vs this year's trend), `hist_resid_sd`, `n_history` |
| Rainfall, year t | seasonal departure %, Jun/Jul/Aug/Sep departures % from monthly normals, deficient flag (≤ −20 %) |
| Rainfall, year t−1 | seasonal departure % (2020 missing → median-imputed for 2021) |
| Categorical | crop, state (one-hot) |

A unit test checks that changing future yields never changes a row's features (`tests/test_features.py`).

## Validation
Expanding window: for each test year T in 2015–2022, every model is refit on all rows with year < T and
predicts year T. 2020 has no rainfall data, so it is not testable (2021 is tested; its previous-year rain is imputed).
2011–2014 are reserved for hyper-parameter tuning in Phase 4; Phase 3 uses fixed, configured hyper-parameters.
Metrics: MAE and RMSE (t/ha), MAPE, median APE, and area-weighted APE (= production error ÷ production).
Model-vs-baseline differences use a paired bootstrap that resamples whole state-crop series (2,000 reps).

## Results
See the README table and [results/phase3_results.md](results/phase3_results.md) for every number.

### Findings to state plainly
1. **Random forest is the best Phase 3 model** (Phase 4's tuned XGBoost, 18.2 %, is the one served) (MAPE 18.5 %, area-weighted 11.8 %). It beats the causal-trend baseline
   significantly (−1.9 pp, CI [−3.0, −0.7]) but **not** last year's yield (−1.0 pp, CI [−2.5, +0.5]).
2. **Rainfall adds no significant skill in pooled models.** Removing all rain features: RF 18.8 % (Δ −0.3 pp,
   CI [−0.9, +0.3]); XGBoost slightly *better* without rain. In deficient years RF gains 1.6 pp from rain, but the
   CI touches zero ([−3.5, +0.1]). Permutation importance agrees: trend slope and last year's gap dominate;
   only September departure carries a small, stable signal.
3. **Why rain helps so little:** state-season totals hide intra-season timing and district variation; irrigation
   (unobserved) buffers most rice and maize; the training set is ~1,500–2,200 rows over 13–20 years; and the
   EDA correlations were only 0.1–0.35 to begin with.
4. **Persistence wins in drought years** (MAPE 18.6 % vs RF 20.3 %). 2015 followed the 2014 drought, so last year's
   low yield already encoded the shortfall — a back-to-back-drought artefact, not a general rule.
5. **ARIMA / ARIMAX are weak** with ≤ 25 points per series; adding monsoon departure as an exogenous regressor
   made ARIMA slightly worse — too few points to estimate the extra coefficient reliably.
6. **Errors are crop-specific:** rice ~9 %, maize ~13 %; cotton (35 %), soyabean (32 %) and jowar (35 %) are hard.
   The largest misses are real crop failures (Punjab cotton 2015 whitefly outbreak, Rayalaseema 2018 drought).
   MAPE is inflated by such near-zero yields, which is why median and area-weighted errors are also reported.

## State clustering ([models/clustering.py](../models/clustering.py))
Per-state profile: log monsoon normal, monsoon CV (1901–2017), kharif crop-mix shares (2013–2022),
log kharif area, rain sensitivity (Spearman ρ of yield anomaly vs departure) and yield volatility.
Standardised, K-Means for k = 2…8 (50 inits). Silhouette is best at **k = 2 (0.31)**; k ≥ 3 scores 0.18–0.24, i.e.
little natural structure beyond two groups:
* **Cluster 1 — dryland, diversified kharif:** Gujarat, Maharashtra, Karnataka, Telangana, Andhra Pradesh,
  Madhya Pradesh, Rajasthan (cotton, oilseeds, pulses, coarse cereals; more volatile yields).
* **Cluster 0 — rice or maize mono-crop, wetter or irrigated:** the eastern, north-eastern, northern and southern
  rice states, plus the maize-led hill states (Himachal Pradesh, Sikkim).

The cluster table is stored in `analytics.state_clusters` for the Phase 6 API.

## Saved artifacts (git-ignored, rebuilt by `make phase3`)
`models/artifacts/{ridge,random_forest,xgboost}_yield.joblib` (refit on all eligible years 2002–2022),
`state_kmeans.joblib`, `metadata.json` (feature list and backtest metrics).

---

# Phase 4 — LSTM, genetic-algorithm tuning, fuzzy drought risk

Re-run with `make phase4` (`python -m models.run_phase4`; ~25 min, or ~2 min with `--reuse-tuning`).
Needs PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
All numbers: [results/phase4_results.md](results/phase4_results.md).

## 4a. Hand-written genetic algorithm vs grid vs random search ([models/genetic.py](../models/genetic.py))
* Real-coded GA: genes in [0, 1] decoded to linear / log / integer parameters; tournament selection (k = 3),
  BLX-α blend crossover (α = 0.3), Gaussian mutation (rate 0.2, SD 0.15), 2 elites, population 20.
  Duplicate parameter sets are cached and not counted against the budget.
* Objective: XGBoost MAPE from an expanding-window backtest on **2011–2014 only**. Test years never seen.
* Fair comparison: **200 evaluations each** for GA, grid (216-point grid, seeded shuffle, first 200) and random search.

| Method | Best validation MAPE | Evals to get within 0.1 pp of overall best | Test MAPE | Test Δ vs default XGBoost (95% CI) |
|---|---|---|---|---|
| Phase 3 defaults | 17.26 | — | 19.03 | — |
| Grid search | 16.22 | never | 18.32 | −0.71 [−1.4, −0.1] |
| Random search | 16.14 | 114 | 18.22 | −0.81 [−1.4, −0.3] |
| **Genetic algorithm** | **16.10** | **69** | 18.24 | −0.79 [−1.3, −0.3] |

**Findings.** Tuning helps (≈ −0.8 pp test MAPE vs defaults, significant). The GA found the best validation score
and got there fastest, and grid search was clearly worst — its fixed grid cannot place `learning_rate` or
`min_child_weight` between grid points. But GA and random search end only 0.04 pp apart, and on the test years
random search is marginally ahead: **with one seed per method, the GA's advantage is not established.** Both
converged on the same region (depth 4, learning rate ≈ 0.01, ~350 trees, row/column subsampling ≈ 0.5–0.7).
Tuned XGBoost ties random forest (Δ −0.2 pp, CI [−0.5, +0.1]).

## 4b. PyTorch LSTM ([models/lstm.py](../models/lstm.py))
Sequence of the last 6 years per state-crop (yield gap vs this year's causal trend, rainfall departures,
availability flags; the target year's yield slot masked) + crop/state embeddings + static trend features
→ 1-layer LSTM (32 units) → MLP head. Same target, folds and rows as every other model. Epochs chosen once on
2011–2014 by early stopping (per-seed best 5, 6, 9, 13, 17 → median **9**); 5-seed ensemble per fold.

**Result: MAPE 18.7 %** — better than both naive baselines and default XGBoost, worse than RF / tuned XGBoost
(Δ vs RF +0.3 pp, CI [−0.5, +1.0]; not significant either way). The validation curves are noisy and bottom out
within 5–17 epochs, i.e. ~1,000 training sequences is too little for the LSTM to learn anything the tree models
cannot already get from hand-built lag features. A sequence model does **not** extract extra skill from rain timing here.

## 4c. Fuzzy-logic drought risk ([models/fuzzy_drought.py](../models/fuzzy_drought.py))
Inputs: seasonal departure, worst Jun–Sep month departure (dry spells), state rain sensitivity ρ.
14 rules covering all 24 input combinations; output 0–100 with bands low / moderate / high / severe.
* **Design fix found by tests:** classic Mamdani min/max made risk *rise* by up to 3 points as rain increased between
  two sets mapping to "low" (clipping shifts a shoulder set's centroid). Switched to partition-of-unity input sets and
  additive sum-product inference; the score is now provably bounded, complete and monotone in rainfall
  (`tests/test_fuzzy.py`). Min/max remains available via config.
* **Validation 2015–2022** (831 state-crop-years; sensitivity estimated on pre-2015 years only;
  "loss" = yield ≥ ~10 % below trend, 28 % base rate):

| Signal | AUC for yield loss | Spearman vs yield anomaly |
|---|---|---|
| Fuzzy risk score | 0.573 | −0.172 |
| Raw seasonal departure | 0.578 | −0.162 |
| Worst-month departure | 0.523 | −0.103 |

| Risk band | n | Loss rate | Median yield vs trend |
|---|---|---|---|
| low | 279 | 22 % | +2.3 % |
| moderate | 333 | 27 % | −1.2 % |
| high | 183 | 32 % | −3.8 % |
| severe | 36 | **61 %** | **−14.1 %** |

**Findings.** The bands are well ordered, and "severe" is a real warning (61 % loss rate vs 28 % base). But the
fuzzy score **does not discriminate better than raw seasonal departure** (AUC 0.57 vs 0.58). Its value is
interpretability — named rules and bands a non-technical user can read — not extra accuracy. Overall AUC ≈ 0.57
matches Phase 3: state-season rainfall explains little of yield variation. Stored as `analytics.drought_risk`.
