# Phase 4 results

Common test rows: 755 (2015–2022 backtest, 2020 untestable). LSTM epochs chosen on validation years: 9.

## Model comparison

| model | MAE | RMSE | MAPE | MdAPE | Area-WAPE | dMAPE_vs_RF | dMAPE_vs_RF_CI | dMAPE_vs_last_year | dMAPE_vs_last_year_CI |
|---|---|---|---|---|---|---|---|---|---|
| Naive: last year | 0.246 | 0.411 | 19.425 | 9.196 | 14.504 | 0.973 | [-0.5, +2.5] | nan | nan |
| Naive: causal trend | 0.262 | 0.398 | 20.312 | 10.619 | 13.931 | 1.860 | [+0.7, +3.0] | 0.887 | [-0.4, +2.3] |
| Random forest (Phase 3) | 0.229 | 0.340 | 18.452 | 9.830 | 11.780 | nan | nan | -0.973 | [-2.5, +0.5] |
| XGBoost, Phase 3 defaults | 0.238 | 0.352 | 19.030 | 10.202 | 12.661 | 0.579 | [-0.0, +1.2] | -0.394 | [-2.0, +1.3] |
| XGBoost, grid-search tuned | 0.226 | 0.335 | 18.318 | 9.034 | 11.827 | -0.133 | [-0.4, +0.1] | -1.106 | [-2.5, +0.3] |
| XGBoost, random-search tuned | 0.226 | 0.334 | 18.223 | 9.495 | 11.967 | -0.228 | [-0.6, +0.1] | -1.201 | [-2.7, +0.3] |
| XGBoost, GA tuned | 0.226 | 0.337 | 18.239 | 9.549 | 11.766 | -0.212 | [-0.5, +0.1] | -1.185 | [-2.7, +0.4] |
| LSTM (PyTorch, 5-seed ensemble) | 0.238 | 0.356 | 18.726 | 10.187 | 12.320 | 0.274 | [-0.5, +1.0] | -0.699 | [-2.3, +0.8] |

## Tuning (budget = 200 evaluations each)

| method | evaluations | best_val_MAPE | evals_to_within_0.1pp_of_overall_best | best_after_50 |
|---|---|---|---|---|
| default | 1 | 17.259 | nan | 17.259 |
| genetic | 200 | 16.098 | 69.000 | 16.219 |
| grid | 200 | 16.222 | nan | 16.327 |
| random | 200 | 16.137 | 114.000 | 16.236 |

### Tuned parameters and test performance

| method | val_MAPE | test_MAPE | test_dMAPE_vs_default | CI95 | n_estimators | max_depth | learning_rate | min_child_weight | subsample | colsample_bytree | reg_lambda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| grid | 16.2223 | 18.3182 | -0.7121 | [-1.4, -0.1] | 100 | 7 | 0.0200 | 15.0000 | 0.7000 | nan | nan |
| random | 16.1374 | 18.2234 | -0.8069 | [-1.4, -0.3] | 361 | 4 | 0.0069 | 1.0669 | 0.5149 | 0.6079 | 0.2403 |
| genetic | 16.0982 | 18.2393 | -0.7911 | [-1.3, -0.3] | 326 | 4 | 0.0092 | 8.4175 | 0.6851 | 0.7401 | 1.3281 |

## Fuzzy drought risk validation

| signal | n | loss_events | AUC_yield_loss | spearman_vs_anomaly |
|---|---|---|---|---|
| Fuzzy risk score | 831 | 231 | 0.573 | -0.172 |
| Seasonal departure (negated) | 831 | 231 | 0.578 | -0.162 |
| Worst-month departure (negated) | 831 | 231 | 0.523 | -0.103 |


| risk_band | n | loss_rate | median_anomaly_pct |
|---|---|---|---|
| low | 279 | 0.219 | 2.278 |
| moderate | 333 | 0.267 | -1.153 |
| high | 183 | 0.322 | -3.825 |
| severe | 36 | 0.611 | -14.143 |
