"""PyTorch LSTM over each series' recent years, compared fairly with the Phase 3 models.

Fairness rules (same as every Phase 3 model):
  * same target: log yield anomaly vs the causal trend; same final forecast = trend * exp(pred)
  * same expanding-window folds and the same test rows
  * nothing from year t's yield or later is visible: the target year's yield slot is masked
  * the number of training epochs is chosen once on the validation years (2011-2014), never on test years

Input per row (state, crop, t): a sequence over years t-L+1 .. t. Each step carries
[yield gap vs this year's trend (0 if unknown/masked), yield-known flag, seasonal + Jun..Sep rain
departures / 100, rain-known flag, is-target-year flag]. Static inputs: crop and state embeddings
and the causal trend slope, residual SD and history length.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from torch import nn

from common.config import get_settings
from models.backtest import eligible

log = logging.getLogger(__name__)

RAIN_COLS = ["monsoon_dep_pct", "jun_dep_pct", "jul_dep_pct", "aug_dep_pct", "sep_dep_pct"]
STATIC_NUM = ["trend_slope", "hist_resid_sd", "n_history"]
STEP_FEATURES = 2 + len(RAIN_COLS) + 2


def build_sequences(rows: pd.DataFrame, yields: pd.DataFrame, rain: pd.DataFrame, seq_len: int
                    ) -> dict[str, np.ndarray]:
    """Turn modelling rows into (sequence, static numeric) arrays.

    ``yields``: state, crop, crop_year, yield_t_ha (every observed year).
    ``rain``: state, year and the RAIN_COLS departures (%).
    """
    ylog = {(r.state, r.crop, int(r.crop_year)): np.log(r.yield_t_ha) for r in yields.itertuples()}
    rain_map = {(r.state, int(r.year)): np.array([getattr(r, c) for c in RAIN_COLS], dtype=float)
                for r in rain.itertuples()}
    seq = np.zeros((len(rows), seq_len, STEP_FEATURES), dtype=np.float32)
    for i, r in enumerate(rows.itertuples()):
        t = int(r.crop_year)
        for j, k in enumerate(range(t - seq_len + 1, t + 1)):
            if k < t and (r.state, r.crop, k) in ylog:
                seq[i, j, 0] = ylog[(r.state, r.crop, k)] - r.log_trend_forecast
                seq[i, j, 1] = 1.0
            rv = rain_map.get((r.state, k))
            if rv is not None and np.isfinite(rv).all():
                seq[i, j, 2:2 + len(RAIN_COLS)] = np.clip(rv, -100, 150) / 100
                seq[i, j, 2 + len(RAIN_COLS)] = 1.0
            seq[i, j, -1] = float(k == t)
    static = rows[STATIC_NUM].to_numpy(dtype=np.float32).copy()
    static[:, 0] *= 10          # slope per year -> per decade, comparable scale
    static[:, 2] /= 10
    return {"seq": seq, "static": np.nan_to_num(static)}


class YieldLSTM(nn.Module):
    """LSTM over yearly steps + crop/state embeddings + static numerics -> predicted log anomaly."""

    def __init__(self, n_crops: int, n_states: int, hidden: int, layers: int, dropout: float, emb: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(STEP_FEATURES, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.crop_emb, self.state_emb = nn.Embedding(n_crops, emb), nn.Embedding(n_states, emb)
        self.head = nn.Sequential(nn.Linear(hidden + 2 * emb + len(STATIC_NUM), hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, seq, static, crop, state):  # noqa: D102 - standard nn.Module forward
        _, (h, _) = self.lstm(seq)
        z = torch.cat([h[-1], self.crop_emb(crop), self.state_emb(state), static], dim=1)
        return self.head(z).squeeze(1)


class LSTMForecaster:
    """Fit / predict wrapper with a fixed epoch count (chosen on validation years) and a seed ensemble."""

    def __init__(self, crops: list[str], states: list[str], yields: pd.DataFrame, rain: pd.DataFrame) -> None:
        self.cfg = get_settings()["lstm"]
        self.crop_idx = {c: i for i, c in enumerate(sorted(crops))}
        self.state_idx = {s: i for i, s in enumerate(sorted(states))}
        self.yields, self.rain = yields, rain
        self.models: list[YieldLSTM] = []
        # Tiny model, small batches: thread start-up costs more than it saves, so stay single-threaded.
        torch.set_num_threads(1)

    def _tensors(self, rows: pd.DataFrame) -> tuple[torch.Tensor, ...]:
        arr = build_sequences(rows, self.yields, self.rain, self.cfg["sequence_years"])
        return (torch.from_numpy(arr["seq"]), torch.from_numpy(arr["static"]),
                torch.tensor(rows["crop"].map(self.crop_idx).to_numpy(), dtype=torch.long),
                torch.tensor(rows["state"].map(self.state_idx).to_numpy(), dtype=torch.long))

    def _new_model(self, seed: int) -> YieldLSTM:
        torch.manual_seed(seed)
        c = self.cfg
        return YieldLSTM(len(self.crop_idx), len(self.state_idx), c["hidden_size"], c["num_layers"],
                         c["dropout"], c["static_embedding_dim"])

    def _train(self, seed: int, train: pd.DataFrame, epochs: int, val: pd.DataFrame | None = None
               ) -> tuple[YieldLSTM, list[float]]:
        """Train one model; if ``val`` is given, record validation MSE after each epoch."""
        c = self.cfg
        model = self._new_model(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
        xs = self._tensors(train)
        y = torch.tensor(train["target_log_anom"].to_numpy(), dtype=torch.float32)
        xv = self._tensors(val) if val is not None else None
        yv = torch.tensor(val["target_log_anom"].to_numpy(), dtype=torch.float32) if val is not None else None
        gen = torch.Generator().manual_seed(seed)
        curve = []
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(len(y), generator=gen)
            for b in range(0, len(y), c["batch_size"]):
                idx = perm[b:b + c["batch_size"]]
                opt.zero_grad()
                loss = nn.functional.mse_loss(model(*(x[idx] for x in xs)), y[idx])
                loss.backward()
                opt.step()
            if xv is not None:
                model.eval()
                with torch.no_grad():
                    curve.append(float(nn.functional.mse_loss(model(*xv), yv)))
                if len(curve) - 1 - int(np.argmin(curve)) >= c["patience"]:
                    break   # validation loss has not improved for `patience` epochs
        return model, curve

    def choose_epochs(self, df: pd.DataFrame, val_years: list[int]) -> tuple[int, pd.DataFrame]:
        """Train on years before the validation window, track validation loss, return the best epoch
        (median over seeds of the early-stopping point) and the learning curves."""
        c = self.cfg
        data = eligible(df)
        train = data[data["crop_year"] < val_years[0]]
        val = data[data["crop_year"].isin(val_years)]
        best, curves = [], []
        for seed in c["ensemble_seeds"]:
            _, curve = self._train(seed, train, c["max_epochs"], val)
            best.append(int(np.argmin(curve)) + 1)   # training stopped `patience` epochs after this one
            curves.append(pd.DataFrame({"seed": seed, "epoch": np.arange(1, len(curve) + 1), "val_mse": curve}))
        epochs = int(np.median(best))
        log.info("LSTM best epochs per seed %s -> using %d", best, epochs)
        return epochs, pd.concat(curves, ignore_index=True)

    def fit(self, train: pd.DataFrame, epochs: int) -> LSTMForecaster:
        """Fit the seed ensemble on ``train`` for a fixed number of epochs."""
        self.models = [self._train(seed, train, epochs)[0] for seed in self.cfg["ensemble_seeds"]]
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Ensemble-mean predicted log anomaly."""
        xs = self._tensors(rows)
        preds = []
        for m in self.models:
            m.eval()
            with torch.no_grad():
                preds.append(m(*xs).numpy())
        return np.mean(preds, axis=0)


def lstm_backtest(df: pd.DataFrame, test_years: list[int], forecaster: LSTMForecaster, epochs: int) -> pd.DataFrame:
    """Expanding-window backtest identical in structure to models.backtest.backtest."""
    data = eligible(df)
    out = []
    for t in test_years:
        train, test = data[data["crop_year"] < t], data[data["crop_year"] == t].copy()
        if test.empty:
            continue
        forecaster.fit(train, epochs)
        test["pred_lstm"] = test["trend_forecast"].to_numpy() * np.exp(forecaster.predict(test))
        log.info("LSTM fold %d: train %d rows, test %d rows", t, len(train), len(test))
        out.append(test[["state", "crop", "crop_year", "pred_lstm"]])
    return pd.concat(out, ignore_index=True)
