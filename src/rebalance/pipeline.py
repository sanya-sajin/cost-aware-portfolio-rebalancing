"""Glue code: data -> features -> splits -> models -> strategies -> metrics.

Every experiment script and the CLI go through these functions, so all
strategies are evaluated by the same backtester on the same days.
Written with AI assistance (Claude).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch

from . import backtest as bt
from .data import load_factors, load_industries, synthetic_returns
from .features import FeatureConfig, Standardizer, average_correlation, build_features, raw_sequences
from .metrics import summarize
from .targets import equal_weight, min_variance, two_stage
from .train import GateConfig, PolicyConfig, simulate_gate, train_gate, train_policy

SPLITS = {"train": ("1990-01-01", "2014-12-31"),
          "val": ("2015-01-01", "2019-12-31"),
          "test": ("2020-01-01", "2025-12-31")}


@dataclass
class Data:
    returns: pd.DataFrame
    factors: pd.DataFrame | None
    splits: dict  # name -> DatetimeIndex

    @property
    def rf(self) -> pd.Series | None:
        return None if self.factors is None else self.factors["RF"]


def load_data(source: str = "french", n_industries: int = 10) -> Data:
    """``source`` is "french" (real data) or "synthetic" (offline tests)."""
    if source == "synthetic":
        r, f = synthetic_returns(n_assets=n_industries, n_days=3500)
        idx = r.index[300:]
        n = len(idx)
        splits = {"train": idx[: int(.6 * n)], "val": idx[int(.6 * n): int(.8 * n)],
                  "test": idx[int(.8 * n):]}
        return Data(r, f, splits)
    r = load_industries(n_industries)
    f = load_factors()
    r = r.loc[r.index.intersection(f.index)]
    splits = {k: r.loc[a:b].index for k, (a, b) in SPLITS.items()}
    return Data(r, f, splits)


def state_frame(data: Data) -> pd.DataFrame:
    """Market-state inputs for the gate (lagged one day)."""
    past = data.returns.shift(1)
    mkt = past.mean(axis=1)
    return pd.DataFrame({"mktvol20": mkt.rolling(20).std(),
                         "mktvol60": mkt.rolling(60).std(),
                         "avgcorr60": average_correlation(past, 60)})


@dataclass
class Prepared:
    X: dict          # split -> standardized features DataFrame
    seq: dict        # split -> tensor (T, window, N) or None
    state: dict      # split -> standardized gate-state DataFrame
    feature_names: list
    scaler: Standardizer
    state_scaler: Standardizer


def prepare(data: Data, fcfg: FeatureConfig, need_seq: bool = False) -> Prepared:
    feats = build_features(data.returns, data.factors, fcfg)
    st = state_frame(data)
    tr = data.splits["train"]
    scaler = Standardizer().fit(feats.loc[tr])
    st_scaler = Standardizer().fit(st.loc[tr])
    X, S, Q = {}, {}, {}
    for k, idx in data.splits.items():
        f = feats.loc[idx]
        if f.isna().any().any():
            raise ValueError(f"NaN features in split {k}: load more history before it")
        X[k] = scaler.transform(f)
        S[k] = st_scaler.transform(st.loc[idx])
        Q[k] = (torch.tensor(raw_sequences(data.returns, idx, fcfg.raw_window), dtype=torch.float32)
                if need_seq else None)
    return Prepared(X, Q, S, list(feats.columns), scaler, st_scaler)


def t(df) -> torch.Tensor:
    return torch.tensor(np.asarray(df), dtype=torch.float32)


_PRIOR_CACHE: dict = {}


def prior_weights(data: Data, prior: str, split: str) -> pd.DataFrame | None:
    """Baseline portfolio that a 'tilt' policy starts from (cached per process)."""
    if prior == "none":
        return None
    idx = data.splits[split]
    key = (prior, split, data.returns.shape[1], idx[0], idx[-1], len(idx))
    if key not in _PRIOR_CACHE:
        _PRIOR_CACHE[key] = baseline_targets(prior, data, split)
    return _PRIOR_CACHE[key]


def log_prior(data: Data, prior: str, split: str) -> torch.Tensor | None:
    w = prior_weights(data, prior, split)
    return None if w is None else torch.log(t(w).clamp_min(1e-4))


def fit_policy(data: Data, prep: Prepared, pcfg: PolicyConfig, verbose=False):
    return train_policy(pcfg, t(prep.X["train"]), t(data.returns.loc[data.splits["train"]]),
                        t(prep.X["val"]), t(data.returns.loc[data.splits["val"]]),
                        prep.seq["train"], prep.seq["val"],
                        log_prior(data, pcfg.prior, "train"), log_prior(data, pcfg.prior, "val"),
                        verbose=verbose)


def policy_targets(model, data: Data, prep: Prepared, split: str, prior: str = "none") -> pd.DataFrame:
    with torch.no_grad():
        w = model(t(prep.X[split]), prep.seq[split], log_prior(data, prior, split)).numpy()
    return pd.DataFrame(w, index=data.splits[split], columns=data.returns.columns)


def baseline_targets(name: str, data: Data, split: str, prep: Prepared | None = None,
                     **kw) -> pd.DataFrame:
    idx, cols = data.splits[split], data.returns.columns
    if name == "ew":
        return equal_weight(idx, cols)
    if name == "minvar":
        return min_variance(data.returns, idx, **kw)
    if name == "blend":   # 50% minimum variance + 50% equal weight
        return 0.5 * min_variance(data.returns, idx, **kw) + 0.5 * equal_weight(idx, cols)
    if name == "twostage":
        allX = pd.concat(prep.X.values())
        return two_stage(allX, data.returns, data.splits["train"], idx, **kw)
    raise KeyError(name)


# ------------------------------------------------------------------ rules
BAND_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
FRACTION_GRID = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75]


def evaluate(targets: pd.DataFrame, data: Data, split: str, rule, cost_bps: float,
             risk_penalty: float = 5.0, gate=None) -> tuple[dict, bt.BacktestResult]:
    r = data.returns.loc[targets.index]
    res = bt.run_backtest(targets, r, rule, cost_bps, gate=gate)
    m = summarize(res.net, data.rf, res.turnover, res.weights, risk_penalty)
    m["avg_fraction"] = float(res.fractions.mean())
    return m, res


def tune_on_val(val_targets: pd.DataFrame, data: Data, kind: str, cost_bps: float,
                risk_penalty: float = 5.0) -> float:
    """Pick the band threshold or constant fraction with the best validation score."""
    grid = BAND_GRID if kind == "band" else FRACTION_GRID
    make = bt.band if kind == "band" else bt.constant_fraction
    scores = {g: evaluate(val_targets, data, "val", make(g), cost_bps, risk_penalty)[0]["score"]
              for g in grid}
    return max(scores, key=scores.get)


def gate_fn(gate, state: pd.DataFrame):
    S = t(state)

    def f(i, h, w):
        with torch.no_grad():
            return float(gate(torch.tensor(h, dtype=torch.float32)[None],
                              torch.tensor(w, dtype=torch.float32)[None], S[i][None])[0])
    return f


def fit_gate(data: Data, prep: Prepared, tgt_train: pd.DataFrame, tgt_val: pd.DataFrame,
             gcfg: GateConfig, verbose=False):
    return train_gate(gcfg, t(tgt_train), t(data.returns.loc[tgt_train.index]), t(prep.state["train"]),
                      t(tgt_val), t(data.returns.loc[tgt_val.index]), t(prep.state["val"]),
                      verbose=verbose)


def run_rules(targets_by_split: dict, data: Data, prep: Prepared, cost_bps: float,
              risk_penalty: float, split: str = "test", gate=None,
              rules=("daily", "monthly", "band", "fraction", "gate", "hold")) -> dict:
    """Evaluate one allocation target under every trading rule.

    Band and fraction parameters are tuned on validation. Returns
    {rule_name: (metrics, BacktestResult)}.
    """
    out = {}
    tgt = targets_by_split[split]
    for name in rules:
        if name == "daily":
            rule, extra = bt.full_daily(), {}
        elif name == "monthly":
            rule, extra = bt.calendar("M"), {}
        elif name == "hold":
            rule, extra = bt.buy_and_hold(), {}
        elif name in ("band", "fraction"):
            p = tune_on_val(targets_by_split["val"], data, name, cost_bps, risk_penalty)
            rule = bt.band(p) if name == "band" else bt.constant_fraction(p)
            extra = {"param": p}
        elif name == "gate":
            if gate is None:
                continue
            m, res = evaluate(tgt, data, split, None, cost_bps, risk_penalty,
                              gate=gate_fn(gate, prep.state[split]))
            out[name] = (m, res)
            continue
        m, res = evaluate(tgt, data, split, rule, cost_bps, risk_penalty)
        m.update(extra)
        out[name] = (m, res)
    return out
