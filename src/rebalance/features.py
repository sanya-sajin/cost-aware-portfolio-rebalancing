"""Leakage-free features for the allocation networks.

Every feature on date t uses returns up to and including t-1 only (we shift
by one day before any rolling window), so the weights chosen for day t never
see day t's return. ``tests/test_core.py::test_features_do_not_look_ahead`` checks this property.

Original 20-day mean/vol/pairwise-correlation features come from Soumya
Mehta's notebook (ChatGPT-assisted); the multi-horizon, average-correlation
and market features were added with AI assistance (Claude).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd


@dataclass
class FeatureConfig:
    lookbacks: list[int] = field(default_factory=lambda: [20])
    corr_mode: str = "pairs"        # "pairs" (notebook), "avg" (one number), "none"
    corr_window: int | None = None  # defaults to the first lookback
    market: bool = False            # market volatility and factor features
    raw_window: int = 60            # length of the raw-return sequence for the LSTM


def average_correlation(past: pd.DataFrame, window: int) -> pd.Series:
    """Volatility-weighted average pairwise correlation, computed exactly from
    the variance of the equal-weight portfolio (O(N) instead of O(N^2))."""
    n = past.shape[1]
    sig = past.rolling(window).std()
    var_ew = past.mean(axis=1).rolling(window).var()
    s1 = sig.sum(axis=1)
    s2 = (sig ** 2).sum(axis=1)
    return ((n ** 2) * var_ew - s2) / (s1 ** 2 - s2)


def build_features(returns: pd.DataFrame, factors: pd.DataFrame | None,
                   cfg: FeatureConfig) -> pd.DataFrame:
    past = returns.shift(1)
    parts = []
    for L in cfg.lookbacks:
        roll = past.rolling(L)
        parts.append(roll.mean().add_prefix(f"mean{L}_"))
        parts.append(roll.std().add_prefix(f"vol{L}_"))
    cw = cfg.corr_window or cfg.lookbacks[0]
    if cfg.corr_mode == "pairs":
        corr = {f"corr{cw}_{a}_{b}": past[a].rolling(cw).corr(past[b])
                for a, b in combinations(returns.columns, 2)}
        parts.append(pd.DataFrame(corr))
    elif cfg.corr_mode == "avg":
        parts.append(average_correlation(past, cw).rename(f"avgcorr{cw}").to_frame())
    if cfg.market:
        mkt = past.mean(axis=1)
        if factors is not None:
            fpast = factors.reindex(returns.index).shift(1)
            mkt = fpast["MKT"] + fpast["RF"]
            parts.append(fpast[["MKT", "SMB", "HML"]].rolling(20).mean().add_suffix("_m20"))
        parts.append(pd.DataFrame({
            "mktvol20": mkt.rolling(20).std(),
            "mktvol60": mkt.rolling(60).std(),
            "mktret60": mkt.rolling(60).mean(),
            "mktret252": mkt.rolling(252).mean(),
        }))
    return pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan)


def raw_sequences(returns: pd.DataFrame, index: pd.Index, window: int) -> np.ndarray:
    """(T, window, N) array of the ``window`` daily returns before each date."""
    arr = returns.to_numpy()
    pos = returns.index.get_indexer(index)
    if (pos < window).any():
        raise ValueError("Not enough history before the first date for the sequences")
    idx = pos[:, None] - window + np.arange(window)[None, :]
    return arr[idx]


class Standardizer:
    """Z-score using statistics from the training period only."""

    def fit(self, X: pd.DataFrame) -> "Standardizer":
        self.mean_ = X.mean()
        self.std_ = X.std().replace(0, 1).fillna(1)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return ((X - self.mean_) / self.std_).clip(-10, 10)
