"""Performance metrics and the stationary block bootstrap.

Written with AI assistance (Claude). The stationary bootstrap follows
Politis, D. N. and Romano, J. P. (1994), "The Stationary Bootstrap", JASA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def max_drawdown(net: pd.Series) -> float:
    wealth = (1 + net).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def summarize(net: pd.Series, rf: pd.Series | None = None,
              turnover: pd.Series | None = None, weights: pd.DataFrame | None = None,
              risk_penalty: float = 5.0) -> dict:
    """Annualised statistics. Sharpe uses excess returns over ``rf`` if given."""
    ex = net - (rf.reindex(net.index).fillna(0) if rf is not None else 0.0)
    mu, sd = ex.mean() * TRADING_DAYS, ex.std() * np.sqrt(TRADING_DAYS)
    out = {
        "ann_return": float((1 + net).prod() ** (TRADING_DAYS / len(net)) - 1),
        "ann_excess": float(mu),
        "ann_vol": float(sd),
        "sharpe": float(mu / sd) if sd > 0 else np.nan,
        "max_drawdown": max_drawdown(net),
        # the quantity the networks maximise: annualised mean - penalty * variance
        "score": float(TRADING_DAYS * (net.mean() - risk_penalty * net.var(ddof=0))),
        "ending_wealth": float((1 + net).prod()),
    }
    if turnover is not None:
        out["ann_turnover"] = float(turnover.mean() * TRADING_DAYS)
    if weights is not None:
        out["eff_n"] = float((1.0 / (weights ** 2).sum(axis=1)).mean())
    return out


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One resample of 0..n-1 made of blocks with geometric lengths (wrapping)."""
    idx = np.empty(n, dtype=int)
    p = 1.0 / mean_block
    idx[0] = rng.integers(n)
    starts = rng.random(n) < p
    jumps = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = jumps[t] if starts[t] else (idx[t - 1] + 1) % n
    return idx


def sharpe_diff_ci(a: pd.Series, b: pd.Series, rf: pd.Series | None = None,
                   n_boot: int = 2000, mean_block: float = 21.0, seed: int = 0,
                   alpha: float = 0.05) -> dict:
    """Bootstrap CI for Sharpe(a) - Sharpe(b), resampling the same days for both
    so the strong correlation between strategies is preserved."""
    df = pd.concat([a, b], axis=1).dropna()
    r = rf.reindex(df.index).fillna(0).to_numpy() if rf is not None else 0.0
    X = df.to_numpy() - (r[:, None] if rf is not None else 0.0)

    def sh(m):
        s = m.std(axis=0, ddof=1)
        return np.sqrt(TRADING_DAYS) * m.mean(axis=0) / s

    point = sh(X)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        s = sh(X[stationary_bootstrap_indices(len(X), mean_block, rng)])
        diffs[i] = s[0] - s[1]
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(point[0] - point[1]), "lo": float(lo), "hi": float(hi),
            "p_le_0": float((diffs <= 0).mean())}
