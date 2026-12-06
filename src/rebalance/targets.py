"""Non-neural allocation targets: equal weight, minimum variance, two-stage.

Each function returns a DataFrame of target weights (rows sum to 1, all
weights >= 0) indexed like ``index``, using only data before each date.
Written with AI assistance (Claude).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge


def equal_weight(index: pd.Index, columns) -> pd.DataFrame:
    n = len(columns)
    return pd.DataFrame(1.0 / n, index=index, columns=columns)


def _long_only_mv(cov: np.ndarray, mu: np.ndarray | None = None,
                  risk_aversion: float = 1.0, w0: np.ndarray | None = None) -> np.ndarray:
    """argmin_w  risk_aversion/2 * w'Cw - mu'w  s.t. w >= 0, sum w = 1."""
    n = cov.shape[0]
    mu = np.zeros(n) if mu is None else mu
    w0 = np.full(n, 1.0 / n) if w0 is None else w0
    fun = lambda w: 0.5 * risk_aversion * w @ cov @ w - mu @ w
    jac = lambda w: risk_aversion * cov @ w - mu
    res = minimize(fun, w0, jac=jac, method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                 "jac": lambda w: np.ones(n)}],
                   options={"maxiter": 200, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def _refit_dates(index: pd.Index, freq: str) -> pd.Index:
    s = pd.Series(index, index=index)
    return pd.Index(s.groupby(index.to_period(freq)).first().values)


def min_variance(returns: pd.DataFrame, index: pd.Index, window: int = 252,
                 refit: str = "W") -> pd.DataFrame:
    """Long-only minimum variance with Ledoit-Wolf shrinkage on the trailing
    ``window`` days, refit at the start of each ``refit`` period."""
    out = {}
    w = None
    for d in _refit_dates(index, refit):
        past = returns.loc[:d].iloc[:-1].tail(window)  # strictly before d
        cov = LedoitWolf().fit(past.to_numpy()).covariance_
        w = _long_only_mv(cov, w0=w)
        out[d] = w
    W = pd.DataFrame(out, index=returns.columns).T.reindex(index).ffill()
    return W


def two_stage(features: pd.DataFrame, returns: pd.DataFrame, train_index: pd.Index,
              index: pd.Index, horizon: int = 21, alpha: float = 10.0,
              risk_aversion: float = 10.0, window: int = 252, refit: str = "W",
              shrink_mu: float = 1.0) -> pd.DataFrame:
    """Predict-then-optimise: a ridge model per industry forecasts the mean
    daily return over the next ``horizon`` days; then long-only mean-variance.

    ``risk_aversion`` = 2 x the networks' risk penalty, so both optimise
    the same mean - penalty * variance trade-off.

    The ridge models are fit once on ``train_index`` only (labels that would
    extend past the end of training are dropped to avoid leakage).
    """
    fwd = returns.rolling(horizon).mean().shift(-horizon + 1)    # mean of r_{t..t+h-1}
    Xtr = features.loc[train_index]
    ytr = fwd.loc[train_index].iloc[:-horizon]
    Xtr = Xtr.loc[ytr.index]
    models = {c: Ridge(alpha=alpha).fit(Xtr.to_numpy(), ytr[c].to_numpy()) for c in returns.columns}
    out, w = {}, None
    for d in _refit_dates(index, refit):
        x = features.loc[[d]].to_numpy()
        mu = shrink_mu * np.array([models[c].predict(x)[0] for c in returns.columns])
        past = returns.loc[:d].iloc[:-1].tail(window)
        cov = LedoitWolf().fit(past.to_numpy()).covariance_
        w = _long_only_mv(cov, mu, risk_aversion, w0=w)
        out[d] = w
    return pd.DataFrame(out, index=returns.columns).T.reindex(index).ffill()
