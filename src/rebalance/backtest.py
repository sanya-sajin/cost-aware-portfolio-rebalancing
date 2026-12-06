"""One backtester shared by every strategy.

Timing convention (the same one the training objective uses):
  1. At the start of day t we hold ``h_t`` (yesterday's weights after drift).
  2. The allocation model gives a target ``w*_t`` from information up to t-1.
  3. The trading rule picks a fraction ``f_t`` in [0, 1] and we trade to
     ``w_t = h_t + f_t (w*_t - h_t)``. Turnover is ``sum |w_t - h_t|``.
  4. Net return: ``(1 - c * turnover) * (1 + w_t . r_t) - 1`` where ``c`` is the
     proportional cost per dollar traded.
  5. Weights drift: ``h_{t+1} = w_t (1 + r_t) / (1 + w_t . r_t)``.

The portfolio starts fully invested at the first target with no entry cost,
matching the original notebook. Written with AI assistance (Claude), based on
the simulation loop in Soumya Mehta's notebook.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    net: pd.Series          # daily net returns
    gross: pd.Series        # daily gross returns
    turnover: pd.Series     # daily dollars traded per dollar of wealth
    weights: pd.DataFrame   # weights held during each day (after trading)
    fractions: pd.Series    # fraction of the gap traded each day

    @property
    def wealth(self) -> pd.Series:
        return (1 + self.net).cumprod()


# ---------------------------------------------------------------- trading rules
# A rule is a callable (t, date, holdings, target, state) -> fraction in [0, 1].
Rule = Callable[[int, pd.Timestamp, np.ndarray, np.ndarray, dict], float]


def full_daily() -> Rule:
    return lambda t, d, h, w, s: 1.0


def calendar(freq: str = "M") -> Rule:
    """Trade fully on the first trading day of each period ('D', 'W', 'M', 'Q')."""
    def rule(t, date, h, w, state):
        if freq == "D":
            return 1.0
        p = date.to_period(freq)
        new = state.get("last_period") is not None and p != state["last_period"]
        state["last_period"] = p
        return 1.0 if new else 0.0
    return rule


def band(threshold: float) -> Rule:
    """Trade fully only when the total drift sum|w* - h| exceeds the threshold."""
    return lambda t, d, h, w, s: 1.0 if np.abs(w - h).sum() > threshold else 0.0


def constant_fraction(f: float) -> Rule:
    return lambda t, d, h, w, s: float(f)


def buy_and_hold() -> Rule:
    return lambda t, d, h, w, s: 0.0


def precomputed(fractions: np.ndarray) -> Rule:
    return lambda t, d, h, w, s: float(fractions[t])


# ---------------------------------------------------------------- simulation
def run_backtest(targets: pd.DataFrame, returns: pd.DataFrame, rule: Rule,
                 cost_bps: float = 10.0, initial: np.ndarray | None = None,
                 gate: Callable[[int, np.ndarray, np.ndarray], float] | None = None
                 ) -> BacktestResult:
    """Simulate a strategy. ``targets`` and ``returns`` must share an index.

    ``gate`` (optional) overrides ``rule`` with a state-dependent fraction
    computed from (t, holdings, target), e.g. the learned rebalancing network.
    """
    assert targets.index.equals(returns.index), "targets and returns must align"
    assert list(targets.columns) == list(returns.columns)
    W = targets.to_numpy(dtype=float)
    R = returns.to_numpy(dtype=float)
    T, N = W.shape
    c = cost_bps / 1e4
    h = W[0].copy() if initial is None else np.asarray(initial, float).copy()
    net = np.empty(T); gross = np.empty(T); turn = np.empty(T); frac = np.empty(T)
    held = np.empty((T, N))
    state: dict = {}
    dates = targets.index
    for t in range(T):
        f = gate(t, h, W[t]) if gate is not None else rule(t, dates[t], h, W[t], state)
        w = h + f * (W[t] - h)
        tr = np.abs(w - h).sum()
        g = w @ R[t]
        net[t] = (1 - c * tr) * (1 + g) - 1
        gross[t], turn[t], frac[t], held[t] = g, tr, f, w
        h = w * (1 + R[t]) / (1 + g)
    idx = targets.index
    return BacktestResult(pd.Series(net, idx), pd.Series(gross, idx), pd.Series(turn, idx),
                          pd.DataFrame(held, idx, targets.columns), pd.Series(frac, idx))
