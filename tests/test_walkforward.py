"""Regression test for the target walk-forward (scripts/run_walkforward.py):
yearly targets are backtested as one continuous run, so switching to a new
year's target is charged. Written with AI assistance (Claude)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from rebalance.pipeline import load_data

_SPEC = importlib.util.spec_from_file_location(
    "run_walkforward", Path(__file__).resolve().parents[1] / "scripts" / "run_walkforward.py")
wf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wf)


def test_switching_targets_between_years_is_charged():
    rets = load_data("synthetic").returns
    cols = rets.columns
    y1 = rets.loc["2010"].index
    y2 = rets.loc["2011"].index
    a = np.zeros(len(cols)); a[0] = 1.0
    b = np.zeros(len(cols)); b[1] = 1.0
    parts = [pd.DataFrame([a] * len(y1), index=y1, columns=cols),
             pd.DataFrame([b] * len(y2), index=y2, columns=cols)]
    res = wf.continuous_backtest(parts, rets, cost_bps=10.0)
    first = y2[0]
    assert res.turnover.loc[first] > 1.9                  # sells asset 0, buys asset 1
    assert res.net.loc[first] < res.gross.loc[first]      # and pays for it
    assert res.turnover.loc[y1[0]] == 0                   # only the very first day is free
