"""Tests for the walk-forward of trading rules (scripts/run_walkforward_rules.py):
windows never overlap or look ahead, and yearly-tuned rules switch parameter
on the first day of each year. Written with AI assistance (Claude)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from rebalance import backtest as bt
from rebalance.pipeline import load_data

_SPEC = importlib.util.spec_from_file_location(
    "run_walkforward_rules", Path(__file__).resolve().parents[1] / "scripts" / "run_walkforward_rules.py")
wfr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wfr)


def test_year_windows_are_ordered_and_disjoint():
    data = load_data("synthetic")
    start = data.returns.index[0] + pd.Timedelta(days=400)
    d = wfr.year_data(data, 2011, 3, start)
    tr, va, te = d.splits["train"], d.splits["val"], d.splits["test"]
    assert tr.max() < va.min() and va.max() < te.min()
    assert set(te.year) == {2011}
    assert set(va.year) == {2008, 2009, 2010}
    assert tr.max().year == 2007


def test_yearly_fraction_switches_on_new_year():
    idx = pd.bdate_range("2010-12-27", "2011-01-07")
    cols = ["a", "b"]
    targets = pd.DataFrame([[0.5, 0.5]] * len(idx), index=idx, columns=cols)
    rets = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (len(idx), 2)), index=idx, columns=cols)
    rule = wfr.make_rule("fraction", {2010: 0.1, 2011: 0.7})
    res = bt.run_backtest(targets, rets, rule, 10.0)
    assert np.allclose(res.fractions[res.fractions.index.year == 2010], 0.1)
    assert np.allclose(res.fractions[res.fractions.index.year == 2011], 0.7)


def test_yearly_band_trades_only_above_that_years_threshold():
    rule = wfr.make_rule("band", {2010: 0.05, 2011: 0.5})
    h, w = np.array([0.4, 0.6]), np.array([0.5, 0.5])          # drift 0.2
    assert rule(0, pd.Timestamp("2010-06-01"), h, w, {}) == 1.0
    assert rule(0, pd.Timestamp("2011-06-01"), h, w, {}) == 0.0


def test_fixed_rules_match_backtester():
    assert wfr.make_rule("daily", None)(0, pd.Timestamp("2010-01-04"), None, None, {}) == 1.0
    assert wfr.make_rule("hold", None)(0, pd.Timestamp("2010-01-04"), None, None, {}) == 0.0
