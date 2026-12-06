"""Checks against the real French data; skipped when data/raw has no files.
Written with AI assistance (Claude)."""
from pathlib import Path

import pytest

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
pytestmark = pytest.mark.skipif(not (RAW / "10_Industry_Portfolios_Daily_CSV.zip").exists(),
                                reason="French data not downloaded")


def test_reproduces_notebook_monthly_benchmark():
    from rebalance import backtest as bt
    from rebalance.data import load_industries
    from rebalance.targets import equal_weight
    r = load_industries(10).loc["1990":"2014"]
    res = bt.run_backtest(equal_weight(r.index, r.columns), r, bt.calendar("M"), cost_bps=0)
    # Soumya's notebook: "Ending value of $1 before trading costs: $13.33"
    assert res.wealth.iloc[-1] == pytest.approx(13.3281, abs=1e-4)


def test_data_is_complete():
    from rebalance.data import load_factors, load_industries
    r, f = load_industries(10), load_factors()
    assert r.isna().sum().sum() == 0 and r.shape[1] == 10
    assert r.index.min().year <= 1988 and r.index.max().year >= 2025
    assert f.index.equals(f.index.sort_values())
