"""Tests for bring-your-own-data loading and the `rebalance evaluate` protocol.
Written with AI assistance (Claude)."""
import numpy as np
import pandas as pd
import pytest

from rebalance.cli import main
from rebalance.data import infer_frequency, load_csv, synthetic_returns
from rebalance.evaluate import EvalConfig, _breakeven, evaluate_universe, mix_verdict, parse_weights


@pytest.fixture(scope="module")
def rets():
    r, f = synthetic_returns(n_assets=3, n_days=900, seed=3)
    return r, f["RF"]


def _write_prices(r, path, start=100.0):
    (start * (1 + r).cumprod()).to_csv(path)


def test_load_csv_prices_round_trip(rets, tmp_path):
    r, _ = rets
    p = tmp_path / "prices.csv"
    _write_prices(r, p)
    got, rf, freq = load_csv(p)                       # auto-detects prices
    assert freq == "daily" and rf is None
    pd.testing.assert_frame_equal(got, r.iloc[1:], check_freq=False, check_names=False,
                                  check_exact=False, atol=1e-10)


def test_load_csv_units_and_risk_free(rets, tmp_path):
    r, _ = rets
    pct = (r * 100).assign(CASH=0.01)
    p = tmp_path / "pct.csv"
    pct.to_csv(p)
    got, rf, _ = load_csv(p, kind="percent", rf_column="CASH")
    assert list(got.columns) == list(r.columns)        # CASH removed from the assets
    assert np.allclose(got.to_numpy(), r.to_numpy()) and np.allclose(rf, 0.0001)
    got2, rf2, _ = load_csv(p, kind="percent", rf_column="CASH", rf_is_asset=True)
    assert "CASH" in got2.columns and np.allclose(rf2, 0.0001)


def test_load_csv_aligns_late_starting_asset(rets, tmp_path):
    r, _ = rets
    px = 100 * (1 + r).cumprod()
    px.iloc[:200, 0] = np.nan                         # first asset lists later
    p = tmp_path / "late.csv"
    px.to_csv(p)
    got, _, _ = load_csv(p)
    assert got.index[0] == r.index[201] and not got.isna().any().any()   # first full return
    assert np.allclose(got.to_numpy(), r.iloc[201:].to_numpy())


def test_load_csv_rejects_bad_files(tmp_path):
    p = tmp_path / "one.csv"
    pd.DataFrame({"A": range(200)}, index=pd.bdate_range("2020-01-01", periods=200)).to_csv(p)
    with pytest.raises(ValueError, match="two asset"):
        load_csv(p)


def test_infer_frequency():
    assert infer_frequency(pd.bdate_range("2020", periods=50)) == "daily"
    assert infer_frequency(pd.date_range("2020", periods=50, freq="W-FRI")) == "weekly"
    assert infer_frequency(pd.date_range("2020", periods=50, freq="ME")) == "monthly"


def test_parse_weights():
    w = parse_weights("A=3,B=1", ["A", "B", "C"])
    assert w == {"A": 0.75, "B": 0.25, "C": 0.0}
    with pytest.raises(ValueError):
        parse_weights("Z=1", ["A", "B"])


def test_breakeven_interpolates():
    a = pd.Series([1.0, 0.8, 0.4], index=[0, 10, 50])
    b = pd.Series([0.6, 0.6, 0.6], index=[0, 10, 50])
    assert _breakeven(a, b) == pytest.approx(10 + 40 * 0.2 / 0.4)
    assert _breakeven(b, a) == 0.0
    assert _breakeven(a + 1, b) == float("inf")


def test_evaluate_universe_protocol(rets):
    r, rf = rets
    cfg = EvalConfig(weights={"I00": .5, "I01": .3, "I02": .2}, test_start=str(r.index[650].date()),
                     n_boot=50, cost_grid=[0, 10, 50])
    res = evaluate_universe(r, rf, "daily", cfg, verbose=False)
    t = res.table
    assert {"Yours", "1/N", "MinVar", "Blend"} == set(t.target)
    assert res.recommended in t.index and res.reference == "Yours | monthly"
    assert (t.ci_lo <= t.diff_vs_ref + 1e-9).all() and (t.diff_vs_ref <= t.ci_hi + 1e-9).all()
    assert t.loc["Yours | never", "ann_turnover"] == 0
    assert t.loc["Yours | daily", "max_drift"] < 1e-9     # always back at target
    # selection never sees the test period
    assert res.periods["selection"][1] < res.periods["test"][0]
    lines, tab = mix_verdict(res)
    assert "Yours | band 0.1" in tab.index and lines


def test_cli_evaluate_and_recommend(rets, tmp_path, capsys):
    r, _ = rets
    p = tmp_path / "prices.csv"
    _write_prices(r, p)
    out = tmp_path / "rep"
    main(["evaluate", "--returns", str(p), "--weights", "I00=0.6,I01=0.4", "--n-boot", "50",
          "--out", str(out)])
    assert (out / "report.md").exists() and (out / "cost_curve.png").exists()
    assert "How often to rebalance" in (out / "report.md").read_text()
    h = tmp_path / "h.csv"
    pd.Series({"I00": 61000, "I01": 39000}, name="dollars").rename_axis("asset").to_csv(h)
    main(["recommend", "--returns", str(p), "--holdings", str(h), "--weights", "I00=0.6,I01=0.4",
          "--target", "weights", "--rule", "band:0.05"])
    assert "No trade needed" in capsys.readouterr().out
