"""Correctness tests for the data parser, features, backtester, objective and metrics.
Written with AI assistance (Claude)."""
import numpy as np
import pandas as pd
import pytest
import torch

from rebalance import backtest as bt
from rebalance.data import parse_french_table, synthetic_returns
from rebalance.features import FeatureConfig, average_correlation, build_features, raw_sequences
from rebalance.metrics import sharpe_diff_ci, summarize
from rebalance.targets import equal_weight, min_variance
from rebalance.train import net_returns_full_trade


@pytest.fixture(scope="module")
def data():
    r, f = synthetic_returns(n_assets=5, n_days=800, seed=1)
    return r, f


# ------------------------------------------------------------- data parsing
FAKE = """This file was created by CMPT_IND_RETS_DAILY using the 202510 CRSP database.

  Average Value Weighted Returns -- Daily
,NoDur,Durbl
19900102,    1.04,    3.18
19900103,   -0.36,  -99.99

  Average Equal Weighted Returns -- Daily
,NoDur,Durbl
19900102,    9.00,    9.00
"""


def test_parse_french_table_selects_table_and_converts_units():
    df = parse_french_table(FAKE, "Average Value Weighted Returns -- Daily")
    assert list(df.columns) == ["NoDur", "Durbl"]
    assert len(df) == 2
    assert df.iloc[0, 0] == pytest.approx(0.0104)
    assert np.isnan(df.iloc[1, 1])  # -99.99 is French's missing-value code
    assert df.index[0] == pd.Timestamp("1990-01-02")


# ------------------------------------------------------------- features
def test_features_do_not_look_ahead(data):
    r, f = data
    cfg = FeatureConfig(lookbacks=[5, 20], corr_mode="pairs", market=True)
    base = build_features(r, f, cfg)
    t = 400
    r2, f2 = r.copy(), f.copy()
    r2.iloc[t:] += 0.05          # change today and all future returns
    f2.iloc[t:] += 0.05
    shocked = build_features(r2, f2, cfg)
    # features up to and including day t must be unchanged
    pd.testing.assert_frame_equal(base.iloc[: t + 1], shocked.iloc[: t + 1])
    assert not base.iloc[t + 1:].equals(shocked.iloc[t + 1:])


def test_average_correlation_matches_brute_force(data):
    r, _ = data
    w = 60
    fast = average_correlation(r, w).iloc[-1]
    win = r.iloc[-w:]
    s = win.std().to_numpy(); c = win.corr().to_numpy()
    iu = np.triu_indices(len(s), 1)
    brute = (c[iu] * s[iu[0]] * s[iu[1]]).sum() / (s[iu[0]] * s[iu[1]]).sum()
    assert fast == pytest.approx(brute, rel=1e-8)


def test_raw_sequences_end_the_day_before(data):
    r, _ = data
    idx = r.index[100:110]
    seq = raw_sequences(r, idx, 20)
    assert seq.shape == (10, 20, r.shape[1])
    np.testing.assert_allclose(seq[0, -1], r.iloc[99].to_numpy())


# ------------------------------------------------------------- backtester
def notebook_monthly_benchmark(r):
    """Independent re-implementation of the loop in Soumya's notebook (cell 2)."""
    target = np.full(r.shape[1], 1 / r.shape[1]); w = target.copy(); out = []; prev = None
    for date, row in r.iterrows():
        if prev is None or date.to_period("M") != prev:
            w = target.copy()
        g = w @ row.to_numpy(); out.append(g)
        w = w * (1 + row.to_numpy()) / (1 + g); prev = date.to_period("M")
    return np.array(out)


def test_monthly_rebalance_matches_notebook(data):
    r, _ = data
    res = bt.run_backtest(equal_weight(r.index, r.columns), r, bt.calendar("M"), cost_bps=0)
    np.testing.assert_allclose(res.gross.to_numpy(), notebook_monthly_benchmark(r), atol=1e-12)


def test_weights_valid_and_costs_reduce_wealth(data):
    r, _ = data
    tg = equal_weight(r.index, r.columns)
    w0 = bt.run_backtest(tg, r, bt.full_daily(), 0).wealth.iloc[-1]
    res = bt.run_backtest(tg, r, bt.full_daily(), 25)
    np.testing.assert_allclose(res.weights.sum(axis=1), 1.0)
    assert (res.weights >= -1e-12).all().all()
    assert res.wealth.iloc[-1] < w0


def test_fraction_extremes(data):
    r, _ = data
    rng = np.random.default_rng(0)
    raw = rng.random(r.shape); tg = pd.DataFrame(raw / raw.sum(1, keepdims=True), r.index, r.columns)
    full = bt.run_backtest(tg, r, bt.full_daily(), 10)
    one = bt.run_backtest(tg, r, bt.constant_fraction(1.0), 10)
    np.testing.assert_allclose(full.net, one.net)
    hold = bt.run_backtest(tg, r, bt.constant_fraction(0.0), 10)
    assert hold.turnover.sum() == 0


def test_torch_objective_matches_backtester(data):
    r, _ = data
    rng = np.random.default_rng(2)
    raw = rng.random(r.shape); tg = pd.DataFrame(raw / raw.sum(1, keepdims=True), r.index, r.columns)
    ref = bt.run_backtest(tg, r, bt.full_daily(), 10).net.to_numpy()
    got = net_returns_full_trade(torch.tensor(tg.to_numpy()), torch.tensor(r.to_numpy()), 10 / 1e4).numpy()
    np.testing.assert_allclose(got, ref, atol=1e-12)


# ------------------------------------------------------------- targets & metrics
def test_min_variance_is_long_only_and_beats_ew_variance(data):
    r, _ = data
    idx = r.index[300:]
    mv = min_variance(r, idx, window=252, refit="M")
    np.testing.assert_allclose(mv.sum(axis=1), 1.0, atol=1e-8)
    assert (mv >= -1e-10).all().all()
    cov = r.iloc[48:300].cov().to_numpy()
    w = mv.iloc[0].to_numpy(); e = np.full(len(w), 1 / len(w))
    assert w @ cov @ w <= e @ cov @ e + 1e-12


def test_summary_and_bootstrap(data):
    r, f = data
    net = r.mean(axis=1)
    s = summarize(net, f["RF"])
    assert s["max_drawdown"] <= 0 and s["ann_vol"] > 0
    ci = sharpe_diff_ci(net, net, f["RF"], n_boot=50)
    assert ci["diff"] == pytest.approx(0) and ci["lo"] == pytest.approx(0)


def test_constant_policy_ignores_inputs():
    import torch
    from rebalance.models import POLICIES
    m = POLICIES["constant"](n_features=7, n_assets=10, hidden=(64, 32), dropout=0.3, zero_init=False)
    with torch.no_grad():
        m.logits.copy_(torch.randn(10))
    a = m(torch.randn(5, 7))
    b = m(torch.randn(5, 7) * 100)
    assert torch.allclose(a, b)
    assert torch.allclose(a.sum(-1), torch.ones(5))
    assert torch.allclose(POLICIES["constant"](7, 10)(torch.zeros(1, 7)), torch.full((1, 10), 0.1))
