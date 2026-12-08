"""Walk-forward evaluation: does choosing a model on the most recent five
years work across many periods, or does it chase the last regime?

For every test year Y from 2005 to 2025:
  train      = 1990 .. Y-6   (expanding window)
  validation = Y-5 .. Y-1    (all choices for year Y are made here)
  test       = Y             (evaluated once)

Each candidate is retrained for every year (3 seeds, averaged), traded
monthly at 10 bps. "Selected" picks, each year, the candidate with the best
validation score, so it uses only information available at the time.

The yearly test targets of each strategy are joined into one target series
and run through one backtest over 2005-2025, so holdings carry across year
boundaries and moving to a new year's target (or a newly selected model) is
charged like any other trade. An earlier version backtested each year on its
own, which started every year at the new target for free.

    python scripts/run_walkforward.py            # ~15 min on 4 cores

Outputs results/walkforward_years.csv and results/walkforward_daily.csv.
Written with AI assistance (Claude).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rebalance import backtest as bt  # noqa: E402
from rebalance.features import FeatureConfig  # noqa: E402
from rebalance.metrics import sharpe_diff_ci, summarize  # noqa: E402
from rebalance.pipeline import (Data, baseline_targets, evaluate, fit_policy, load_data,  # noqa: E402
                                policy_targets, prepare)
from rebalance.train import PolicyConfig  # noqa: E402

RES = ROOT / "results"
COST = 10.0
SEEDS = (0, 1, 2)
MULTI = {"lookbacks": [5, 20, 60, 126, 252], "corr_mode": "avg", "corr_window": 60, "market": True}
NOTEBOOK = {"lookbacks": [20], "corr_mode": "pairs", "market": False}
# Learned candidates use the configurations chosen by the original random search.
FREE = dict(arch="mlp", hidden=(64, 32), lr=3e-3, weight_decay=0.1, dropout=0.3, prior="none")
TILT = dict(arch="mlp", hidden=(32,), lr=1e-3, weight_decay=0.1, dropout=0.1)
CANDIDATES = {
    "1/N": ("baseline", "ew"),
    "MinVar": ("baseline", "minvar"),
    "Blend 50/50": ("baseline", "blend"),
    "MLP-free @10": ("policy", (NOTEBOOK, {**FREE, "train_cost_bps": 10.0})),
    "MLP-free @50": ("policy", (NOTEBOOK, {**FREE, "train_cost_bps": 50.0})),
    "MLP-tilt MinVar": ("policy", (MULTI, {**TILT, "prior": "minvar", "train_cost_bps": 10.0})),
    "MLP-tilt 1/N @50": ("policy", (MULTI, {**TILT, "prior": "ew", "train_cost_bps": 50.0})),
}

_DATA = None


def year_data(full: Data, year: int) -> Data:
    r = full.returns
    splits = {"train": r.loc["1990":str(year - 6)].index,
              "val": r.loc[str(year - 5):str(year - 1)].index,
              "test": r.loc[str(year)].index}
    return Data(full.returns, full.factors, splits)


def run_job(job):
    year, name = job
    torch.set_num_threads(1)
    d = year_data(_DATA, year)
    kind, spec = CANDIDATES[name]
    if kind == "baseline":
        tg = {s: baseline_targets(spec, d, s) for s in ("val", "test")}
    else:
        feats, pol = spec
        prep = prepare(d, FeatureConfig(**{**FeatureConfig().__dict__, **feats}))
        tgs = []
        for seed in SEEDS:
            cfg = PolicyConfig(**{**pol, "seed": seed, "epochs": 150, "patience": 25})
            res = fit_policy(d, prep, cfg)
            tgs.append({s: policy_targets(res.model, d, prep, s, cfg.prior) for s in ("val", "test")})
        tg = {s: sum(x[s] for x in tgs) / len(tgs) for s in ("val", "test")}
    out = {"year": year, "candidate": name}
    m, _ = evaluate(tg["val"], d, "val", bt.calendar("M"), COST)
    out.update({f"val_{k}": v for k, v in m.items() if k in ("score", "sharpe", "ann_vol", "ann_return", "ann_turnover")})
    out["test_targets"] = tg["test"]
    w = tg["test"].mean()
    out["test_mean_weights"] = w.to_dict()
    return out


def continuous_backtest(parts: list, returns: pd.DataFrame, cost_bps: float = COST):
    """Join yearly test targets into one series and backtest it in one go, so
    holdings and trading costs carry over from one year to the next."""
    tgt = pd.concat(parts).sort_index()
    return bt.run_backtest(tgt, returns.loc[tgt.index], bt.calendar("M"), cost_bps)


def main():
    global _DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2005)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    _DATA = load_data("french")
    jobs = [(y, c) for y in range(a.start, a.end + 1) for c in CANDIDATES]
    rows = []
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs)):
            rows.append(r)
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows).sort_values(["year", "candidate"]).reset_index(drop=True)
    # one continuous backtest per candidate, plus the validation-selected strategy
    picks = {int(y): g.sort_values("val_score").iloc[-1].candidate for y, g in df.groupby("year")}
    df["selected"] = df.apply(lambda r: picks[r.year] == r.candidate, axis=1)
    parts = {name: list(df[df.candidate == name].test_targets) for name in CANDIDATES}
    parts["Selected on last 5 years"] = list(df[df.selected].sort_values("year").test_targets)
    RUNS = RES / "runs"; RUNS.mkdir(exist_ok=True)
    pd.to_pickle({"parts": parts, "picks": picks}, RUNS / "walkforward_targets.pkl")
    results = {name: continuous_backtest(p, _DATA.returns) for name, p in parts.items()}
    daily = pd.DataFrame({k: r.net for k, r in results.items()})
    daily.index.name = "Date"
    # per-year test statistics, cut from the continuous backtests
    for i, r in df.iterrows():
        res = results[r.candidate]
        seg = res.net[res.net.index.year == r.year]
        m = summarize(seg, _DATA.rf, res.turnover.loc[seg.index], None, 5.0)
        for k in ("score", "sharpe", "ann_vol", "ann_return", "ann_turnover"):
            df.loc[i, f"test_{k}"] = m[k]
    df.drop(columns=["test_targets"]).to_csv(RES / "walkforward_years.csv", index=False)
    daily.to_csv(RES / "walkforward_daily.csv")
    rf = _DATA.factors["RF"]
    summ = []
    for c in daily:
        m = summarize(daily[c], rf, results[c].turnover)
        ci = sharpe_diff_ci(daily[c], daily["1/N"], rf, n_boot=2000)
        summ.append({"strategy": c, **{k: m[k] for k in ("sharpe", "ann_return", "ann_vol", "max_drawdown", "ann_turnover")},
                     "dsharpe_vs_1N": ci["diff"], "lo": ci["lo"], "hi": ci["hi"]})
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / "walkforward_summary.csv", index=False)
    (RES / "walkforward_picks.json").write_text(json.dumps({int(k): v for k, v in picks.items()}, indent=1))
    print(summ.round(3).to_string(index=False))
    print("picks:", picks)


if __name__ == "__main__":
    main()
