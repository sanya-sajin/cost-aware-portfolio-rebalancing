"""Walk-forward evaluation of the trading rules: is "how to trade" robust
across many periods, or was the single 2020-2025 test window lucky?

The main study tunes the band threshold and the constant fraction on one
validation window (2015-2019) and tests once (2020-2025). Its strongest
trading-rule finding (partial trading lifts the noisy TwoStage target from
Sharpe 0.22 to 0.52) therefore rests on one test window. This script repeats
the whole protocol for every test year Y:

  train      = start .. Y-6   (expanding window; fits TwoStage and the MLP)
  validation = Y-5 .. Y-1     (band threshold and fraction are tuned here)
  test       = Y              (evaluated once)

The yearly test segments are stitched into one continuous backtest, so
holdings carry over from one year to the next and every trade is charged.
Rule parameters change on the first trading day of each year, when that
year's tuned value becomes available.

Targets: 1/N, MinVar, TwoStage and (unless --no-mlp) the free-form MLP
trained at 50 bps, the training cost the main study chose on validation.
Rules: daily, monthly, band, fraction, hold. The learned gate is left out:
retraining it for every year and cost is the slow part of the main study,
and it never beat a tuned constant fraction there.

    python scripts/run_walkforward_rules.py                  # about 10 min on 4 cores
    python scripts/run_walkforward_rules.py --no-mlp         # about 2 min
    python scripts/run_walkforward_rules.py --source synthetic --no-mlp   # offline check

Outputs go to results/walkforward_rules/ (or results_synthetic/...):
  params.csv    tuned band threshold and fraction per year, target and cost
  daily.csv     stitched daily net returns of every target x rule x cost
  by_year.csv   per-year Sharpe, return and turnover of every strategy
  summary.csv   whole-period statistics, with bootstrap 95% intervals for the
                Sharpe gain over (a) the same target traded monthly and
                (b) 1/N traded monthly, and the share of years the rule beat
                monthly trading of the same target
  summary.md    the same, as a readable table

Written with AI assistance (Claude); the protocol, the choice of targets
and rules, and the questions it answers are ours.
"""
from __future__ import annotations

import argparse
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
from rebalance import pipeline  # noqa: E402
from rebalance.pipeline import (Data, baseline_targets, fit_policy, load_data,  # noqa: E402
                                policy_targets, prepare, tune_on_val)
from rebalance.train import PolicyConfig  # noqa: E402

RULES = ("daily", "monthly", "band", "fraction", "hold")
RISK_PENALTY = 5.0
# TwoStage uses the feature set the main study's random search chose ("multi").
MULTI = {"lookbacks": [5, 20, 60, 126, 252], "corr_mode": "avg", "corr_window": 60, "market": True}
NOTEBOOK = {"lookbacks": [20], "corr_mode": "pairs", "market": False}
FREE = dict(arch="mlp", hidden=(64, 32), lr=3e-3, weight_decay=0.1, dropout=0.3,
            prior="none", train_cost_bps=50.0)

_DATA: Data | None = None
_ARGS: argparse.Namespace | None = None


def year_data(full: Data, year: int, val_years: int, train_start: pd.Timestamp) -> Data:
    r = full.returns
    splits = {"train": r.loc[train_start:str(year - val_years - 1)].index,
              "val": r.loc[str(year - val_years):str(year - 1)].index,
              "test": r.loc[str(year)].index}
    return Data(full.returns, full.factors, splits)


def _fcfg(over: dict) -> FeatureConfig:
    return FeatureConfig(**{**FeatureConfig().__dict__, **over})


def year_job(year: int) -> dict:
    """Targets for one year's validation and test windows, and the rule
    parameters tuned on that validation window at every cost."""
    torch.set_num_threads(1)
    a = _ARGS
    d = year_data(_DATA, year, a.val_years, a.train_start)
    prep = prepare(d, _fcfg(MULTI))
    tg = {
        "1/N": {s: baseline_targets("ew", d, s) for s in ("val", "test")},
        "MinVar": {s: baseline_targets("minvar", d, s) for s in ("val", "test")},
        "TwoStage": {s: baseline_targets("twostage", d, s, prep) for s in ("val", "test")},
    }
    if a.mlp:
        fprep = prepare(d, _fcfg(NOTEBOOK))
        ens = []
        for seed in range(a.seeds):
            cfg = PolicyConfig(**{**FREE, "seed": seed, "epochs": 150, "patience": 25})
            res = fit_policy(d, fprep, cfg)
            ens.append({s: policy_targets(res.model, d, fprep, s) for s in ("val", "test")})
        tg["MLP-free"] = {s: sum(e[s] for e in ens) / len(ens) for s in ("val", "test")}
    params = []
    for cost in a.costs:
        for name, t in tg.items():
            params.append({"year": year, "target": name, "cost_bps": cost,
                           "band": tune_on_val(t["val"], d, "band", cost, RISK_PENALTY),
                           "fraction": tune_on_val(t["val"], d, "fraction", cost, RISK_PENALTY)})
    return {"year": year, "test_targets": {k: v["test"] for k, v in tg.items()}, "params": params}


def yearly_rule(kind: str, by_year: dict) -> bt.Rule:
    """A band or constant-fraction rule whose parameter switches each year."""
    def rule(t, date, h, w, state):
        p = by_year[date.year]
        if kind == "band":
            return 1.0 if np.abs(w - h).sum() > p else 0.0
        return float(p)
    return rule


def make_rule(name: str, by_year: dict | None) -> bt.Rule:
    return {"daily": bt.full_daily, "monthly": lambda: bt.calendar("M"),
            "hold": bt.buy_and_hold}.get(name, lambda: yearly_rule(name, by_year))()


def run(a: argparse.Namespace) -> Path:
    global _DATA, _ARGS
    if a.fraction_grid:
        pipeline.FRACTION_GRID[:] = sorted(a.fraction_grid)   # read by tune_on_val in every worker
    _DATA = load_data(a.source)
    first = _DATA.returns.index[0] + pd.Timedelta(days=int(a.warmup * 365 / 252) + 30)
    a.train_start = max(first, pd.Timestamp("1990-01-01"))
    _ARGS = a
    years = list(range(a.start, a.end + 1))
    out = ROOT / ("results" if a.source == "french" else "results_synthetic") / a.out_name
    out.mkdir(parents=True, exist_ok=True)

    if a.workers > 1:
        with mp.get_context("fork").Pool(a.workers) as pool:
            jobs = []
            for i, r in enumerate(pool.imap_unordered(year_job, years)):
                jobs.append(r)
                print(f"year {r['year']} done ({i + 1}/{len(years)})", flush=True)
    else:
        jobs = [year_job(y) for y in years]
    jobs.sort(key=lambda j: j["year"])
    params = pd.DataFrame([p for j in jobs for p in j["params"]])
    params.to_csv(out / "params.csv", index=False)
    targets = {n: pd.concat([j["test_targets"][n] for j in jobs]) for n in jobs[0]["test_targets"]}

    # One continuous backtest per target x rule x cost over the stitched years.
    rets, rf = _DATA.returns, _DATA.rf
    daily, turn = {}, {}
    for cost in a.costs:
        for name, tgt in targets.items():
            p = params[(params.target == name) & (params.cost_bps == cost)].set_index("year")
            for rule in RULES:
                by_year = p[rule].to_dict() if rule in ("band", "fraction") else None
                res = bt.run_backtest(tgt, rets.loc[tgt.index], make_rule(rule, by_year), cost)
                key = (name, rule, cost)
                daily[key], turn[key] = res.net, res.turnover
    net = pd.DataFrame(daily)
    net.columns = [f"{n}|{r}|{c:g}" for n, r, c in net.columns]
    net.index.name = "Date"
    net.to_csv(out / "daily.csv", float_format="%.7g")

    # Per-year statistics.
    rows = []
    for (name, rule, cost), s in daily.items():
        for y, seg in s.groupby(s.index.year):
            m = summarize(seg, rf, turn[(name, rule, cost)].loc[seg.index], None, RISK_PENALTY)
            rows.append({"year": y, "target": name, "rule": rule, "cost_bps": cost,
                         "sharpe": m["sharpe"], "ann_return": m["ann_return"],
                         "ann_turnover": m["ann_turnover"]})
    by_year = pd.DataFrame(rows)
    by_year.to_csv(out / "by_year.csv", index=False)

    # Whole-period summary with bootstrap intervals.
    summ = []
    for (name, rule, cost), s in daily.items():
        m = summarize(s, rf, turn[(name, rule, cost)], None, RISK_PENALTY)
        own = daily[(name, "monthly", cost)]
        bench = daily[("1/N", "monthly", cost)]
        ci_own = sharpe_diff_ci(s, own, rf, n_boot=a.n_boot)
        ci_ew = sharpe_diff_ci(s, bench, rf, n_boot=a.n_boot)
        yy = by_year[(by_year.target == name) & (by_year.cost_bps == cost)]
        piv = yy.pivot(index="year", columns="rule", values="ann_return")
        beat = float((piv[rule] > piv["monthly"]).mean()) if rule != "monthly" else np.nan
        summ.append({"target": name, "rule": rule, "cost_bps": cost,
                     "sharpe": m["sharpe"], "ann_return": m["ann_return"], "ann_vol": m["ann_vol"],
                     "max_drawdown": m["max_drawdown"], "ann_turnover": m["ann_turnover"],
                     "dsharpe_vs_monthly": ci_own["diff"], "lo_vs_monthly": ci_own["lo"],
                     "hi_vs_monthly": ci_own["hi"],
                     "dsharpe_vs_1N": ci_ew["diff"], "lo_vs_1N": ci_ew["lo"], "hi_vs_1N": ci_ew["hi"],
                     "share_years_beat_monthly": beat})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)
    write_markdown(summ, params, out, years)
    print(summ[summ.cost_bps == a.costs[0]].round(3).to_string(index=False))
    return out


def write_markdown(summ: pd.DataFrame, params: pd.DataFrame, out: Path, years: list) -> None:
    lines = [f"# Walk-forward of trading rules, {years[0]}-{years[-1]}", "",
             "Each year's band threshold and fraction were tuned on the previous five years only. "
             "Sharpe gains are against the same target traded fully each month, with stationary "
             "bootstrap 95% intervals. 'Years won' is the share of calendar years in which the rule's "
             "net return beat monthly trading of the same target.", "",
             "Buy and hold is reported for completeness but is not a property of the target: in a "
             "continuous walk-forward it is the first year's target left to drift for the whole period "
             "(for TwoStage, 100% in one industry from the start).", ""]
    for cost, g in summ.groupby("cost_bps"):
        lines += [f"## {cost:g} bps", "",
                  "| Target | Rule | Sharpe | Gain vs monthly [95% CI] | Turnover / yr | Years won |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for _, r in g.iterrows():
            gain = ("—" if r.rule == "monthly" else
                    f"{r.dsharpe_vs_monthly:+.2f} [{r.lo_vs_monthly:+.2f}, {r.hi_vs_monthly:+.2f}]")
            won = "—" if r.rule == "monthly" else f"{r.share_years_beat_monthly:.0%}"
            lines.append(f"| {r.target} | {r.rule} | {r.sharpe:.2f} | {gain} | "
                         f"{r.ann_turnover:.1f} | {won} |")
        lines.append("")
    p = params.groupby(["target", "cost_bps"])[["band", "fraction"]].agg(["median", "min", "max"])
    lines += ["## Tuned parameters across years", "", p.round(3).to_markdown(), ""]
    (out / "summary.md").write_text("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", default="french", choices=["french", "synthetic"])
    ap.add_argument("--start", type=int, default=None, help="first test year (default 2005)")
    ap.add_argument("--end", type=int, default=None, help="last test year (default 2025)")
    ap.add_argument("--val-years", type=int, default=5)
    ap.add_argument("--costs", type=float, nargs="+", default=[10.0, 25.0, 50.0])
    ap.add_argument("--no-mlp", dest="mlp", action="store_false", help="skip the retrained MLP target")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--fraction-grid", type=float, nargs="+", default=None,
                    help="constant fractions to tune over (default: the main study's grid)")
    ap.add_argument("--out-name", default="walkforward_rules", help="output folder under results/")
    ap.add_argument("--warmup", type=int, default=300, help="days of history needed before training")
    a = ap.parse_args(argv)
    if a.source == "synthetic":
        a.start = a.start or 2009
        a.end = a.end or 2012
        a.val_years = min(a.val_years, 3)
    a.start = a.start or 2005
    a.end = a.end or 2025
    run(a)


if __name__ == "__main__":
    main()
