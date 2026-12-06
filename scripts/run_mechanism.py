"""Why does training at a high cost help? A mechanism test.

Hypothesis: the 50 bps training cost works as a smoothness regulariser on the
policy's targets, not because of anything specific to costs. If so, a model
trained at the true 10 bps cost should recover the benefit when we either
(a) add an explicit penalty on squared day-to-day target changes, or
(b) smooth its targets after training with an exponential moving average.

Free-form MLP (search config 41), 5 seeds, scored on validation at 10 bps.

    python scripts/run_mechanism.py        # ~5 min on 4 cores

Output: results/mechanism.csv. Written with AI assistance (Claude).
"""
from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rebalance import backtest as bt  # noqa: E402
from rebalance.features import FeatureConfig  # noqa: E402
from rebalance.pipeline import evaluate, fit_policy, load_data, policy_targets, prepare  # noqa: E402
from rebalance.train import PolicyConfig  # noqa: E402

FREE = dict(arch="mlp", hidden=(64, 32), lr=3e-3, weight_decay=0.1, dropout=0.3, prior="none",
            epochs=150, patience=25)
FEATS = FeatureConfig(lookbacks=[20], corr_mode="pairs", market=False)
SEEDS = range(5)
VARIANTS = ([("train@10", {"train_cost_bps": 10.0}, None), ("train@50", {"train_cost_bps": 50.0}, None)]
            + [(f"train@10 + smooth {l:g}", {"train_cost_bps": 10.0, "smooth_penalty": l}, None)
               for l in (0.3, 1, 3, 10, 30)]
            + [(f"train@10 + EMA {h}d", {"train_cost_bps": 10.0}, h) for h in (5, 20, 60)])
_D = _P = None


def mechanics(tg):
    n = tg.shape[1]
    return {"target_change": float(tg.diff().abs().sum(1).mean()),
            "dist_from_ew": float((tg - 1 / n).abs().sum(1).mean()),
            "eff_n": float((1 / (tg ** 2).sum(1)).mean())}


def job(arg):
    (name, pol, ema), seed = arg
    torch.set_num_threads(1)
    res = fit_policy(_D, _P, PolicyConfig(**{**FREE, **pol, "seed": seed, "eval_cost_bps": 10.0}))
    rows = []
    for split in ("val", "test"):
        tg = policy_targets(res.model, _D, _P, split)
        if ema:
            tg = tg.ewm(halflife=ema).mean()
            tg = tg.div(tg.sum(1), axis=0)
        m, _ = evaluate(tg, _D, split, bt.full_daily(), 10.0)
        rows.append({"variant": name, "seed": seed, "split": split, "best_epoch": res.best_epoch,
                     **{k: m[k] for k in ("score", "sharpe", "ann_vol", "ann_turnover")}, **mechanics(tg)})
    return rows


def main():
    global _D, _P
    _D = load_data("french")
    _P = prepare(_D, FEATS)
    jobs = [(v, s) for v in VARIANTS for s in SEEDS]
    out = []
    with mp.get_context("fork").Pool(4) as pool:
        for r in pool.imap_unordered(job, jobs):
            out += r
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "results" / "mechanism.csv", index=False)
    order = [v[0] for v in VARIANTS]
    summ = (df.groupby(["split", "variant"])[["score", "sharpe", "ann_turnover", "target_change", "eff_n", "best_epoch"]]
            .mean().round(4))
    for split in ("val", "test"):
        print(f"== {split}\n", summ.loc[split].reindex(order).to_string())


if __name__ == "__main__":
    main()
