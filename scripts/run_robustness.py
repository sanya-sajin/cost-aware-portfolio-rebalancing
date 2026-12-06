"""Seed-level and year-level detail for the fixed-split test results.

- Each of the 10 seeds of MLP-free and MLP-tilt evaluated on its own
  (monthly trading, 10 bps), to show how much the test Sharpe depends on
  the random seed rather than reporting only the ensemble.
- Test-period Sharpe and return by calendar year for the main strategies.

Outputs results/test_by_seed.csv and results/test_by_year.csv.
Written with AI assistance (Claude).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rebalance import backtest as bt  # noqa: E402
from rebalance.features import FeatureConfig  # noqa: E402
from rebalance.pipeline import evaluate, load_data, policy_targets, prepare  # noqa: E402
from rebalance.train import PolicyConfig, build_policy  # noqa: E402

RES = ROOT / "results"


def main():
    data = load_data("french")
    rows = []
    for tag, label in (("mlpfree", "MLP-free"), ("mlp", "MLP-tilt")):
        for path in sorted((ROOT / "models").glob(f"{tag}_seed*.pt")):
            ck = torch.load(path, weights_only=False)
            spec = ck["spec"]
            pol = PolicyConfig(**{**spec["policy"], "hidden": tuple(spec["policy"]["hidden"])})
            prep = prepare(data, FeatureConfig(**spec["features"]))
            m = build_policy(pol, len(ck["feature_names"]), data.returns.shape[1])
            m.load_state_dict(ck["state_dict"]); m.eval()
            for split in ("val", "test"):
                tg = policy_targets(m, data, prep, split, pol.prior)
                met, _ = evaluate(tg, data, split, bt.calendar("M"), 10.0)
                rows.append({"model": label, "seed": pol.seed, "split": split,
                             **{k: met[k] for k in ("sharpe", "ann_return", "ann_vol", "max_drawdown")}})
    seeds = pd.DataFrame(rows)
    seeds.to_csv(RES / "test_by_seed.csv", index=False)
    print(seeds.groupby(["model", "split"]).sharpe.agg(["mean", "std", "min", "max"]).round(3))

    net = pd.read_csv(RES / "test_daily_net_10bps.csv", index_col=0, parse_dates=True)
    cols = ["1/N|monthly", "MinVar|monthly", "TwoStage|monthly", "TwoStage|fraction",
            "MLP-free|monthly", "MLP-tilt|monthly"]
    rf = data.factors["RF"].reindex(net.index)
    out = []
    for y, g in net[cols].groupby(net.index.year):
        ex = g.sub(rf.loc[g.index], axis=0)
        for c in cols:
            out.append({"year": y, "strategy": c, "return": float((1 + g[c]).prod() - 1),
                        "sharpe": float(np.sqrt(252) * ex[c].mean() / ex[c].std())})
    by_year = pd.DataFrame(out)
    by_year.to_csv(RES / "test_by_year.csv", index=False)
    print(by_year.pivot(index="year", columns="strategy", values="return").round(3))


if __name__ == "__main__":
    main()
