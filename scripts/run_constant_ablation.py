"""Do the networks use their inputs? A learned-constant ablation.

The free-form network trained at 50 bps ended up holding the same weights
every day. If that is all it learned, a "network" with no inputs at all,
just ten learned logits (ConstantPolicy, which starts at 1/N), trained the
same way should do as well. We train it with the free-form network's exact
settings (results/best_free_config.json: notebook features, risk penalty 5,
252-day chunks, AdamW lr 0.003, weight decay 0.1, up to 150 epochs, patience
25), at 10 and 50 bps, 10 seeds each, and average the seeds like MLP-free.

Each target is traded monthly at 10 bps (as in Table 4) on validation and
test. We report Sharpe, return, volatility, max drawdown, turnover,
effective holdings, bootstrap 95% intervals for the Sharpe difference vs
(a) 1/N monthly and (b) the matching MLP-free network, and the average
total weight difference sum|w_const - w_mlp| from that network.

The script also saves per-epoch training and validation scores for the
notebook replica, the free-form network (50 bps) and the tilt network
(results/training_histories.json, used for Figure 3).

We added this after seeing the test results; it checks them, it does not
replace them.

    python scripts/run_constant_ablation.py          # about 10 min on 4 cores

Writes results/constant_ablation.csv and results/training_histories.json.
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
from rebalance.pipeline import (baseline_targets, evaluate, fit_policy, load_data,  # noqa: E402
                                policy_targets, prepare)
from rebalance.train import PolicyConfig  # noqa: E402

RES = ROOT / "results"
COST = 10.0
FEATS = {
    "notebook": {"lookbacks": [20], "corr_mode": "pairs", "market": False},
    "multi": {"lookbacks": [5, 20, 60, 126, 252], "corr_mode": "avg", "corr_window": 60, "market": True},
}
_DATA = None
_SOURCE = "french"


def _policy(cfg_file: str, **over) -> tuple[dict, dict]:
    c = json.loads((RES / cfg_file).read_text())
    pol = {k: c[k] for k in ("hidden", "lr", "weight_decay", "dropout", "chunk_len", "prior")}
    pol.update(arch="mlp", epochs=150, patience=25)
    pol.update(over)
    pol["hidden"] = tuple(pol["hidden"])
    return FEATS[c["features"]], pol


def job(spec):
    """Train one model; return its val/test targets and training history."""
    name, feats, pol, seed = spec
    torch.set_num_threads(1)
    d = _DATA
    prep = prepare(d, FeatureConfig(**{**FeatureConfig().__dict__, **feats}))
    cfg = PolicyConfig(**{**pol, "seed": seed})
    res = fit_policy(d, prep, cfg)
    tg = {s: policy_targets(res.model, d, prep, s, cfg.prior) for s in ("val", "test")}
    return {"name": name, "seed": seed, "targets": tg, "history": res.history,
            "best_epoch": res.best_epoch}


def main():
    global _DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    _DATA = load_data(_SOURCE)
    d, rf = _DATA, _DATA.rf

    feats, free = _policy("best_free_config.json")
    specs = []
    for c in (10.0, 50.0):
        for s in range(a.seeds):
            specs.append((f"Learned constant @{c:g}", feats, {**free, "arch": "constant", "train_cost_bps": c}, s))
            specs.append((f"MLP-free @{c:g}", feats, {**free, "train_cost_bps": c}, s))
    # training curves for Figure 3 (seed 0)
    nb = {"hidden": (32,), "lr": 1e-3, "weight_decay": 0.0, "dropout": 0.0, "chunk_len": 252,
          "prior": "none", "arch": "mlp", "epochs": 150, "patience": 25, "train_cost_bps": 10.0}
    tfeats, tilt = _policy("best_config.json", train_cost_bps=10.0)
    specs.append(("Notebook replica", FEATS["notebook"], nb, 0))
    specs.append(("MLP-tilt", tfeats, tilt, 0))

    with mp.get_context("fork").Pool(a.workers) as pool:
        out = []
        for i, r in enumerate(pool.imap_unordered(job, specs)):
            out.append(r)
            print(f"{i + 1}/{len(specs)} {r['name']} seed {r['seed']} best epoch {r['best_epoch']}", flush=True)

    hist = {r["name"]: r["history"] for r in out
            if r["seed"] == 0 and r["name"] in ("Notebook replica", "MLP-free @50", "MLP-tilt")}
    # reference lines: the portfolio each network starts from, scored on validation
    # with full daily trading at the cost it was trained at
    refs = {}
    for name, prior, c in (("Notebook replica", "ew", 10.0), ("MLP-free @50", "ew", 50.0),
                           ("MLP-tilt", tilt["prior"], 10.0)):
        m, _ = evaluate(baseline_targets(prior, d, "val"), d, "val", bt.full_daily(), c)
        refs[name] = {"prior": prior, "val_score": m["score"], "cost_bps": c}
    (RES / "training_histories.json").write_text(json.dumps({"history": hist, "prior": refs}, indent=1))

    targets = {}
    for name in sorted({r["name"] for r in out}):
        if name in ("Notebook replica", "MLP-tilt"):
            continue
        parts = [r["targets"] for r in out if r["name"] == name]
        targets[name] = {s: sum(p[s] for p in parts) / len(parts) for s in ("val", "test")}
    targets["1/N"] = {s: baseline_targets("ew", d, s) for s in ("val", "test")}

    rows = []
    for split in ("val", "test"):
        res = {k: evaluate(v[split], d, split, bt.calendar("M"), COST)[1] for k, v in targets.items()}
        for name, r in res.items():
            m = summarize(r.net, rf, r.turnover, r.weights)
            row = {"split": split, "target": name, **{k: m[k] for k in (
                "sharpe", "ann_return", "ann_vol", "max_drawdown", "ann_turnover", "eff_n")}}
            ci = sharpe_diff_ci(r.net, res["1/N"].net, rf, n_boot=a.n_boot)
            row.update(d_vs_1N=ci["diff"], lo_vs_1N=ci["lo"], hi_vs_1N=ci["hi"])
            if name.startswith("Learned constant"):
                match = name.replace("Learned constant", "MLP-free")
                ci = sharpe_diff_ci(r.net, res[match].net, rf, n_boot=a.n_boot)
                row.update(d_vs_mlp=ci["diff"], lo_vs_mlp=ci["lo"], hi_vs_mlp=ci["hi"],
                           weight_diff_vs_mlp=float((targets[name][split] - targets[match][split])
                                                    .abs().sum(axis=1).mean()))
            row["target_change"] = float(targets[name][split].diff().abs().sum(axis=1).mean())
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "constant_ablation.csv", index=False)
    w = pd.DataFrame({k: v["test"].mean() for k, v in targets.items()}).T
    w.to_csv(RES / "constant_ablation_weights.csv")
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print(w.round(3).to_string())


if __name__ == "__main__":
    main()
