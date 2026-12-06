"""Experiment runner: one function per experiment family, cached and parallel.

Every training run is described by a plain dict ("spec"). Its result is
cached as JSON under results/runs/<hash>.json, so re-running a script skips
finished work, and the same spec always gives the same numbers (fixed seeds).
Written with AI assistance (Claude).
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import backtest as bt
from .features import FeatureConfig
from .pipeline import (Data, evaluate, fit_policy, load_data, policy_targets, prepare,
                       prior_weights, tune_on_val)
from .train import PolicyConfig

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"

_DATA: Data | None = None  # shared with forked workers


def get_data(source: str = "french", n: int = 10) -> Data:
    global _DATA
    if _DATA is None:
        _DATA = load_data(source, n)
    return _DATA


def spec_hash(spec: dict) -> str:
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def make_spec(features: dict | None = None, policy: dict | None = None,
              eval_costs=(0, 5, 10, 25, 50), source: str = "french", n_assets: int = 10) -> dict:
    f = asdict(FeatureConfig()); f.update(features or {})
    p = asdict(PolicyConfig()); p.update(policy or {})
    p["hidden"] = list(p["hidden"])
    return {"features": f, "policy": p, "eval_costs": list(eval_costs),
            "source": source, "n_assets": n_assets}


def _mechanics(tg: pd.DataFrame) -> dict:
    n = tg.shape[1]
    return {"eff_n_target": float((1 / (tg ** 2).sum(1)).mean()),
            "dist_from_ew": float((tg - 1 / n).abs().sum(1).mean()),
            "target_change": float(tg.diff().abs().sum(1).mean())}


def run_spec(spec: dict, save_model: Path | None = None) -> dict:
    """Train one policy and evaluate it on validation and test."""
    torch.set_num_threads(1)
    data = get_data(spec["source"], spec["n_assets"])
    fcfg = FeatureConfig(**spec["features"])
    pcfg = PolicyConfig(**{**spec["policy"], "hidden": tuple(spec["policy"]["hidden"])})
    prep = prepare(data, fcfg, need_seq=(pcfg.arch == "lstm"))
    res = fit_policy(data, prep, pcfg)
    out = {"spec": spec, "best_epoch": res.best_epoch, "best_val_score": res.best_val,
           "history": res.history, "n_features": len(prep.feature_names), "eval": {}}
    tg = {s: policy_targets(res.model, data, prep, s, pcfg.prior) for s in ("val", "test")}
    for s in ("val", "test"):
        out[f"mech_{s}"] = _mechanics(tg[s])
    for c in spec["eval_costs"]:
        row = {}
        for s in ("val", "test"):
            m, _ = evaluate(tg[s], data, s, bt.full_daily(), c, pcfg.risk_penalty)
            row[f"{s}_daily"] = m
            m, _ = evaluate(tg[s], data, s, bt.calendar("M"), c, pcfg.risk_penalty)
            row[f"{s}_monthly"] = m
        out["eval"][str(c)] = row
    if save_model is not None:
        save_model.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": res.model.state_dict(), "spec": spec,
                    "feature_names": prep.feature_names,
                    "scaler_mean": prep.scaler.mean_.to_dict(),
                    "scaler_std": prep.scaler.std_.to_dict()}, save_model)
    return out


def cached_run(spec: dict) -> dict:
    RUNS = globals()["RUNS"]
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{spec_hash(spec)}.json"
    if path.exists():
        return json.loads(path.read_text())
    out = run_spec(spec)
    path.write_text(json.dumps(out))
    return out


def run_many(specs: list[dict], workers: int | None = None) -> list[dict]:
    """Run specs in parallel (fork start method shares the loaded data)."""
    todo = [s for s in specs if not (RUNS / f"{spec_hash(s)}.json").exists()]
    if todo:
        data = get_data(todo[0]["source"], todo[0]["n_assets"])
        for prior in {s["policy"].get("prior", "none") for s in todo}:
            for split in ("train", "val", "test"):   # warm the cache before forking
                prior_weights(data, prior, split)
        workers = workers or max(1, (os.cpu_count() or 2))
        print(f"running {len(todo)} new runs on {workers} workers "
              f"({len(specs) - len(todo)} cached)", flush=True)
        if workers == 1:
            for i, s in enumerate(todo):
                cached_run(s); print(f"  {i + 1}/{len(todo)}", flush=True)
        else:
            with mp.get_context("fork").Pool(workers) as pool:
                for i, _ in enumerate(pool.imap_unordered(cached_run, todo)):
                    print(f"  {i + 1}/{len(todo)}", flush=True)
    return [cached_run(s) for s in specs]


def flatten(run: dict, cost: int | str, split: str = "val", rule: str = "daily") -> dict:
    """One row of a results table for a run at one evaluation cost."""
    sp = run["spec"]
    row = {"arch": sp["policy"]["arch"], "seed": sp["policy"]["seed"],
           "risk_penalty": sp["policy"]["risk_penalty"],
           "train_cost": sp["policy"]["train_cost_bps"], "eval_cost": float(cost),
           "lookbacks": "-".join(map(str, sp["features"]["lookbacks"])),
           "corr_mode": sp["features"]["corr_mode"], "market": sp["features"]["market"],
           "hidden": "-".join(map(str, sp["policy"]["hidden"])), "lr": sp["policy"]["lr"],
           "weight_decay": sp["policy"]["weight_decay"], "dropout": sp["policy"]["dropout"],
           "prior": sp["policy"].get("prior", "none"),
           "best_epoch": run["best_epoch"], "split": split, "rule": rule}
    row.update(run["eval"][str(int(cost))][f"{split}_{rule}"])
    row.update({k: v for k, v in run[f"mech_{split}"].items()})
    return row
