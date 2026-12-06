"""Run every experiment in the paper.

    python scripts/run_experiments.py --stage all          # everything (about 1-2 h on 4 cores)
    python scripts/run_experiments.py --stage search       # one stage
    python scripts/run_experiments.py --source synthetic   # quick offline smoke run

Stages (in order): search -> variations -> final. Results are written to
results/*.csv and results/*.json; trained runs are cached in results/runs/.
Only validation data (2015-2019) is used to choose anything; the test period
(2020-2025) is only evaluated, never used for selection.
Written with AI assistance (Claude).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rebalance import backtest as bt  # noqa: E402
from rebalance.experiments import flatten, get_data, make_spec, run_many, run_spec  # noqa: E402
from rebalance.features import FeatureConfig  # noqa: E402
from rebalance.metrics import sharpe_diff_ci  # noqa: E402
from rebalance.pipeline import (baseline_targets, evaluate, fit_gate, policy_targets,  # noqa: E402
                                prepare, run_rules, fit_policy)
from rebalance.train import GateConfig, PolicyConfig  # noqa: E402

RES = ROOT / "results"
MODELS = ROOT / "models"
COSTS = [0, 5, 10, 25, 50]
FEATURE_SETS = {
    # Soumya's original notebook features: 20-day mean/vol + 45 pairwise correlations
    "notebook": {"lookbacks": [20], "corr_mode": "pairs", "market": False},
    # multi-horizon features with a single average correlation and market state
    "multi": {"lookbacks": [5, 20, 60, 126, 252], "corr_mode": "avg", "corr_window": 60,
              "market": True},
}


def write(df: pd.DataFrame, name: str) -> None:
    RES.mkdir(exist_ok=True)
    df.to_csv(RES / name, index=False)
    print(f"wrote {RES.name}/{name} ({len(df)} rows)")


# ------------------------------------------------------------------ search
def stage_search(args) -> dict:
    """Random search over architecture/optimisation settings, scored on validation."""
    rng = random.Random(340)
    space = {
        "hidden": [[32], [64, 32], [128, 64], [64, 64, 32]],
        "lr": [1e-4, 3e-4, 1e-3, 3e-3],
        "weight_decay": [0.0, 1e-4, 1e-3, 1e-2, 1e-1],
        "dropout": [0.0, 0.1, 0.3],
        "chunk_len": [126, 252],
        "features": list(FEATURE_SETS),
        "prior": ["none", "ew", "minvar"],
    }
    # config 0 replicates the notebook as closely as the new trainer allows
    configs = [{"hidden": [32], "lr": 1e-3, "weight_decay": 0.0, "dropout": 0.0,
                "chunk_len": 252, "features": "notebook", "prior": "none"}]
    while len(configs) < args.n_search:
        c = {k: rng.choice(v) for k, v in space.items()}
        if c not in configs:
            configs.append(c)
    specs = []
    for c in configs:
        pol = {k: c[k] for k in ("hidden", "lr", "weight_decay", "dropout", "chunk_len", "prior")}
        pol.update(arch="mlp", epochs=args.epochs, seed=0)
        specs.append(make_spec(FEATURE_SETS[c["features"]], pol, eval_costs=[10],
                               source=args.source))
    runs = run_many(specs, args.workers)
    rows = []
    for i, (c, r) in enumerate(zip(configs, runs)):
        row = flatten(r, 10, "val")
        row.update(config_id=i, feature_set=c["features"], chunk_len=c["chunk_len"])
        row.update({f"monthly_{k}": v for k, v in flatten(r, 10, "val", "monthly").items()
                    if k in ("score", "sharpe", "ann_turnover")})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    write(df, "search.csv")
    best = configs[int(df.iloc[0]["config_id"])]
    # best free-form policy (no prior): used to study what the network itself learns
    free = configs[int(df[df.prior == "none"].iloc[0]["config_id"])]
    (RES / "best_config.json").write_text(json.dumps(best, indent=2))
    (RES / "best_free_config.json").write_text(json.dumps(free, indent=2))
    print("best config:", best, "\nbest free-form config:", free)
    return best


def base_from_best(best: dict, args) -> tuple[dict, dict]:
    feats = dict(FEATURE_SETS[best["features"]])
    pol = {k: best[k] for k in ("hidden", "lr", "weight_decay", "dropout", "chunk_len", "prior")}
    pol.update(arch="mlp", epochs=args.epochs)
    return feats, pol


# ------------------------------------------------------------------ variations
def stage_variations(args, best: dict) -> None:
    """The proposal's Variations: cost, lookback, risk penalty, architecture,
    plus a cost x risk-penalty grid. Each setting is run with several seeds,
    around two base models: the best free-form policy ("free") and the best
    overall policy, which tilts around a prior ("tilt")."""
    free = json.loads((RES / "best_free_config.json").read_text())
    rows = []
    for base_name, cfg in (("free", free), ("tilt", best)):
        rows += _variations_for(args, cfg, base_name)
    write(pd.DataFrame(rows), "variations.csv")


def _variations_for(args, best: dict, base_name: str) -> list:
    feats, pol = base_from_best(best, args)
    seeds = list(range(args.seeds))
    groups: dict[str, list] = {"cost": [], "lookback": [], "risk": [], "arch": [], "grid": []}
    for c in COSTS:
        groups["cost"] += [make_spec(feats, {**pol, "train_cost_bps": c, "seed": s},
                                     source=args.source) for s in seeds]
    for L in [5, 20, 60, 126, 252]:
        f = {"lookbacks": [L], "corr_mode": "avg", "corr_window": max(L, 20), "market": False}
        groups["lookback"] += [make_spec(f, {**pol, "seed": s}, source=args.source) for s in seeds]
    for g in [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]:
        groups["risk"] += [make_spec(feats, {**pol, "risk_penalty": g, "seed": s},
                                     source=args.source) for s in seeds]
    for a in ["linear", "mlp", "lstm"]:
        groups["arch"] += [make_spec(feats, {**pol, "arch": a, "seed": s}, source=args.source)
                           for s in seeds]
    for c in COSTS:
        for g in [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]:
            groups["grid"] += [make_spec(feats, {**pol, "train_cost_bps": c, "risk_penalty": g,
                                                 "seed": s}, source=args.source)
                               for s in seeds[: max(1, args.seeds // 2 + 1)]]
    all_specs = [s for v in groups.values() for s in v]
    run_many(all_specs, args.workers)
    rows = []
    for name, specs in groups.items():
        for r in run_many(specs, 1):
            for c in r["spec"]["eval_costs"]:
                for split in ("val", "test"):
                    for rule in ("daily", "monthly"):
                        row = flatten(r, c, split, rule)
                        row["group"] = name
                        row["base"] = base_name
                        rows.append(row)
    return rows


# ------------------------------------------------------------------ final grid
def stage_final(args, best: dict) -> None:
    """4 targets x trading rules on the test set, at several cost levels,
    with bootstrap CIs against the 1/N monthly benchmark."""
    data = get_data(args.source)
    feats, pol = base_from_best(best, args)
    fcfg = FeatureConfig(**{**FeatureConfig().__dict__, **feats})
    prep = prepare(data, fcfg)
    torch.set_num_threads(4)

    from rebalance.train import build_policy

    def ensemble(tag, feats_, pol_):
        """Train (deterministically) and save a seed ensemble; return the models."""
        fc = FeatureConfig(**{**FeatureConfig().__dict__, **feats_})
        pr = prepare(data, fc)
        models = []
        for s in range(args.final_seeds):
            spec = make_spec(feats_, {**pol_, "seed": s}, eval_costs=[10], source=args.source)
            path = MODELS / f"{tag}_seed{s}.pt"
            run_spec(spec, save_model=path)
            ck = torch.load(path, weights_only=False)
            m = build_policy(PolicyConfig(**{**spec["policy"], "hidden": tuple(spec["policy"]["hidden"])}),
                             len(ck["feature_names"]), data.returns.shape[1])
            m.load_state_dict(ck["state_dict"]); m.eval(); models.append(m)
        return models, pr

    # 1. Learned targets. MLP-tilt: best search config (tilts around a prior).
    #    MLP-free: best free-form config, training cost chosen on validation.
    tilt_models, tilt_prep = ensemble("mlp", feats, pol)
    free_cfg = json.loads((RES / "best_free_config.json").read_text())
    ffeats, fpol = base_from_best(free_cfg, args)
    var = pd.read_csv(RES / "variations.csv")
    v = var[(var.base == "free") & (var.group == "cost") & (var.split == "val")
            & (var.rule == "daily") & (var.eval_cost == 10)]
    fpol["train_cost_bps"] = float(v.groupby("train_cost").score.mean().idxmax())
    (RES / "free_train_cost.json").write_text(json.dumps({"train_cost_bps": fpol["train_cost_bps"]}))
    print("MLP-free training cost chosen on validation:", fpol["train_cost_bps"])
    free_models, free_prep = ensemble("mlpfree", ffeats, fpol)

    def ens(models, pr, split, prior):
        return sum(policy_targets(m, data, pr, split, prior) for m in models) / len(models)

    splits = ("train", "val", "test")
    targets = {
        "1/N": {s: baseline_targets("ew", data, s) for s in splits},
        "MinVar": {s: baseline_targets("minvar", data, s) for s in splits},
        "TwoStage": {s: baseline_targets("twostage", data, s, prep) for s in splits},
        "MLP-free": {s: ens(free_models, free_prep, s, "none") for s in splits},
        "MLP-tilt": {s: ens(tilt_models, tilt_prep, s, pol["prior"]) for s in splits},
    }
    rows, curves, gates = [], {}, {}
    rf = data.rf
    for cost in COSTS:
        bench = None
        for tname, tg in targets.items():
            gate = None
            if cost in args.gate_costs:
                gres = fit_gate(data, prep, tg["train"], tg["val"],
                                GateConfig(cost_bps=cost, epochs=args.gate_epochs))
                gate = gres.model
                if cost == 10:
                    torch.save(gate.state_dict(), MODELS / f"gate_{tname.replace('/', '')}_10bps.pt")
                    gates[tname] = gres.history
            for split in ("val", "test"):
                out = run_rules(tg, data, prep, cost, 5.0, split=split, gate=gate)
                if split == "test" and tname == "1/N":
                    bench = out["monthly"][1].net
                for rule, (m, res) in out.items():
                    row = {"target": tname, "rule": rule, "cost": cost, "split": split, **m}
                    if split == "test" and bench is not None:
                        ci = sharpe_diff_ci(res.net, bench, rf, n_boot=args.n_boot)
                        row.update({f"dsharpe_{k}": v for k, v in ci.items()})
                    rows.append(row)
                    if split == "test" and cost == 10:
                        curves[f"{tname}|{rule}"] = res.net
                        if rule == "gate":
                            res.fractions.to_csv(RES / f"gate_fractions_{tname.replace('/', '')}.csv")
                        if rule in ("monthly", "gate", "fraction"):
                            res.weights.to_csv(RES / f"weights_{tname.replace('/', '')}_{rule}.csv")
        print(f"cost {cost} bps done", flush=True)
    write(pd.DataFrame(rows), "final_grid.csv")
    pd.DataFrame(curves).to_csv(RES / "test_daily_net_10bps.csv")
    (RES / "gate_histories.json").write_text(json.dumps(gates))
    for tname, tg in targets.items():
        tg["test"].to_csv(RES / f"targets_test_{tname.replace('/', '')}.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["all", "search", "variations", "final"])
    ap.add_argument("--source", default="french", choices=["french", "synthetic"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n-search", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--final-seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--gate-epochs", type=int, default=15)
    ap.add_argument("--gate-costs", type=int, nargs="*", default=[5, 10, 25, 50])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--quick", action="store_true", help="tiny settings for a smoke test")
    args = ap.parse_args()
    global RES, MODELS
    if args.source == "synthetic":   # keep smoke-test output away from real results
        RES, MODELS = ROOT / "results_synthetic", ROOT / "results_synthetic" / "models"
    import rebalance.experiments as ex
    ex.RUNS = RES / "runs"
    RES.mkdir(exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True)
    if args.quick:
        args.n_search, args.seeds, args.final_seeds, args.epochs = 3, 1, 2, 5
        args.gate_epochs, args.gate_costs, args.n_boot = 1, [10], 50
    if args.stage in ("all", "search"):
        best = stage_search(args)
    else:
        best = json.loads((RES / "best_config.json").read_text())
    if args.stage in ("all", "variations"):
        stage_variations(args, best)
    if args.stage in ("all", "final"):
        stage_final(args, best)


if __name__ == "__main__":
    main()
