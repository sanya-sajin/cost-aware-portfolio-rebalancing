"""Command-line interface.

    rebalance recommend [--holdings my.csv] [--cost-bps 10]
        Today's target weights, the learned trade fraction, the trades to make
        and their estimated cost, from the trained MLP ensemble and gate.

    rebalance replay --target mlp --rule gate --start 2020-01-01 [--gif out.gif]
        Replays a strategy day by day, prints its statistics next to the 1/N
        monthly benchmark, and optionally saves an animated GIF.

Written with AI assistance (Claude).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import backtest as bt
from .features import FeatureConfig, Standardizer, average_correlation, build_features
from .metrics import summarize
from .models import RebalanceGate
from .train import PolicyConfig, build_policy
from .pipeline import load_data, state_frame
from .targets import equal_weight, min_variance

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"


# ------------------------------------------------------------------ model loading
MODEL_FILES = {"free": ("mlpfree_seed*.pt", "gate_MLP-free_10bps.pt"),
               "tilt": ("mlp_seed*.pt", "gate_MLP-tilt_10bps.pt")}


def load_ensemble(n_assets: int, model: str = "free"):
    paths = sorted(MODELS.glob(MODEL_FILES[model][0]))
    if not paths:
        sys.exit("No trained models in models/. Run `make reproduce` (or "
                 "`python scripts/run_experiments.py --stage final`) first.")
    models, ck = [], None
    for p in paths:
        ck = torch.load(p, weights_only=False)
        pol = ck["spec"]["policy"]
        m = build_policy(PolicyConfig(**{**pol, "hidden": tuple(pol["hidden"])}),
                         len(ck["feature_names"]), n_assets)
        m.load_state_dict(ck["state_dict"]); m.eval(); models.append(m)
    scaler = Standardizer()
    scaler.mean_ = pd.Series(ck["scaler_mean"]); scaler.std_ = pd.Series(ck["scaler_std"])
    fcfg = FeatureConfig(**ck["spec"]["features"])
    return models, scaler, fcfg, ck["feature_names"], ck["spec"]["policy"].get("prior", "none")


def load_gate(n_assets: int, data, model: str = "free") -> tuple[RebalanceGate | None, Standardizer]:
    st = state_frame(data)
    sc = Standardizer().fit(st.loc[data.splits["train"]])
    path = MODELS / MODEL_FILES[model][1]
    if not path.exists():
        return None, sc
    g = RebalanceGate(n_assets, st.shape[1])
    g.load_state_dict(torch.load(path, weights_only=True)); g.eval()
    return g, sc


def mlp_targets(data, index, extend_one_day=False, model: str = "free") -> pd.DataFrame:
    """Ensemble MLP targets on ``index`` (optionally for the next trading day)."""
    models, scaler, fcfg, names, prior = load_ensemble(data.returns.shape[1], model)
    r, f = data.returns, data.factors
    if extend_one_day:
        nxt = r.index[-1] + pd.offsets.BDay(1)
        r = pd.concat([r, pd.DataFrame(0.0, index=[nxt], columns=r.columns)])
        f = pd.concat([f, pd.DataFrame(0.0, index=[nxt], columns=f.columns)])
        index = pd.Index([nxt])
    X = scaler.transform(build_features(r, f, fcfg)[names].loc[index])
    x = torch.tensor(X.to_numpy(), dtype=torch.float32)
    lp = None
    if prior == "minvar":   # the policy tilts around minimum variance
        pw = min_variance(r, index)
        lp = torch.log(torch.tensor(pw.to_numpy(), dtype=torch.float32).clamp_min(1e-4))
    elif prior == "ew":
        lp = torch.full((len(index), r.shape[1]), float(np.log(1 / r.shape[1])))
    with torch.no_grad():
        w = sum(m(x, None, lp) for m in models).numpy() / len(models)
    return pd.DataFrame(w, index=index, columns=data.returns.columns)


# ------------------------------------------------------------------ recommend
def cmd_recommend(a) -> None:
    data = load_data("french", 10)
    cols = data.returns.columns
    if a.holdings:
        h = pd.read_csv(a.holdings, index_col=0).iloc[:, 0].reindex(cols).fillna(0.0)
        if h.sum() <= 0:
            sys.exit("Holdings file has no positive weights for the 10 industries.")
        h = h / h.sum()
    else:
        h = pd.Series(1 / len(cols), index=cols)
    target = mlp_targets(data, None, extend_one_day=True, model=a.model).iloc[0]
    gate, sc = load_gate(len(cols), data, a.model)
    nxt = target.name
    # gate state for the next day uses data through the last available day
    past = data.returns
    mkt = past.mean(axis=1)
    s_now = pd.DataFrame({"mktvol20": [mkt.tail(20).std()], "mktvol60": [mkt.tail(60).std()],
                          "avgcorr60": [average_correlation(past.tail(60), 60).iloc[-1]]})
    s_now = sc.transform(s_now)
    if gate is not None:
        with torch.no_grad():
            frac = float(gate(torch.tensor(h.to_numpy(), dtype=torch.float32)[None],
                              torch.tensor(target.to_numpy(), dtype=torch.float32)[None],
                              torch.tensor(s_now.to_numpy(), dtype=torch.float32))[0])
    else:
        frac = 1.0
    new = h + frac * (target - h)
    trades = new - h
    value = a.portfolio_value
    table = pd.DataFrame({"current": h, "model_target": target, "after_trade": new,
                          "trade": trades, "trade_$": trades * value})
    print(f"\nRecommendation for {nxt.date()} (data through {data.returns.index[-1].date()})")
    print(f"Learned gate: trade {frac:.1%} of the way to the model's target\n")
    fmt = {c: "{:.2%}".format for c in ["current", "model_target", "after_trade", "trade"]}
    fmt["trade_$"] = "{:,.0f}".format
    print(table.to_string(formatters=fmt))
    turnover = trades.abs().sum()
    print(f"\nTurnover {turnover:.2%} of portfolio; estimated cost at {a.cost_bps:g} bps: "
          f"${turnover * value * a.cost_bps / 1e4:,.2f} on ${value:,.0f}")
    print("\nResearch prototype for a class project. Not investment advice.")


# ------------------------------------------------------------------ replay
def make_rule(spec: str):
    if spec == "monthly":
        return bt.calendar("M")
    if spec == "daily":
        return bt.full_daily()
    if spec == "hold":
        return bt.buy_and_hold()
    kind, _, val = spec.partition(":")
    if kind == "band":
        return bt.band(float(val or 0.1))
    if kind == "fraction":
        return bt.constant_fraction(float(val or 0.3))
    raise SystemExit(f"Unknown rule {spec!r}")


def cmd_replay(a) -> None:
    data = load_data("french", 10)
    r = data.returns.loc[a.start:a.end]
    idx = r.index
    if a.target == "ew":
        tg = equal_weight(idx, r.columns)
    elif a.target == "minvar":
        tg = min_variance(data.returns, idx)
    else:
        tg = mlp_targets(data, idx, model=a.model)
    gate = None
    if a.rule == "gate":
        g, sc = load_gate(r.shape[1], data, a.model if a.target == "mlp" else "free")
        if g is None:
            sys.exit("No trained gate in models/.")
        S = torch.tensor(sc.transform(state_frame(data).loc[idx]).to_numpy(), dtype=torch.float32)

        def gate(i, h, w):
            with torch.no_grad():
                return float(g(torch.tensor(h, dtype=torch.float32)[None],
                               torch.tensor(w, dtype=torch.float32)[None], S[i][None])[0])
        rule = None
    else:
        rule = make_rule(a.rule)
    res = bt.run_backtest(tg, r, rule, a.cost_bps, gate=gate)
    ref = bt.run_backtest(equal_weight(idx, r.columns), r, bt.calendar("M"), a.cost_bps)
    stats = pd.DataFrame({
        f"{a.target}+{a.rule}": summarize(res.net, data.rf, res.turnover, res.weights),
        "1/N monthly": summarize(ref.net, data.rf, ref.turnover, ref.weights)})
    print(f"\nReplay {idx[0].date()} to {idx[-1].date()} at {a.cost_bps:g} bps per dollar traded\n")
    print(stats.round(4).to_string())
    if a.gif:
        from .viz import replay_gif
        replay_gif(res, ref, Path(a.gif), title=f"{a.target} + {a.rule} vs 1/N monthly",
                   step=a.step)
        print(f"\nSaved animation to {a.gif}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="rebalance", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("recommend", help="today's target weights and trades")
    p.add_argument("--holdings", help="CSV with columns industry,weight (default: equal weight)")
    p.add_argument("--cost-bps", type=float, default=10.0)
    p.add_argument("--portfolio-value", type=float, default=100_000)
    p.add_argument("--model", choices=["free", "tilt"], default="free",
                   help="free: cost-regularised MLP (best learned model on test); "
                        "tilt: MLP tilting around minimum variance")
    p.set_defaults(func=cmd_recommend)
    p = sub.add_parser("replay", help="replay a strategy over history")
    p.add_argument("--target", choices=["ew", "minvar", "mlp"], default="mlp")
    p.add_argument("--rule", default="gate",
                   help="monthly | daily | hold | band:<threshold> | fraction:<f> | gate")
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--cost-bps", type=float, default=10.0)
    p.add_argument("--gif", help="save an animated replay to this path")
    p.add_argument("--step", type=int, default=5, help="days per animation frame")
    p.add_argument("--model", choices=["free", "tilt"], default="free")
    p.set_defaults(func=cmd_replay)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
