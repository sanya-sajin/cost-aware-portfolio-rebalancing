"""Command-line interface.

    rebalance recommend [--holdings my.csv] [--cost-bps 10]
        Today's target weights, the learned trade fraction, the trades to make
        and their estimated cost, from the trained MLP ensemble and gate.

    rebalance replay --target mlp --rule gate --start 2020-01-01 [--gif out.gif]
        Replays a strategy day by day, prints its statistics next to the 1/N
        monthly benchmark, and optionally saves an animated GIF.

    rebalance evaluate --returns prices.csv [--weights SPY=0.6,AGG=0.4] [--cost-bps 10]
        Your own assets: compares allocation targets and trading rules, tunes on
        the earlier years, tests on the later years, and writes a report.

    rebalance recommend --returns prices.csv --holdings mine.csv --target blend
        Your own assets: today's target, the drift from it, and the trades to
        make (or "no trade needed" inside a drift band).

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


# ------------------------------------------------------------------ holdings
def read_holdings(path, cols) -> tuple[pd.Series, float | None]:
    """Holdings CSV with two columns: asset, and either a weight or a dollar
    value. Returns normalised weights and the total dollar value (None if the
    file holds weights, i.e. sums to about 1 or 100)."""
    raw = pd.read_csv(path, index_col=0).iloc[:, 0]
    unknown = [k for k in raw.index if k not in cols]
    if unknown:
        sys.exit(f"Holdings for assets not in the data: {unknown}. Columns are {list(cols)}")
    h = raw.reindex(cols).fillna(0.0)
    if (h < 0).any() or h.sum() <= 0:
        sys.exit("Holdings must be non-negative with a positive total.")
    total = float(h.sum())
    value = None if abs(total - 1) < 0.02 or abs(total - 100) < 2 else total
    return h / total, value


# ------------------------------------------------------------------ recommend
def cmd_recommend(a) -> None:
    if a.returns:
        return recommend_own(a)
    data = load_data("french", 10)
    cols = data.returns.columns
    if a.holdings:
        h, _ = read_holdings(a.holdings, cols)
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


def recommend_own(a) -> None:
    """Recommendation for a user's own assets: no pretrained network applies,
    so the target is fixed weights, 1/N, minimum variance or the blend."""
    from .data import PERIODS, load_csv
    from .evaluate import parse_weights

    r, _, freq = load_csv(a.returns, kind=a.kind, rf_column=a.rf_column,
                           rf_is_asset=a.rf_is_asset)
    cols = r.columns
    nxt = r.index[-1] + {"daily": pd.offsets.BDay(1), "weekly": pd.offsets.Week(1),
                         "monthly": pd.offsets.MonthEnd(1)}[freq]
    window = max(PERIODS[freq], 36) if freq == "monthly" else PERIODS[freq]
    ext = pd.concat([r, pd.DataFrame(0.0, index=[nxt], columns=cols)])
    kind = a.target if a.target != "mlp" else ("weights" if a.weights else "blend")
    if kind == "weights":
        if not a.weights:
            sys.exit("--target weights needs --weights, e.g. --weights SPY=0.6,AGG=0.4")
        target = pd.Series(parse_weights(a.weights, cols))
    elif kind == "ew":
        target = pd.Series(1 / len(cols), index=cols)
    else:
        mv = min_variance(ext, pd.Index([nxt]), window=window).iloc[0]
        target = mv if kind == "minvar" else 0.5 * mv + 0.5 / len(cols)
    if a.holdings:
        h, value = read_holdings(a.holdings, cols)
    else:
        h, value = pd.Series(1 / len(cols), index=cols), None
    value = value or a.portfolio_value
    drift = float((target - h).abs().sum())
    rule = a.rule if a.rule != "gate" else "band:0.10"
    kind_r, _, val = rule.partition(":")
    if kind_r == "band":
        frac = 1.0 if drift > float(val or 0.10) else 0.0
    elif kind_r == "fraction":
        frac = float(val or 0.3)
    else:
        frac = 1.0
    new = h + frac * (target - h)
    trades = new - h
    table = pd.DataFrame({"current": h, "target": target, "after_trade": new,
                          "trade": trades, "trade_$": trades * value})
    fmt = {c: "{:.2%}".format for c in ["current", "target", "after_trade", "trade"]}
    fmt["trade_$"] = "{:,.0f}".format
    print(f"\nRecommendation for {nxt.date()} ({kind} target, {rule} rule; "
          f"{freq} data through {r.index[-1].date()})")
    print(f"Drift from target: {drift:.1%} of the portfolio (sum of absolute gaps)\n")
    print(table.to_string(formatters=fmt))
    if frac == 0:
        print(f"\nNo trade needed: drift {drift:.1%} is inside your {float(val or .1):.0%} band.")
    else:
        turnover = trades.abs().sum()
        print(f"\nTurnover {turnover:.2%}; estimated cost at {a.cost_bps:g} bps: "
              f"${turnover * value * a.cost_bps / 1e4:,.2f} on ${value:,.0f}")
    print("\nResearch tool, not investment advice. Run `rebalance evaluate` on the same file "
          "to see which target and rule held up on past data.")


# ------------------------------------------------------------------ evaluate
def cmd_evaluate(a) -> None:
    from .data import load_csv
    from .evaluate import EvalConfig, evaluate_universe, parse_weights, write_report

    if not a.returns:
        sys.exit("evaluate needs --returns your_file.csv (see examples/README.md)")
    r, rf, freq = load_csv(a.returns, kind=a.kind, rf_column=a.rf_column,
                           rf_is_asset=a.rf_is_asset)
    print(f"Loaded {r.shape[1]} assets, {len(r)} {freq} returns "
          f"({r.index[0].date()} to {r.index[-1].date()})")
    cfg = EvalConfig(cost_bps=a.cost_bps,
                     weights=parse_weights(a.weights, r.columns) if a.weights else None,
                     test_start=a.test_start, learn=a.learn, seeds=a.seeds,
                     reference=a.reference, n_boot=a.n_boot, max_drift=a.max_drift)
    res = evaluate_universe(r, rf, freq, cfg)
    out = Path(a.out)
    write_report(res, out, title=a.title or f"Rebalancing report: {Path(a.returns).name}")
    from .evaluate import mix_verdict, verdict
    lines = (mix_verdict(res) or ([], None))[0] + verdict(res)
    print("\n" + "\n".join("- " + v.replace("**", "").replace("`", "") for v in lines))
    print(f"\nFull report: {out / 'report.md'}")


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
    def own_data(p):
        p.add_argument("--returns", help="your own CSV: a date column, then one column per "
                                         "asset of prices or returns")
        p.add_argument("--kind", default="auto", choices=["auto", "prices", "returns", "percent"],
                       help="what the CSV holds (default: guess)")
        p.add_argument("--rf-column", help="column of the CSV holding the risk-free asset "
                                           "(used for Sharpe ratios)")
        p.add_argument("--rf-is-asset", action="store_true",
                       help="keep the risk-free column as an investable asset too")
        p.add_argument("--weights", help="fixed target weights, e.g. SPY=0.6,AGG=0.4")

    p = sub.add_parser("recommend", help="today's target weights and trades")
    p.add_argument("--holdings", help="CSV with columns asset,weight or asset,dollars "
                                      "(default: equal weight)")
    own_data(p)
    p.add_argument("--target", choices=["mlp", "weights", "ew", "minvar", "blend"], default="mlp",
                   help="with --returns: weights | ew | minvar | blend (default: weights if "
                        "given, else blend)")
    p.add_argument("--rule", default="gate",
                   help="with --returns: band:<drift> (default band:0.10) | fraction:<f> | full")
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
    p = sub.add_parser("evaluate", help="compare targets and trading rules on your own data")
    own_data(p)
    p.add_argument("--cost-bps", type=float, default=10.0, help="cost per dollar traded")
    p.add_argument("--test-start", help="first date of the test period (default: last 30%%)")
    p.add_argument("--reference", help='strategy to compare against, "target:rule" '
                                       '(default: your weights, or 1/N, rebalanced monthly)')
    p.add_argument("--max-drift", type=float, default=0.10,
                   help="with --weights: tolerated sum of |held - target| (0.10 = 65/35 on 60/40)")
    p.add_argument("--learn", action="store_true",
                   help="also retrain the paper's MLP on this data (slower)")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", default="report", help="folder for report.md, CSVs and figures")
    p.add_argument("--title")
    p.set_defaults(func=cmd_evaluate)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
