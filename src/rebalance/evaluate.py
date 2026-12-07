"""Evaluate rebalancing strategies on any set of assets ("bring your own data").

The research pipeline in ``pipeline.py`` is tied to the French industry data
and its fixed 1990/2015/2020 splits. This module applies the same protocol to
a user's own return series so the project's question can be asked of any
portfolio:

    Given my assets and my trading cost, what should I hold, how often
    should I trade back to it, and is the best-looking choice really better
    than a simple one?

Protocol (the same discipline as the paper):
  1. Allocation targets use only past data (1/N, your fixed weights,
     Ledoit-Wolf minimum variance, a 50/50 blend, and optionally the
     cost-regularised MLP from the paper retrained on your data).
  2. Every target is traded with every rule (never, every period, monthly,
     quarterly, annual, a drift band, a constant partial fraction).
  3. Band thresholds and fractions are tuned, and the recommended strategy is
     chosen, on the *selection* period only (the data before the test start).
  4. The test period is scored once. Each strategy's Sharpe ratio is compared
     with a reference strategy using a stationary block bootstrap, so the
     report says whether a difference is distinguishable from luck.
  5. Every strategy is re-scored on the test period at a grid of costs to
     show where its advantage disappears (break-even cost).

Written with AI assistance (Claude).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import backtest as bt
from .data import PERIODS
from .metrics import sharpe_diff_ci, summarize
from .targets import equal_weight, min_variance

BAND_GRID = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
FRACTION_GRID = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75]
COST_GRID = [0, 5, 10, 25, 50, 100, 200]
PER_PERIOD = {"daily": "daily", "weekly": "weekly", "monthly": "monthly"}


@dataclass
class EvalConfig:
    cost_bps: float = 10.0
    weights: dict | None = None        # fixed target weights, e.g. {"SPY": .6, "AGG": .4}
    test_start: str | None = None      # default: the last ``test_frac`` of the data
    test_frac: float = 0.3
    learn: bool = False                # also train the paper's MLP on this data
    seeds: int = 3
    reference: str | None = None       # "target:rule"; default yours/1/N monthly
    n_boot: int = 2000
    cost_grid: list = field(default_factory=lambda: list(COST_GRID))
    risk_penalty: float = 5.0
    max_drift: float = 0.10            # tolerated sum |held - target| for a fixed mix


@dataclass
class EvalResult:
    returns: pd.DataFrame
    rf: pd.Series | None
    freq: str
    cfg: EvalConfig
    periods: dict                     # name -> (first, last) date
    table: pd.DataFrame               # one row per strategy, test metrics + CI
    selection: pd.DataFrame           # selection-period metrics
    cost_curve: pd.DataFrame          # strategy x cost -> test Sharpe
    nets: dict                        # strategy -> test net returns
    weights_now: dict                 # target -> latest target weights
    recommended: str
    reference: str
    notes: list = field(default_factory=list)


def parse_weights(text: str, columns) -> dict:
    """'SPY=0.6,AGG=0.4' -> {'SPY': 0.6, 'AGG': 0.4}, normalised to sum to 1.

    Assets left out get weight 0."""
    out = {}
    for part in text.split(","):
        k, _, v = part.partition("=")
        k = k.strip()
        if k not in columns:
            raise ValueError(f"Asset {k!r} in --weights is not a column of the data: {list(columns)}")
        out[k] = float(v)
    if any(v < 0 for v in out.values()) or sum(out.values()) <= 0:
        raise ValueError("Weights must be non-negative and sum to more than 0")
    s = sum(out.values())
    return {c: out.get(c, 0.0) / s for c in columns}


def rule_menu(freq: str) -> dict:
    """Trading rules that make sense at this data frequency."""
    rules = {"never": bt.buy_and_hold(), PER_PERIOD[freq]: bt.full_daily()}
    if freq in ("daily", "weekly"):
        rules["monthly"] = bt.calendar("M")
    rules["quarterly"] = bt.calendar("Q")
    rules["annual"] = bt.calendar("Y")
    return rules


def _targets(returns: pd.DataFrame, idx: pd.Index, cfg: EvalConfig, freq: str) -> dict:
    cols = returns.columns
    window = max(PERIODS[freq], 36) if freq == "monthly" else PERIODS[freq]
    out = {}
    if cfg.weights:
        out["Yours"] = pd.DataFrame([cfg.weights] * len(idx), index=idx)[list(cols)]
    out["1/N"] = equal_weight(idx, cols)
    mv = min_variance(returns, idx, window=window, refit="W")
    out["MinVar"] = mv
    out["Blend"] = 0.5 * mv + 0.5 * out["1/N"]
    return out


def _learned_targets(returns, rf, sel_idx, test_idx, cfg: EvalConfig, freq: str, notes):
    """Retrain the paper's best learned model (MLP-free trained at 50 bps) on
    this data: first 75% of the selection period to fit, last 25% to stop early."""
    from .features import FeatureConfig
    from .pipeline import Data, policy_targets, prepare, fit_policy
    from .train import PolicyConfig

    n = len(sel_idx)
    splits = {"train": sel_idx[: int(.75 * n)], "val": sel_idx[int(.75 * n):], "test": test_idx}
    data = Data(returns, None, splits)
    corr = "pairs" if returns.shape[1] <= 12 else "avg"
    prep = prepare(data, FeatureConfig(lookbacks=[20], corr_mode=corr))
    chunk = {"daily": 252, "weekly": 52, "monthly": 24}[freq]
    ws = {k: [] for k in ("val", "test")}
    for seed in range(cfg.seeds):
        pcfg = PolicyConfig(hidden=(64, 32), lr=3e-3, weight_decay=0.1, dropout=0.3,
                            chunk_len=chunk, train_cost_bps=50.0, eval_cost_bps=cfg.cost_bps,
                            seed=seed)
        model = fit_policy(data, prep, pcfg).model
        for k in ws:
            ws[k].append(policy_targets(model, data, prep, k))
    notes.append(f"MLP: {cfg.seeds}-seed ensemble trained on {splits['train'][0].date()} to "
                 f"{splits['train'][-1].date()}, early-stopped on {splits['val'][0].date()} to "
                 f"{splits['val'][-1].date()}, trained at 50 bps (the paper's cost regulariser).")
    return {k: sum(v) / len(v) for k, v in ws.items()}, splits["val"]


def _run(target: pd.DataFrame, returns: pd.DataFrame, rule, cost: float) -> bt.BacktestResult:
    return bt.run_backtest(target, returns.loc[target.index], rule, cost)


def _mix_stats(res: bt.BacktestResult, target: pd.DataFrame, rf, P: int) -> dict:
    """What a fixed-mix investor cares about besides Sharpe: how far the
    portfolio strays from the chosen mix, and what the trading costs per year."""
    gap = (res.weights - target.loc[res.weights.index]).abs().sum(axis=1)
    gross = summarize(res.gross, rf, periods=P)
    net_ret = float((1 + res.net).prod() ** (P / len(res.net)) - 1)
    return {"avg_drift": float(gap.mean()), "drift95": float(gap.quantile(0.95)),
            "max_drift": float(gap.max()),
            "cost_drag": gross["ann_return"] - net_ret}


def evaluate_universe(returns: pd.DataFrame, rf: pd.Series | None, freq: str,
                      cfg: EvalConfig, verbose: bool = True) -> EvalResult:
    say = print if verbose else (lambda *a, **k: None)
    P = PERIODS[freq]
    notes = []
    warm = max(P, 36) if freq == "monthly" else P   # history MinVar needs before its first use
    usable = returns.index[warm:]
    if cfg.test_start:
        ts = pd.Timestamp(cfg.test_start)
    else:
        ts = usable[int((1 - cfg.test_frac) * len(usable))]
    sel_idx, test_idx = usable[usable < ts], usable[usable >= ts]
    if len(sel_idx) < P or len(test_idx) < P // 2:
        raise ValueError(f"Too little data: {len(sel_idx)} selection and {len(test_idx)} test "
                         f"rows ({freq}). Need about a year of each after a one-year warm-up.")
    full_idx = sel_idx.append(test_idx)
    say(f"Computing targets on {len(full_idx)} {freq} rows ...")
    targets = _targets(returns, full_idx, cfg, freq)
    pick_idx = sel_idx
    if cfg.learn:
        say("Training the MLP (this takes a few minutes) ...")
        mlp, pick_idx = _learned_targets(returns, rf, sel_idx, test_idx, cfg, freq, notes)
        targets["MLP"] = pd.concat([mlp["val"], mlp["test"]])
        # Selection must not use data the MLP was fitted on: pick on its
        # early-stopping window, for every strategy, so the comparison is fair.
        notes.append(f"Because a model was trained, every strategy is selected on "
                     f"{pick_idx[0].date()} to {pick_idx[-1].date()} only.")
    rules = rule_menu(freq)
    c = cfg.cost_bps

    def sharpe(res, idx):
        return summarize(res.net.loc[idx], rf, periods=P)["sharpe"]

    sel_rows, strategies = [], {}
    for tname, tg in targets.items():
        tsel = tg.loc[pick_idx]
        for rname, rule in rules.items():
            strategies[f"{tname} | {rname}"] = (tname, rname, rule, None)
        for kind, grid, make in (("band", BAND_GRID, bt.band),
                                 ("fraction", FRACTION_GRID, bt.constant_fraction)):
            scores = {g: sharpe(_run(tsel, returns, make(g), c), pick_idx) for g in grid}
            best = max(scores, key=lambda g: (np.nan_to_num(scores[g], nan=-9), -g))
            strategies[f"{tname} | {kind} {best:g}"] = (tname, kind, make(best), best)
    if cfg.weights and f"Yours | band {cfg.max_drift:g}" not in strategies:
        # the band set at your tolerance: trades only when drift exceeds it
        strategies[f"Yours | band {cfg.max_drift:g}"] = ("Yours", "band", bt.band(cfg.max_drift),
                                                         cfg.max_drift)
    say(f"Scoring {len(strategies)} strategies ...")
    test_rows, nets, curve = [], {}, {}
    for name, (tname, rname, rule, param) in strategies.items():
        tg = targets[tname]
        rs = _run(tg.loc[pick_idx], returns, rule, c)
        m = summarize(rs.net, rf, rs.turnover, rs.weights, cfg.risk_penalty, periods=P)
        sel_rows.append({"strategy": name, **m, **_mix_stats(rs, tg, rf, P)})
        rt = _run(tg.loc[test_idx], returns, rule, c)
        m = summarize(rt.net, rf, rt.turnover, rt.weights, cfg.risk_penalty, periods=P)
        m.update(_mix_stats(rt, tg, rf, P))
        g = summarize(rt.gross, rf, periods=P)["sharpe"]
        test_rows.append({"strategy": name, "target": tname, "rule": rname, "param": param,
                          "gross_sharpe": g, **m})
        nets[name] = rt.net
        curve[name] = {k: summarize(_run(tg.loc[test_idx], returns, rule, k).net, rf,
                                    periods=P)["sharpe"] for k in cfg.cost_grid}
    sel = pd.DataFrame(sel_rows).set_index("strategy")
    table = pd.DataFrame(test_rows).set_index("strategy")
    curve = pd.DataFrame(curve).T
    curve.columns.name = "cost_bps"

    base = "Yours" if cfg.weights else "1/N"
    ref = f"{base} | monthly"   # every frequency has a monthly rule
    if cfg.reference:
        t_, _, r_ = cfg.reference.partition(":")
        ref = next((s for s in strategies if s.startswith(f"{t_.strip()} | {r_.strip()}")), None)
        if ref is None:
            raise ValueError(f"Reference {cfg.reference!r} is not one of {list(strategies)}")
    say(f"Bootstrapping Sharpe differences against {ref} ...")
    cis = {s: sharpe_diff_ci(nets[s], nets[ref], rf, n_boot=cfg.n_boot,
                             mean_block=max(2.0, P / 12), periods=P) for s in nets}
    table["diff_vs_ref"] = [cis[s]["diff"] for s in table.index]
    table["ci_lo"] = [cis[s]["lo"] for s in table.index]
    table["ci_hi"] = [cis[s]["hi"] for s in table.index]
    table["selection_sharpe"] = sel["sharpe"]
    table["breakeven_vs_never_bps"] = [
        _breakeven(curve.loc[s], curve.loc[f"{table.loc[s, 'target']} | never"])
        for s in table.index]
    recommended = sel["sharpe"].idxmax()
    w_now = {k: v.iloc[-1] for k, v in targets.items()}
    periods = {"selection": (pick_idx[0], pick_idx[-1]), "test": (test_idx[0], test_idx[-1])}
    return EvalResult(returns, rf, freq, cfg, periods, table.sort_values("sharpe", ascending=False),
                      sel, curve, nets, w_now, recommended, ref, notes)


def _breakeven(a: pd.Series, b: pd.Series) -> float:
    """Smallest cost (bps, linear interpolation on the grid) at which strategy
    ``a`` stops beating ``b`` on Sharpe. inf if it never does on the grid,
    0 if it is not better even at zero cost."""
    d = (a - b).to_numpy(dtype=float)
    k = np.asarray(a.index, dtype=float)
    if not d[0] > 0:
        return 0.0
    for i in range(1, len(d)):
        if d[i] <= 0:
            return float(k[i - 1] + (k[i] - k[i - 1]) * d[i - 1] / (d[i - 1] - d[i]))
    return float("inf")


# ------------------------------------------------------------------ report
def verdict(res: EvalResult) -> list[str]:
    """Plain-language answer, in the order a reader needs it."""
    t, rec, ref = res.table, res.recommended, res.reference
    r, f = t.loc[rec], t.loc[ref]
    out = [f"**Chosen on the selection period:** `{rec}` (selection Sharpe "
           f"{r.selection_sharpe:.2f}).",
           f"**On the untouched test period:** Sharpe {r.sharpe:.2f} versus {f.sharpe:.2f} for the "
           f"reference `{ref}`; difference {r.diff_vs_ref:+.2f}, 95% CI "
           f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]."]
    if rec == ref:
        out.append("The reference itself was chosen, so there is nothing to switch to.")
    elif r.ci_lo > 0:
        out.append("The chosen strategy beat the reference by more than chance would explain.")
    elif r.ci_hi < 0:
        out.append("The chosen strategy did *worse* than the reference on new data: what looked "
                   "best in the past did not carry over. Prefer the reference.")
    else:
        out.append("The difference is within what luck alone produces, so the data do not "
                   "justify switching away from the simpler reference.")
    best_test = t.index[0]
    out.append(f"With hindsight the best test strategy was `{best_test}` (Sharpe "
               f"{t.loc[best_test, 'sharpe']:.2f}); it was not knowable in advance unless it "
               f"is also the chosen one.")
    if res.cfg.weights:
        return out   # the mix section answers "how often" for your weights
    base = "1/N"
    own = t[t.target == base]
    good = own[own.ci_hi >= 0]  # not distinguishably worse than the reference
    if len(good):
        lazy = min(good.index, key=lambda s: own.loc[s, "trades_per_year"])
        out.append(f"**Least effort for {base}:** `{lazy}` trades {own.loc[lazy, 'trades_per_year']:.0f} "
                   f"times a year (turnover {own.loc[lazy, 'ann_turnover']:.2f}/yr) and is not "
                   f"distinguishably worse than the reference.")
    return out


def mix_verdict(res: EvalResult) -> tuple[list[str], pd.DataFrame] | None:
    """For a fixed mix, Sharpe is the wrong yardstick: every rule holds roughly
    the same assets, and with a risk-free asset every static mix has the same
    Sharpe. What rebalancing buys is *staying at the risk you chose*. So: the
    rule with the fewest trades whose drift stayed within tolerance on 95% of
    selection-period days, checked again on the test period."""
    if not res.cfg.weights:
        return None
    tol = res.cfg.max_drift
    own = res.table[res.table.target == "Yours"].copy()
    sel = res.selection.loc[own.index]
    ok = sel[sel.drift95 <= tol]
    order = ["trades_per_year", "ann_turnover"]
    lines = []
    if len(ok):
        pick = ok.sort_values(order).index[0]
        t = own.loc[pick]
        lines.append(f"**How often to rebalance your mix:** `{pick}`. It was the rule "
                     f"with the fewest trades that kept total drift (sum of |held − target|) under "
                     f"{tol:.0%} on 95% of selection-period days "
                     f"({sel.loc[pick, 'trades_per_year']:.1f} trades a year).")
        lines.append(f"On the test period it traded {t.trades_per_year:.1f} times a year, cost "
                     f"{t.cost_drag:.2%} a year in trading, and drifted {t.avg_drift:.1%} on "
                     f"average, {t.drift95:.1%} on 95% of days and {t.max_drift:.1%} at worst"
                     + (" (within tolerance)." if t.drift95 <= tol else
                        " (*over* tolerance: markets moved more than in the selection period)."))
    else:
        lines.append(f"No rule kept drift under {tol:.0%} on the selection period; "
                     f"raise --max-drift or trade more often.")
    nv = own.loc["Yours | never"]
    lines.append(f"Never rebalancing would have drifted up to {nv.max_drift:.0%} away on the test "
                 f"period (volatility {nv.ann_vol:.1%} instead of "
                 f"{own.loc['Yours | monthly', 'ann_vol']:.1%} with monthly rebalancing).")
    cols = ["trades_per_year", "ann_turnover", "cost_drag", "avg_drift", "drift95", "max_drift",
            "ann_return", "ann_vol", "sharpe"]
    return lines, own.sort_values(order)[cols]


def _fmt_table(df: pd.DataFrame, cols: dict) -> str:
    d = df[list(cols)].copy()
    for c, f in cols.items():
        d[c] = d[c].map(f)
    return d.rename(columns={c: c.replace("_", " ") for c in cols}).to_markdown()


def write_report(res: EvalResult, out_dir, title: str = "Rebalancing report") -> None:
    from pathlib import Path

    from .viz import plot_report

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.table.to_csv(out / "strategies_test.csv")
    res.selection.to_csv(out / "strategies_selection.csv")
    res.cost_curve.to_csv(out / "cost_curve_test_sharpe.csv")
    pd.DataFrame(res.nets).to_csv(out / "test_net_returns.csv")
    pd.DataFrame(res.weights_now).to_csv(out / "latest_target_weights.csv")
    figs = plot_report(res, out)
    r = res.returns
    (a, b), (c, d) = res.periods["selection"], res.periods["test"]
    pct = lambda x: f"{x:.1%}"
    num = lambda x: f"{x:.2f}"
    lines = [f"# {title}", "",
             f"Assets ({r.shape[1]}): {', '.join(r.columns[:12])}{' ...' if r.shape[1] > 12 else ''}  ",
             f"Data: {len(r)} {res.freq} returns, {r.index[0].date()} to {r.index[-1].date()}"
             + (f" ({r.attrs['dropped_rows']} rows with a missing asset dropped)" if r.attrs.get("dropped_rows") else "") + "  ",
             f"Selection period: {a.date()} to {b.date()} · Test period: {c.date()} to {d.date()}  ",
             f"Trading cost: {res.cfg.cost_bps:g} bps per dollar traded · Sharpe "
             + ("in excess of the risk-free column" if res.rf is not None else "of raw returns (no risk-free column given)"),
             ""]
    mv = mix_verdict(res)
    if mv is not None:
        mlines, mtab = mv
        pct2 = lambda x: f"{x:.2%}"
        lines += ["## Your mix: how often to rebalance", ""] + [f"- {s}" for s in mlines]
        lines += ["", "Test period, your weights under each rule (cheapest first):", "",
                  _fmt_table(mtab, {"trades_per_year": "{:.1f}".format, "ann_turnover": num,
                                    "cost_drag": pct2, "avg_drift": pct, "drift95": pct,
                                    "max_drift": pct,
                                    "ann_return": pct, "ann_vol": pct, "sharpe": num}), ""]
    lines += ["## Which target to hold", ""]
    if mv is not None:
        lines += ["Sharpe ranks strategies by return per unit of risk, not by how much risk you "
                  "take. Compare targets here; choose how often to trade above.", ""]
    lines += [f"- {s}" for s in verdict(res)]
    lines += ["", "## All strategies on the test period", "",
              "Sorted by test Sharpe. *CI* is the 95% stationary-bootstrap interval for the Sharpe "
              f"difference against `{res.reference}`; an interval containing 0 means the two are "
              "not distinguishable. *Break-even* is the cost above which the strategy stops beating "
              "never trading the same target (0 = never better, inf = better at every cost tried).", "",
              _fmt_table(res.table.assign(ci=[f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in
                                              zip(res.table.ci_lo, res.table.ci_hi)]),
                         {"selection_sharpe": num, "sharpe": num, "ci": str, "gross_sharpe": num,
                          "ann_return": pct, "ann_vol": pct, "max_drawdown": pct,
                          "ann_turnover": num, "trades_per_year": "{:.0f}".format,
                          "breakeven_vs_never_bps": "{:.0f}".format}),
              "", "## Figures", ""]
    lines += [f"![{k}]({v})" for k, v in figs.items()]
    lines += ["", "## Latest target weights (for the next trade)", "",
              pd.DataFrame(res.weights_now).map(pct).to_markdown(), "",
              "## How to read this", "",
              "- The selection period is used to tune band thresholds and partial fractions and to "
              "pick the recommended strategy. The test period is scored once, afterwards.",
              "- *Gross Sharpe* ignores costs; the gap to *Sharpe* is what trading cost you.",
              "- Past performance is a weak guide: the confidence intervals are usually wide. "
              "A strategy that is not distinguishable from the reference is not evidence of skill.",
              "- Research tool, not investment advice. Taxes, bid-ask spreads that vary with size, "
              "and minimum trade sizes are not modelled.", ""]
    if res.notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in res.notes] + [""]
    (out / "report.md").write_text("\n".join(lines))
