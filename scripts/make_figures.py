"""Build every figure and table in the paper from results/.

    python scripts/make_figures.py                  # real results -> figures/
    python scripts/make_figures.py --source synthetic

Written with AI assistance (Claude).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from rebalance.pipeline import load_data, state_frame  # noqa: E402
from rebalance.viz import (RULE_COLORS, SEQ, SERIES, TARGET_COLORS, TEXT, TEXT2,  # noqa: E402
                           shade_periods, style)

RULE_LABEL = {"daily": "Trade fully daily", "monthly": "Trade fully monthly",
              "band": "No-trade band", "fraction": "Constant partial trade",
              "gate": "Learned gate", "hold": "Buy and hold"}


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png"); fig.savefig(out / f"{name}.pdf"); plt.close(fig)
    print("wrote", out.name + "/" + name)


def fig_data(data, out, periods):
    ew = data.returns.loc["1990":].mean(axis=1)
    st = state_frame(data).loc["1990":]
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True)
    ax = axes[0]
    ax.plot((1 + ew).cumprod(), color=SERIES[0])
    ax.set_yscale("log"); ax.set_ylabel("Value of $1, log scale")
    ax.set_title("Equal-weight portfolio of the 10 industries", loc="left")
    shade_periods(ax, periods)
    ax = axes[1]
    ax.plot(st["mktvol60"] * np.sqrt(252), color=SERIES[0], label="Market volatility (60-day, annualised)")
    ax.plot(st["avgcorr60"], color=SERIES[1], label="Average industry correlation (60-day)")
    ax.set_ylim(0, 1); ax.legend(loc="upper left", ncol=2)
    shade_periods(ax, {k: v for k, v in periods.items()}, alpha=1.0)
    fig.tight_layout(); save(fig, out, "fig1_data")


def fig_training(res, out):
    """Figure 3: training vs validation score per epoch for three networks, with
    the selected epoch and the validation score of the portfolio each starts from
    (results/training_histories.json, from scripts/run_constant_ablation.py)."""
    p = res / "training_histories.json"
    if not p.exists():
        return
    h = json.loads(p.read_text())
    panels = [("Notebook replica", "A. Notebook replica (10 bps)", "1/N"),
              ("MLP-free @50", "B. Free-form MLP (50 bps)", "1/N"),
              ("MLP-tilt", "C. Tilt MLP (10 bps)", "MinVar prior")]
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 4.0), sharex="col")
    for j, (key, title, ref) in enumerate(panels):
        a = np.array(h["history"][key])
        best = int(a[np.argmax(a[:, 2]), 0])
        tr = pd.Series(a[:, 1]).rolling(5, min_periods=1).mean()
        top, bot = axes[0, j], axes[1, j]
        top.plot(a[:, 0], a[:, 1], color=SERIES[0], lw=0.7, alpha=0.35)
        top.plot(a[:, 0], tr, color=SERIES[0], lw=1.5)
        bot.plot(a[:, 0], a[:, 2], color=SERIES[1], lw=1.5)
        bot.axhline(h["prior"][key]["val_score"], color=TEXT2, lw=1, ls=":")
        bot.annotate(ref, (1.0, h["prior"][key]["val_score"]), xycoords=("axes fraction", "data"),
                     xytext=(-2, 2), textcoords="offset points", ha="right", va="bottom",
                     fontsize=7, color=TEXT2)
        for ax in (top, bot):
            ax.axvline(best, color=TEXT2, lw=0.8, ls="--")
        top.text(best, 0.97, f" best epoch {best}", transform=top.get_xaxis_transform(), va="top",
                 ha="right" if best > a[-1, 0] * 0.7 else "left", fontsize=7, color=TEXT2)
        top.set_title(title, loc="left", fontsize=9)
        bot.set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Training score\n(1990-2014)")
    axes[1, 0].set_ylabel("Validation score\n(2015-2019)")
    fig.tight_layout(); save(fig, out, "fig3_training")


def table_final(res, out):
    g = pd.read_csv(res / "final_grid.csv")
    t = g[(g.split == "test") & (g.cost == 10)].copy()
    t["Sharpe (95% CI of diff vs 1/N monthly)"] = t.apply(
        lambda r: f"{r.sharpe:.2f} ({r.dsharpe_lo:+.2f}, {r.dsharpe_hi:+.2f})", axis=1)
    piv = t.pivot(index="target", columns="rule", values="Sharpe (95% CI of diff vs 1/N monthly)")
    piv = piv.reindex(index=list(TARGET_COLORS),
                      columns=[c for c in RULE_LABEL if c in piv.columns])
    piv.columns = [RULE_LABEL[c] for c in piv.columns]
    piv.to_csv(out / "table1_test_sharpe_10bps.csv")
    (out / "table1_test_sharpe_10bps.md").write_text(piv.to_markdown())
    full = t[["target", "rule", "ann_return", "ann_vol", "sharpe", "max_drawdown", "ann_turnover",
              "dsharpe_diff", "dsharpe_lo", "dsharpe_hi", "param"]].round(3)
    full.to_csv(out / "table2_test_full_10bps.csv", index=False)
    (out / "table2_test_full_10bps.md").write_text(full.to_markdown(index=False))
    print("wrote tables 1-2")


def fig_cost(res, out):
    g = pd.read_csv(res / "final_grid.csv")
    t = g[g.split == "test"]
    rules = [r for r in ["monthly", "fraction", "band", "gate"] if r in t.rule.unique()]
    fig, axes = plt.subplots(1, len(rules), figsize=(7.5, 2.6), sharey=True)
    for ax, rule in zip(np.atleast_1d(axes), rules):
        for tname, col in TARGET_COLORS.items():
            d = t[(t.rule == rule) & (t.target == tname)].sort_values("cost")
            if len(d):
                ax.plot(d.cost, d.sharpe, "-o", color=col, ms=4, label=tname)
        ax.set_title(RULE_LABEL[rule], loc="left"); ax.set_xlabel("Cost (bps per $ traded)")
    np.atleast_1d(axes)[0].set_ylabel("Test Sharpe ratio (2020-2025)")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, out, "fig4_cost_sensitivity")


def fig_wealth(res, out, periods_test):
    net = pd.read_csv(res / "test_daily_net_10bps.csv", index_col=0, parse_dates=True)
    g = pd.read_csv(res / "final_grid.csv")
    v = g[(g.split == "val") & (g.cost == 10)]
    fig, ax = plt.subplots(figsize=(8, 3))
    for tname, col in TARGET_COLORS.items():
        # the rule chosen on validation for this target
        best = v[v.target == tname].sort_values("score").iloc[-1].rule
        key = f"{tname}|{best}"
        if key in net:
            ax.plot((1 + net[key]).cumprod(), color=col, label=f"{tname} + {RULE_LABEL[best].lower()}")
    ax.plot((1 + net["1/N|monthly"]).cumprod(), color=TEXT2, lw=1, ls="--", label="1/N monthly (benchmark)")
    shade_periods(ax, periods_test)
    ax.set_ylabel("Value of $1, net of 10 bps costs")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    ax.set_title("Test period: each target with the trading rule picked on validation", loc="left")
    fig.tight_layout(); save(fig, out, "fig5_test_wealth")


def fig_gate(res, data, out):
    p = res / "gate_fractions_MLP-tilt.csv"
    if not p.exists():
        return
    f = pd.read_csv(p, index_col=0, parse_dates=True).iloc[:, 0]
    st = state_frame(data).loc[f.index]
    vol = st["mktvol20"] * np.sqrt(252)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
    axes[0].plot(f.index, f, color=SERIES[0], lw=1)
    axes[0].set_ylabel("Fraction of gap traded"); axes[0].set_title("Learned gate over the test period", loc="left")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[1].scatter(vol, f, s=6, color=SERIES[0], alpha=0.4, lw=0)
    rho = np.corrcoef(vol, f)[0, 1]
    axes[1].set_xlabel("Market volatility (20-day, annualised)")
    axes[1].set_title(f"Gate vs volatility (correlation {rho:+.2f})", loc="left")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.tight_layout(); save(fig, out, "fig6_gate")


def _agg(df, key):
    return df.groupby(key).agg(m=("sharpe", "mean"), s=("sharpe", "std"),
                               turn=("ann_turnover", "mean"), tch=("target_change", "mean"),
                               dist=("dist_from_ew", "mean"), effn=("eff_n_target", "mean"),
                               vol=("ann_vol", "mean"), ret=("ann_excess", "mean")).reset_index()


def fig_variations(res, out, base="free"):
    v = pd.read_csv(res / "variations.csv")
    v = v[(v.split == "val") & (v.rule == "daily") & (v.base == base)]
    fig, axes = plt.subplots(2, 3, figsize=(8, 5))
    # cost: trained and evaluated at the same cost
    c = v[(v.group == "cost") & (v.train_cost == v.eval_cost)]
    a = _agg(c, "train_cost")
    ax = axes[0, 0]
    ax.errorbar(a.train_cost, a.m, yerr=a.s, fmt="-o", color=SERIES[0], ms=4, capsize=2)
    ax.set_xlabel("Trading cost (bps)"); ax.set_ylabel("Validation Sharpe")
    ax.set_title("A. Cost: performance", loc="left")
    ax = axes[1, 0]
    ax.plot(a.train_cost, a.tch, "-o", color=SERIES[1], ms=4, label="Daily target change")
    ax.plot(a.train_cost, a.dist, "-o", color=SERIES[2], ms=4, label="Distance from 1/N")
    ax.set_xlabel("Trading cost (bps)"); ax.set_ylabel("Sum of |weight changes|")
    ax.set_title("B. Cost: behaviour", loc="left"); ax.legend(fontsize=7)
    # lookback
    l = v[(v.group == "lookback") & (v.eval_cost == 10)].copy()
    l["L"] = l.lookbacks.astype(int)
    a = _agg(l, "L")
    ax = axes[0, 1]
    ax.errorbar(a.L, a.m, yerr=a.s, fmt="-o", color=SERIES[0], ms=4, capsize=2)
    ax.set_xscale("log"); ax.set_xticks(a.L); ax.set_xticklabels(a.L)
    ax.set_xlabel("Lookback (days)"); ax.set_ylabel("Validation Sharpe")
    ax.set_title("C. Lookback: performance", loc="left")
    ax = axes[1, 1]
    ax.plot(a.L, a.tch, "-o", color=SERIES[1], ms=4)
    ax.set_xscale("log"); ax.set_xticks(a.L); ax.set_xticklabels(a.L)
    ax.set_xlabel("Lookback (days)"); ax.set_ylabel("Daily target change")
    ax.set_title("D. Lookback: behaviour", loc="left")
    # risk penalty frontier
    r = v[(v.group == "risk") & (v.eval_cost == 10)]
    a = _agg(r, "risk_penalty")
    ax = axes[0, 2]
    ax.plot(a.vol, a.ret, "-o", color=SERIES[0], ms=4)
    for _, row in a.iterrows():
        ax.annotate(f"{row.risk_penalty:g}", (row.vol, row.ret), textcoords="offset points",
                    xytext=(4, 2), fontsize=7, color=TEXT2)
    ax.set_xlabel("Validation volatility"); ax.set_ylabel("Validation excess return")
    ax.set_title("E. Risk penalty: frontier", loc="left")
    # architecture
    ar = v[(v.group == "arch") & (v.eval_cost == 10)]
    a = _agg(ar, "arch").set_index("arch").reindex(["linear", "mlp", "lstm"]).reset_index()
    ax = axes[1, 2]
    ax.bar(a.arch, a.m, yerr=a.s, color=SERIES[0], width=0.6, capsize=3)
    ax.set_ylabel("Validation Sharpe"); ax.set_title("F. Architecture", loc="left")
    fig.suptitle("Variations around the free-form MLP (validation, mean and s.d. over 5 seeds)" if base == "free"
                 else "Variations around the MinVar-tilt MLP", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, out, "fig7_variations" + ("" if base == "free" else "_tilt"))


def fig_heatmaps(res, out):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    v = pd.read_csv(res / "variations.csv")
    v = v[(v.split == "val") & (v.rule == "daily") & (v.base == "free")]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    g = v[(v.group == "grid") & (v.train_cost == v.eval_cost)]
    m = g.groupby(["risk_penalty", "train_cost"]).sharpe.mean().unstack()
    for ax, mat, title, xl, yl in [
        (axes[0], m, "A. Validation Sharpe: cost x risk penalty", "Trading cost (bps)", "Risk penalty"),
        (axes[1], v[v.group == "cost"].groupby(["train_cost", "eval_cost"]).sharpe.mean().unstack(),
         "B. Sharpe: training cost vs evaluation cost", "Evaluation cost (bps)", "Training cost (bps)")]:
        im = ax.imshow(mat.to_numpy(), cmap=cmap, aspect="auto", origin="lower")
        ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels([f"{x:g}" for x in mat.columns])
        ax.set_yticks(range(mat.shape[0])); ax.set_yticklabels([f"{x:g}" for x in mat.index])
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title, loc="left"); ax.grid(False)
        lo, hi = np.nanmin(mat.to_numpy()), np.nanmax(mat.to_numpy())
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat.iloc[i, j]
                pos = (val - lo) / (hi - lo + 1e-12)
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if pos > 0.55 else TEXT)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Sharpe")
    fig.tight_layout(); save(fig, out, "fig8_heatmaps")


def fig_weights(res, out, periods_test):
    p = res / "targets_test_MLP-free.csv"
    if not p.exists():
        return
    w = pd.read_csv(p, index_col=0, parse_dates=True)
    cols = list(w.columns)
    n = len(cols)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(9, 3.4), sharex=True, sharey=True)
    for ax, c in zip(axes.flat, cols):
        ax.plot(w.index, w[c], color=SERIES[0], lw=1)
        ax.axhline(1 / n, color=TEXT2, lw=0.7, ls="--")
        ax.set_title(c, loc="left", fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.tick_params(axis="x", labelrotation=45, labelsize=6)
    fig.suptitle("MLP-free target weight by industry, test period (dashed: 1/N)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); save(fig, out, "fig9_mlp_weights")


def fig_walkforward(res, out):
    p = res / "walkforward_daily.csv"
    if not p.exists():
        return
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    y = pd.read_csv(res / "walkforward_years.csv")
    show = {"1/N": SERIES[0], "MinVar": SERIES[1], "MLP-free @10": SERIES[3],
            "Selected on last 5 years": TEXT2}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for c, col in show.items():
        ax.plot((1 + d[c]).cumprod(), color=col, lw=1.4, ls="--" if c.startswith("Selected") else "-", label=c)
    ax.set_yscale("log"); ax.set_ylabel("Value of $1, net of 10 bps (log)")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([0.75, 1, 1.5, 2, 3, 4, 6, 8]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_title("A. Walk-forward, 2005-2025", loc="left"); ax.legend(loc="upper left", fontsize=7)
    ax = axes[1]
    piv = y.pivot(index="year", columns="candidate", values="test_sharpe")
    diff = piv["MinVar"] - piv["1/N"]
    ax.bar(diff.index, diff.values, color=[SERIES[1] if v > 0 else SERIES[0] for v in diff.values], width=0.7)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_ylabel("Sharpe(MinVar) - Sharpe(1/N)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[1], label="MinVar beat 1/N"),
                       Patch(color=SERIES[0], label="1/N won")], loc="lower left", fontsize=7)
    ax.set_title(f"B. MinVar beats 1/N in {(diff > 0).sum()} of {len(diff)} years", loc="left")
    fig.tight_layout(); save(fig, out, "fig10_walkforward")


def fig_walkforward_rules(res, out, cost=10.0):
    """Figure 11: does the trading rule matter across 21 walk-forward years?

    Buy and hold is left out: in a continuous walk-forward it is just the
    first year's target left to drift for the whole period."""
    p = res / "walkforward_rules" / "summary.csv"
    if not p.exists():
        return
    allc = pd.read_csv(p)
    allc = allc[allc.rule != "monthly"]
    s = allc[allc.cost_bps == cost]
    years = pd.read_csv(res / "walkforward_rules" / "by_year.csv").year
    targets = [t for t in TARGET_COLORS if t in set(s.target)]
    rules = ["fraction", "band", "daily"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax = axes[0]
    off = np.linspace(-0.22, 0.22, len(rules))
    for i, t in enumerate(targets):
        for j, r in enumerate(rules):
            row = s[(s.target == t) & (s.rule == r)].iloc[0]
            yy = i + off[j]
            ax.plot([row.lo_vs_monthly, row.hi_vs_monthly], [yy, yy], color=RULE_COLORS[r], lw=1.4)
            ax.plot(row.dsharpe_vs_monthly, yy, "o", ms=6, color=RULE_COLORS[r], mec="white", mew=1,
                    label=RULE_LABEL[r] if i == 0 else None)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(range(len(targets))); ax.set_yticklabels(targets); ax.invert_yaxis()
    ax.set_xlabel("Sharpe gain over trading fully each month (95% CI)")
    ax.set_title(f"A. Each rule vs monthly, {years.min()}-{years.max()}, {cost:g} bps", loc="left")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower left", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.04, 0))
    ax = axes[1]
    costs = sorted(allc.cost_bps.unique())
    off = np.linspace(-0.12, 0.12, len(targets)) * (costs[-1] - costs[0]) / 4
    for k, t in enumerate(targets):
        g = allc[(allc.target == t) & (allc.rule == "fraction")].sort_values("cost_bps")
        x = g.cost_bps + off[k]
        ax.errorbar(x, g.dsharpe_vs_monthly, yerr=[g.dsharpe_vs_monthly - g.lo_vs_monthly,
                    g.hi_vs_monthly - g.dsharpe_vs_monthly], fmt="o-", ms=5, lw=1.4, capsize=0,
                    color=TARGET_COLORS[t], label=t)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(costs); ax.set_xticklabels([f"{c:g}" for c in costs])
    ax.set_xlabel("Trading cost (bps)")
    ax.set_ylabel("Sharpe gain of partial trading (95% CI)")
    ax.set_title("B. Partial trading pays more as costs rise", loc="left")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, out, "fig11_walkforward_rules")


def fig_method(out):
    fig, ax = plt.subplots(figsize=(7.5, 1.9)); ax.axis("off")
    boxes = [("Past returns\n(through day t-1)", 0.02), ("Features\n(momentum, volatility,\ncorrelation, market)", 0.21),
             ("Allocation target\n1/N, MinVar, TwoStage,\nMLP-free or MLP-tilt", 0.43),
             ("Trading rule\ncalendar, band, constant,\nor learned gate", 0.65),
             ("Backtester\ncosts, drift, turnover\n-> net return day t", 0.85)]
    for text, x in boxes:
        ax.text(x + 0.065, 0.5, text, ha="center", va="center", fontsize=7.5, color=TEXT,
                bbox=dict(boxstyle="round,pad=0.5", fc="#f5f9ff", ec=SERIES[0], lw=1))
    for (_, x1), (_, x2) in zip(boxes[:-1], boxes[1:]):
        ax.annotate("", xy=(x2 - 0.005, 0.5), xytext=(x1 + 0.14, 0.5),
                    arrowprops=dict(arrowstyle="->", color=TEXT2, lw=1))
    ax.text(0.5, 0.02, "End-to-end training: gradients of (mean - risk penalty x variance) of net returns "
            "flow back through the backtester into the MLP and the gate", ha="center", fontsize=7, color=TEXT2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    save(fig, out, "fig2_method")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="french", choices=["french", "synthetic"])
    a = ap.parse_args()
    res = ROOT / ("results" if a.source == "french" else "results_synthetic")
    out = ROOT / ("figures" if a.source == "french" else "results_synthetic/figures")
    out.mkdir(parents=True, exist_ok=True)
    style()
    data = load_data(a.source)
    s = data.splits
    periods = {"validation": (s["val"][0], s["val"][-1]), "test": (s["test"][0], s["test"][-1])}
    covid = {"COVID crash": ("2020-02-19", "2020-04-30"), "2022 bear market": ("2022-01-03", "2022-10-12")} \
        if a.source == "french" else {}
    fig_method(out)
    fig_data(data, out, periods)
    fig_training(res, out)
    table_final(res, out)
    fig_cost(res, out)
    fig_wealth(res, out, covid)
    fig_gate(res, data, out)
    fig_variations(res, out, "free")
    fig_variations(res, out, "tilt")
    fig_heatmaps(res, out)
    fig_weights(res, out, covid)
    if a.source == "french":
        fig_walkforward(res, out)
    fig_walkforward_rules(res, out)


if __name__ == "__main__":
    main()
