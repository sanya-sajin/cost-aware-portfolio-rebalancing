"""Plot style and the animated replay.

Colours follow a validated colour-blind-safe categorical order (blue, orange,
aqua, yellow, ...), assigned to entities in a fixed order so a strategy keeps
its colour across every figure. Written with AI assistance (Claude).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#efefef"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TARGET_COLORS = {"1/N": SERIES[0], "MinVar": SERIES[1], "TwoStage": SERIES[2],
                 "MLP-free": SERIES[3], "MLP-tilt": SERIES[4]}
RULE_COLORS = {"daily": SERIES[0], "monthly": SERIES[1], "band": SERIES[2],
               "fraction": SERIES[3], "gate": SERIES[4], "hold": SERIES[5]}


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8,
    })


SHADES = ["#efefef", "#dcdcdc"]


def shade_periods(ax, periods: dict, alpha: float = 1.0) -> None:
    """Shade named date ranges (e.g. validation/test, COVID crash) behind data,
    alternating two greys so adjacent periods stay distinguishable."""
    for k, (label, (a, b)) in enumerate(periods.items()):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=SHADES[k % 2], alpha=alpha, zorder=0, lw=0)
        ax.text(pd.Timestamp(a), 1.0, f" {label}", transform=ax.get_xaxis_transform(),
                va="top", ha="left", color=TEXT2, fontsize=7)


def replay_gif(res, ref, path: Path, title: str = "", step: int = 5) -> None:
    """Animated replay: current weights (bars) and wealth vs the 1/N benchmark."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    style()
    W, wealth, bench = res.weights, res.wealth, ref.wealth
    cols = list(W.columns)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    bars = ax1.barh(cols, W.iloc[0], color=SERIES[0], height=0.7)
    ax1.axvline(1 / len(cols), color=TEXT2, lw=0.8, ls="--")
    ax1.set_xlim(0, max(0.35, float(W.max().max()) * 1.1))
    ax1.set_xlabel("Weight held"); ax1.invert_yaxis(); ax1.grid(axis="y", visible=False)
    ax1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax2.set_xlim(wealth.index[0], wealth.index[-1])
    lo, hi = min(wealth.min(), bench.min()), max(wealth.max(), bench.max())
    ax2.set_ylim(lo * 0.95, hi * 1.05)
    (l1,) = ax2.plot([], [], color=SERIES[0], label="Strategy")
    (l2,) = ax2.plot([], [], color=SERIES[1], label="1/N monthly")
    ax2.set_ylabel("Value of $1 (net of costs)"); ax2.legend(loc="upper left")
    date_txt = ax2.text(0.99, 0.04, "", transform=ax2.transAxes, ha="right", color=TEXT2)
    frames = list(range(0, len(W), step)) + [len(W) - 1]

    def update(i):
        for b, v in zip(bars, W.iloc[i]):
            b.set_width(v)
        l1.set_data(wealth.index[: i + 1], wealth.iloc[: i + 1])
        l2.set_data(bench.index[: i + 1], bench.iloc[: i + 1])
        date_txt.set_text(f"{W.index[i].date()}   turnover so far {res.turnover.iloc[:i + 1].sum():.1f}x")
        return [*bars, l1, l2, date_txt]

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=20))
    plt.close(fig)


# ------------------------------------------------------------------ evaluate report
REPORT_TARGETS = ["Yours", "1/N", "MinVar", "Blend", "MLP"]


def plot_report(res, out_dir) -> dict:
    """Three figures for ``rebalance evaluate``: test wealth of the recommended,
    reference and best-in-hindsight strategies; test Sharpe against trading
    cost; and the turnover / Sharpe trade-off of every strategy."""
    style()
    out = Path(out_dir)
    t = res.table
    tcol = {k: SERIES[i] for i, k in enumerate(REPORT_TARGETS)}
    figs = {}

    # 1. wealth
    show = list(dict.fromkeys([res.recommended, res.reference, t.index[0]]))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, s in enumerate(show):
        role = [lab for lab, k in (("chosen", res.recommended), ("reference", res.reference),
                                   ("best in hindsight", t.index[0])) if k == s]
        w = (1 + res.nets[s]).cumprod()
        ax.plot(w.index, w, color=SERIES[i], label=f"{s} ({', '.join(role)})")
    ax.set_ylabel("Growth of $1 (net of costs)")
    ax.set_title("Test period")
    ax.legend(loc="upper left")
    fig.savefig(out / "wealth.png"); plt.close(fig)
    figs["Wealth on the test period"] = "wealth.png"

    # 2. cost curve: the best rule of each target (by selection Sharpe) plus never
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for tname in [k for k in REPORT_TARGETS if (t.target == k).any()]:
        sub = res.selection.loc[t.index[t.target == tname]]
        best = sub["sharpe"].idxmax()
        y = res.cost_curve.loc[best]
        ax.plot(y.index.astype(float), y.values, color=tcol[tname], marker="o", ms=4,
                label=best)
    ax.axvline(res.cfg.cost_bps, color=TEXT2, lw=0.8, ls="--")
    ax.text(res.cfg.cost_bps, ax.get_ylim()[0], " your cost", color=TEXT2, va="bottom", fontsize=8)
    ax.set_xscale("symlog", linthresh=5)
    ax.set_xlim(0, max(res.cost_curve.columns) * 1.1)
    ax.set_xlabel("Cost per dollar traded (bps)")
    ax.set_ylabel("Test Sharpe")
    ax.set_title("How much trading costs matter (best rule per target)")
    ax.legend(loc="lower left")
    fig.savefig(out / "cost_curve.png"); plt.close(fig)
    figs["Sharpe against trading cost"] = "cost_curve.png"

    # 3. turnover vs Sharpe
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for tname in [k for k in REPORT_TARGETS if (t.target == k).any()]:
        sub = t[t.target == tname]
        ax.scatter(sub.ann_turnover.clip(lower=1e-3), sub.sharpe, s=28, color=tcol[tname],
                   edgecolor="white", linewidth=0.8, label=tname, zorder=3)
    for s in show:
        ax.annotate(s, (max(t.loc[s, "ann_turnover"], 1e-3), t.loc[s, "sharpe"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7, color=TEXT2)
    ax.set_xscale("log")
    ax.set_xlabel("Annual turnover (log scale; never-trading strategies at the left edge)")
    ax.set_ylabel("Test Sharpe")
    ax.set_title("Turnover and test Sharpe of every strategy")
    ax.legend(loc="best")
    fig.savefig(out / "turnover_vs_sharpe.png"); plt.close(fig)
    figs["Turnover against Sharpe"] = "turnover_vs_sharpe.png"
    return figs
