"""LaTeX tables of the main results, generated from results/ so no number is retyped.
Written with AI assistance (Claude)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
TARGETS = ["1/N", "MinVar", "TwoStage", "MLP-free", "MLP-tilt"]
RULES = ["daily", "monthly", "band", "fraction", "gate", "hold"]
RULE_HDR = ["Daily", "Monthly", "Band", "Fraction", "Gate", "Hold"]

g = pd.read_csv(RES / "final_grid.csv")

# Table: test Sharpe with CI at 10 bps
t = g[(g.split == "test") & (g.cost == 10)].set_index(["target", "rule"])
v = g[(g.split == "val") & (g.cost == 10)]
vbest = v.loc[v.groupby("target").score.idxmax()].set_index("target").rule
lines = [r"\begin{tabular}{l" + "c" * len(RULES) + "}", r"\toprule",
         "Target & " + " & ".join(RULE_HDR) + r" \\", r"\midrule"]
for tg in TARGETS:
    cells = []
    for r in RULES:
        row = t.loc[(tg, r)]
        s = f"{row.sharpe:.2f}"
        if r == vbest[tg]:
            s = r"\underline{" + s + "}"
        if row.dsharpe_lo > 0:
            s = r"\textbf{" + s + "}"
        ci = f"\\scriptsize[{row.dsharpe_lo:+.2f}, {row.dsharpe_hi:+.2f}]" if not (tg == "1/N" and r == "monthly") else r"\scriptsize benchmark"
        cells.append(r"\begin{tabular}[c]{@{}c@{}}" + s + r"\\" + ci + r"\end{tabular}")
    lines.append(tg + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "test_sharpe.tex").write_text("\n".join(lines))

# Table: detailed metrics for monthly + val-chosen rule
rows = []
for tg in TARGETS:
    for r in sorted({"monthly", vbest[tg]}, key=RULES.index):
        a = g[(g.split == "val") & (g.cost == 10) & (g.target == tg) & (g.rule == r)].iloc[0]
        b = t.loc[(tg, r)]
        rows.append(f"{tg} & {RULE_HDR[RULES.index(r)]} & {a.sharpe:.2f} & {b.sharpe:.2f} & "
                    f"{100*b.ann_return:.1f}\\% & {100*b.ann_vol:.1f}\\% & {100*b.max_drawdown:.1f}\\% & {b.ann_turnover:.2f} \\\\")
lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r"Target & Rule & Val.\ Sharpe & Test Sharpe & Test return & Test vol. & Max DD & Turnover/yr \\",
         r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
(OUT / "test_detail.tex").write_text("\n".join(lines))

# Table: search summary by prior
s = pd.read_csv(RES / "search.csv")
agg = s.groupby("prior").agg(n=("score", "size"), mean=("score", "mean"), best=("score", "max"),
                             mbest=("monthly_score", "max"), turn=("ann_turnover", "median"))
names = {"none": "None (free-form)", "ew": "1/N", "minvar": "Minimum variance"}
lines = [r"\begin{tabular}{lccccc}", r"\toprule",
         r"Prior & Configs & Mean score & Best score & Best score (monthly) & Median turnover/yr \\", r"\midrule"]
for p in ["none", "ew", "minvar"]:
    a = agg.loc[p]
    lines.append(f"{names[p]} & {int(a.n)} & {a['mean']:.4f} & {a.best:.4f} & {a.mbest:.4f} & {a.turn:.1f} \\\\")
nb = s[s.config_id == 0].iloc[0]
lines += [r"\midrule", f"Notebook replica (config 0) & 1 & -- & {nb.score:.4f} & {nb.monthly_score:.4f} & {nb.ann_turnover:.1f} \\\\",
          r"\bottomrule", r"\end{tabular}"]
(OUT / "search.tex").write_text("\n".join(lines))

# Table: train cost x eval cost (score), free-form
var = pd.read_csv(RES / "variations.csv")
c = var[(var.base == "free") & (var.group == "cost") & (var.split == "val") & (var.rule == "daily")]
m = c.groupby(["train_cost", "eval_cost"]).score.mean().unstack()
lines = [r"\begin{tabular}{l" + "c" * m.shape[1] + "}", r"\toprule",
         r"Train $\backslash$ eval cost (bps) & " + " & ".join(f"{x:g}" for x in m.columns) + r" \\", r"\midrule"]
for tc, row in m.iterrows():
    best_col = m.idxmax()  # best training cost for each evaluation cost
    cells = [(r"\textbf{%.4f}" % val) if best_col[ec] == tc else "%.4f" % val for ec, val in row.items()]
    lines.append(f"{tc:g} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "train_eval_cost.tex").write_text("\n".join(lines))
print("wrote", sorted(p.name for p in OUT.glob("*.tex")))
