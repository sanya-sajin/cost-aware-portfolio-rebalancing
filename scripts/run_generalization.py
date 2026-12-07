"""Does what we learned on 10 industries hold elsewhere?

Runs ``rebalance evaluate`` (src/rebalance/evaluate.py) with the same test
start as the paper (2020-01-01) and 10 bps costs on four universes:

  ind10_daily     the paper's universe through the generic tool (consistency check)
  ind49_daily     49 industries: five times as many assets
  ind10_weekly    the paper's universe at weekly frequency
  stocks_tbills   US stocks vs T-bills held at 60/40: the classic fixed-mix question

Each run writes a full report to results/generalization/<name>/ and one row
per strategy to results/generalization/summary.csv.

Usage: python scripts/run_generalization.py [--only NAME ...] [--no-learn]
Written with AI assistance (Claude).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from rebalance.data import load_csv, load_factors, load_industries
from rebalance.evaluate import EvalConfig, evaluate_universe, write_report

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "generalization"


def universes():
    f = load_factors()

    def french(n):
        r = load_industries(n)
        r = r.loc[r.index.intersection(f.index)].loc["1989-01-01":]
        r.attrs["dropped_rows"] = 0
        return r, f["RF"].reindex(r.index), "daily"

    return {
        "ind10_daily": (lambda: french(10), {}),
        "ind49_daily": (lambda: french(49), {}),
        "ind10_weekly": (lambda: load_csv(ROOT / "examples" / "industries_weekly.csv"), {}),
        "stocks_tbills": (lambda: load_csv(ROOT / "examples" / "stocks_tbills_daily.csv",
                                           rf_column="TBills", rf_is_asset=True),
                          {"weights": {"US_Stocks": 0.6, "TBills": 0.4}}),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-learn", action="store_true")
    a = ap.parse_args()
    rows = []
    for name, (load, kw) in universes().items():
        if a.only and name not in a.only:
            continue
        r, rf, freq = load()
        learn = not a.no_learn and "weights" not in kw
        print(f"\n=== {name}: {r.shape[1]} assets, {len(r)} {freq} rows, learn={learn}", flush=True)
        cfg = EvalConfig(cost_bps=10, test_start="2020-01-01", learn=learn, **kw)
        res = evaluate_universe(r, rf, freq, cfg)
        write_report(res, OUT / name, title=f"Generalisation: {name}")
        t = res.table.assign(universe=name, chosen=lambda d: d.index == res.recommended,
                             reference=lambda d: d.index == res.reference)
        t.to_csv(OUT / name / "summary_rows.csv")
        rows.append(t)
    if not a.only:
        pd.concat(rows).to_csv(OUT / "summary.csv")


if __name__ == "__main__":
    sys.exit(main())
