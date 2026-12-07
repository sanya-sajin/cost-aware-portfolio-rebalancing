"""Build the example input files in examples/ from the Ken French data.

Finance sites that serve ETF prices cannot be redistributed freely, so the
examples are derived from the French Data Library (free for research use):

  stocks_tbills_daily.csv  daily total-return indices for the US stock market
                           (Mkt-RF + RF) and one-month T-bills (RF), 1990-2025.
                           The classic fixed-mix question: 60/40 stocks/cash.
  industries_weekly.csv    weekly (Friday) price indices for the 10 industries,
                           1990-2025: shows the tool on non-daily data.

Usage: python scripts/make_examples.py
Written with AI assistance (Claude).
"""
from pathlib import Path

import pandas as pd

from rebalance.data import load_factors, load_industries

OUT = Path(__file__).resolve().parents[1] / "examples"


def index_from(r: pd.Series | pd.DataFrame, start: float = 100.0):
    return (start * (1 + r).cumprod()).round(4)


def main() -> None:
    f = load_factors(start="1990-01-01")
    stocks = pd.DataFrame({"US_Stocks": index_from(f["MKT"] + f["RF"]),
                           "TBills": index_from(f["RF"])})
    stocks.index.name = "Date"
    stocks.to_csv(OUT / "stocks_tbills_daily.csv")

    ind = load_industries(10, start="1990-01-01")
    weekly = index_from(ind).resample("W-FRI").last().dropna()
    weekly.to_csv(OUT / "industries_weekly.csv")
    print(f"wrote {len(stocks)} daily rows and {len(weekly)} weekly rows to {OUT}")


if __name__ == "__main__":
    main()
