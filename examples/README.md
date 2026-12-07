# Example inputs

| File | What it is | Try |
|---|---|---|
| `stocks_tbills_daily.csv` | Daily total-return indices for US stocks and one-month T-bills, 1990–2025 (built from the French data by `scripts/make_examples.py`) | `rebalance evaluate --returns examples/stocks_tbills_daily.csv --rf-column TBills --rf-is-asset --weights US_Stocks=0.6,TBills=0.4` |
| `industries_weekly.csv` | Weekly price indices for the 10 industries, 1990–2025 | `rebalance evaluate --returns examples/industries_weekly.csv --test-start 2020-01-01` |
| `my_holdings_stocks_tbills.csv` | A 60/40 portfolio that has drifted to 72/28, in dollars | `rebalance recommend --returns examples/stocks_tbills_daily.csv --holdings examples/my_holdings_stocks_tbills.csv --target weights --weights US_Stocks=0.6,TBills=0.4 --rule band:0.10` |
| `my_portfolio.csv` | Industry weights for the pretrained model | `rebalance recommend --holdings examples/my_portfolio.csv` |

## Using your own data

`--returns` takes any CSV whose first column is a date and whose other columns
are assets:

```
Date,VTI,VXUS,BND
2015-01-02,101.2,48.3,82.1
2015-01-05,99.4,47.6,82.3
...
```

* **Values** can be prices (adjusted close, so dividends are included),
  decimal returns (`0.01` = 1%) or percent returns (`1.0` = 1%). The tool
  guesses; override with `--kind prices|returns|percent`.
* **Frequency** can be daily, weekly or monthly; it is detected from the dates.
* **Assets that start later** are fine: rows before every asset has data are
  dropped, and the report says how many.
* **Cash or T-bills** can be named with `--rf-column` so Sharpe ratios are in
  excess of it; add `--rf-is-asset` if you also hold it.

Getting a file: download "Historical Data" for each ticker from Yahoo Finance
(or your broker), keep the date and "Adj Close" columns, and put them side by
side; or in Python:

```python
import yfinance as yf            # pip install yfinance
yf.download(["VTI", "VXUS", "BND"], start="2010-01-01")["Close"].to_csv("my_prices.csv")
```

The report (`report/report.md`, with CSVs and figures) answers three questions:
how often to trade back to your mix, which target held up best out of sample,
and whether that difference is larger than luck.
