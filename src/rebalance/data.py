"""Loading the Kenneth French Data Library files used in this project.

The parsing logic started from Soumya Mehta's original notebook (which was
written with ChatGPT assistance) and was generalised with AI assistance
(Claude) to handle any French "Daily" CSV, local zips, and caching.

Data source: Kenneth R. French Data Library,
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ind10": "10_Industry_Portfolios_Daily_CSV.zip",
    "ind49": "49_Industry_Portfolios_Daily_CSV.zip",
    "ff3": "F-F_Research_Data_Factors_daily_CSV.zip",
}
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def _fetch_zip(name: str, raw_dir: Path = RAW_DIR) -> bytes:
    """Return the bytes of a French zip, from data/raw if present, else download."""
    fname = FILES[name]
    local = raw_dir / fname
    if local.exists():
        return local.read_bytes()
    import requests  # imported lazily so offline use never needs it

    resp = requests.get(FRENCH_BASE + fname, timeout=60)
    resp.raise_for_status()
    raw_dir.mkdir(parents=True, exist_ok=True)
    local.write_bytes(resp.content)
    return resp.content


def _csv_text(zip_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        return archive.read(name).decode("utf-8-sig", errors="replace").replace("\r\n", "\n")


def parse_french_table(text: str, header: str | None) -> pd.DataFrame:
    """Parse one table of a French CSV.

    French files contain several tables separated by blank lines, each preceded
    by a title line such as "Average Value Weighted Returns -- Daily". If
    ``header`` is None, the first table with a date index is used (the
    factor files have a single table). Returns decimal returns (not percent).
    """
    if header is not None:
        if header not in text:
            raise ValueError(f"Table '{header}' not found in file")
        text = text.split(header, 1)[1]
    lines = text.split("\n")
    # Find the column-header line: the first line that starts with a comma.
    start = next(i for i, ln in enumerate(lines) if ln.startswith(","))
    body = [lines[start]]
    for ln in lines[start + 1:]:
        if not ln.strip() or not ln.strip()[0].isdigit():
            break
        body.append(ln)
    df = pd.read_csv(io.StringIO("\n".join(body)), index_col=0)
    df.columns = [c.strip() for c in df.columns]
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m%d")
    df.index.name = "Date"
    df = df.apply(pd.to_numeric, errors="coerce").replace([-99.99, -999], np.nan)
    return df / 100.0


def load_industries(n: int = 10, start: str = "1988-01-01", end: str = "2025-12-31",
                    raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Daily value-weighted industry returns (decimal)."""
    text = _csv_text(_fetch_zip(f"ind{n}", raw_dir))
    df = parse_french_table(text, "Average Value Weighted Returns -- Daily")
    df = df.loc[start:end]
    # A few of the 49 industries have early gaps; drop any column with missing data.
    return df.dropna(axis=1)


def load_factors(start: str = "1988-01-01", end: str = "2025-12-31",
                 raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Daily Fama-French 3 factors plus the risk-free rate (decimal)."""
    text = _csv_text(_fetch_zip("ff3", raw_dir))
    df = parse_french_table(text, None)
    df = df.rename(columns={"Mkt-RF": "MKT"})
    return df.loc[start:end]


def synthetic_returns(n_assets: int = 10, n_days: int = 3000, seed: int = 0,
                      start: str = "2000-01-03") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Industry-like synthetic data for tests and offline development.

    One market factor with two volatility regimes, asset betas around 1, and
    idiosyncratic noise. Returns (industry returns, factor frame).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    regime = (np.sin(np.arange(n_days) / 250.0) > 0.6).astype(float)
    mkt_vol = 0.008 + 0.012 * regime
    mkt = 0.0003 + mkt_vol * rng.standard_normal(n_days)
    betas = rng.uniform(0.7, 1.3, n_assets)
    idio = 0.006 * rng.standard_normal((n_days, n_assets))
    alpha = rng.normal(0, 0.0001, n_assets)
    rets = alpha + np.outer(mkt, betas) + idio
    cols = [f"I{i:02d}" for i in range(n_assets)]
    r = pd.DataFrame(rets, index=dates, columns=cols)
    r.index.name = "Date"
    f = pd.DataFrame({"MKT": mkt - 0.0001, "SMB": 0.003 * rng.standard_normal(n_days),
                      "HML": 0.003 * rng.standard_normal(n_days), "RF": 0.0001},
                     index=dates)
    return r, f


# ------------------------------------------------------------------ your own data
PERIODS = {"daily": 252, "weekly": 52, "monthly": 12}


def infer_frequency(index: pd.DatetimeIndex) -> str:
    """'daily', 'weekly' or 'monthly' from the median gap between dates."""
    gap = pd.Series(index).diff().dt.days.median()
    if gap <= 4:
        return "daily"
    if gap <= 10:
        return "weekly"
    if gap <= 40:
        return "monthly"
    raise ValueError(f"Median gap between rows is {gap:.0f} days; use daily, weekly or monthly data")


def load_csv(path, kind: str = "auto", rf_column: str | None = None,
             rf_is_asset: bool = False, min_rows: int = 120) -> tuple[pd.DataFrame, pd.Series | None, str]:
    """Load a user-supplied file of asset prices or returns.

    Format: the first column holds dates, every other column is one asset
    (ticker as the header). This is what Yahoo Finance, most brokers and
    ``DataFrame.to_csv`` export after putting one adjusted-close series per
    column.

    kind: "prices" (levels such as adjusted close), "returns" (decimal, 0.01 =
        1%), "percent" (1.0 = 1%), or "auto" (prices if every value is
        positive and the median absolute value is above 2, else returns).
    rf_column: optional column holding the per-period risk-free return (same
        units as the asset returns); it is removed from the asset list and
        used for Sharpe ratios. With ``rf_is_asset`` it also stays an asset
        (e.g. T-bills you can actually hold).

    Rows before every asset has data are dropped, so the universe is the same
    on every date. Returns (decimal returns, risk-free series or None, frequency).
    """
    df = pd.read_csv(path, index_col=0)
    try:
        df.index = pd.to_datetime(df.index, format="mixed")
    except (ValueError, TypeError) as e:
        raise ValueError(f"First column of {path} must hold dates: {e}") from None
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.apply(pd.to_numeric, errors="coerce")
    df.columns = [str(c).strip() for c in df.columns]
    if rf_column is not None and rf_column not in df.columns:
        raise ValueError(f"Risk-free column {rf_column!r} not found in {list(df.columns)}")
    n_assets = df.shape[1] - (rf_column is not None and not rf_is_asset)
    if n_assets < 2:
        raise ValueError("Need at least two asset columns to rebalance between")
    vals = pd.Series(df.to_numpy().ravel()).dropna()
    if kind == "auto":
        kind = "prices" if (vals > 0).all() and vals.abs().median() > 2 else "returns"
    if kind == "prices":
        r = df.pct_change(fill_method=None).iloc[1:]
    elif kind == "percent":
        r = df / 100.0
    elif kind == "returns":
        r = df
    else:
        raise ValueError(f"kind must be auto, prices, returns or percent, not {kind!r}")
    rf = None
    if rf_column is not None:   # converted with the same units as the assets
        rf = r[rf_column] if rf_is_asset else r.pop(rf_column)
    first = r.apply(lambda c: c.first_valid_index()).max()
    r = r.loc[first:]
    dropped_late = r.isna().any(axis=1).sum()
    r = r.dropna()   # isolated holes (holidays in one market, missing prints)
    if (r <= -1).any().any():
        raise ValueError("Found returns of -100% or less; check the units (use --kind percent?)")
    if r.abs().max().max() > 1.0:
        import warnings
        warnings.warn("Some single-period returns exceed 100%; check the units or the data")
    if len(r) < min_rows:
        raise ValueError(f"Only {len(r)} usable rows after aligning assets; need {min_rows}")
    freq = infer_frequency(r.index)
    r.index.name = "Date"
    if rf is not None:
        rf = rf.reindex(r.index).fillna(0.0)
    r.attrs["dropped_rows"] = int(dropped_late)
    return r, rf, freq
