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
