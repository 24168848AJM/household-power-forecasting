"""
Data download, cleaning and hourly resampling (Part 1 of the assignment).

The raw file has one row per minute (2,075,259 rows, Dec 2006 – Nov 2010) and uses "?" for missing values.
We parse the timestamp, convert everything to numbers, resample to hourly means and fill the gaps.
"""
import urllib.request
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import config as cfg


def download_data(url: str = cfg.DATA_URL, force: bool = False) -> None:
    """Download and unzip the UCI dataset into data/raw/ unless it is already there."""
    if cfg.TXT_PATH.exists() and not force:
        return
    if not cfg.ZIP_PATH.exists() or force:
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, cfg.ZIP_PATH)
    with ZipFile(cfg.ZIP_PATH) as zf:
        zf.extractall(cfg.RAW_DIR)
    if not cfg.TXT_PATH.exists():
        raise FileNotFoundError(f"Expected {cfg.TXT_PATH.name} inside the zip file.")


def load_raw_minute_data() -> pd.DataFrame:
    """Read the one-minute data with a proper DatetimeIndex and numeric columns."""
    download_data()
    df = pd.read_csv(cfg.TXT_PATH, sep=";", na_values="?", low_memory=False)
    df.index = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df.index.name = "datetime"
    df = df.drop(columns=["Date", "Time"]).apply(pd.to_numeric, errors="coerce").sort_index()
    return df


def missing_value_report(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Missing values per column in the raw minute data (count and percentage)."""
    n = minute_df.isna().sum()
    return pd.DataFrame({"missing_minutes": n, "missing_pct": (100 * n / len(minute_df)).round(3)})


def gap_lengths(series: pd.Series) -> pd.Series:
    """Lengths (in steps) of each run of consecutive missing values, longest first."""
    miss = series.isna()
    run_id = (miss != miss.shift()).cumsum()
    return run_id[miss].value_counts().sort_values(ascending=False).reset_index(drop=True)


def fill_gaps(hourly: pd.DataFrame, max_interp: int = cfg.MAX_INTERPOLATE_HOURS) -> pd.DataFrame:
    """
    Fill missing hourly values in two steps:

    1. Short gaps (≤ max_interp hours): linear interpolation in time.
    2. Long gaps (outages of up to 5 days): the same hour one week earlier (weekly seasonal fill),
       repeated until no gap is left. A straight line across several days would erase the daily
       pattern and bias the seasonal models.
    """
    out = hourly.copy()
    # interpolate only gaps whose TOTAL length is ≤ max_interp (pandas' `limit` would also fill the first
    # hours of long gaps, which is not what we want)
    interpolated = out.interpolate(method="time", limit_area="inside")
    for col in out.columns:
        miss = out[col].isna()
        run = (miss != miss.shift()).cumsum()
        run_len = miss.groupby(run).transform("sum")
        short = miss & (run_len <= max_interp)
        out.loc[short, col] = interpolated.loc[short, col]
    for _ in range(10):                                   # a 5-day gap needs at most one weekly pass
        if not out.isna().any().any():
            break
        out = out.fillna(out.shift(cfg.WEEKLY_PERIOD))
    return out.bfill().ffill()                            # only reached at the very start, if at all


def make_hourly_dataset(save: bool = True) -> pd.DataFrame:
    """Full Part 1 preparation: raw minutes → hourly means → gap filling → trim to complete days."""
    minute = load_raw_minute_data()
    hourly = minute.resample("h").mean()
    counts = minute[cfg.TARGET].resample("h").count()

    # Keep only complete days: the series starts at 17:24 on 16/12/2006 and ends at 21:02 on 26/11/2010.
    first_full_day = hourly.index[0].normalize() + pd.Timedelta(days=1)
    last_full_day_end = hourly.index[-1].normalize() - pd.Timedelta(hours=1)
    hourly = hourly.loc[first_full_day:last_full_day_end]
    counts = counts.loc[first_full_day:last_full_day_end]

    hourly["was_missing"] = hourly[cfg.TARGET].isna().astype(int)   # flag kept for transparency
    hourly = fill_gaps(hourly)
    hourly["minutes_observed"] = counts
    hourly = hourly.asfreq("h")

    if save:
        hourly.to_csv(cfg.PROCESSED_PATH)
    return hourly


def load_hourly_dataset(rebuild: bool = False) -> pd.DataFrame:
    """Load the processed hourly dataset, building it from the raw data the first time."""
    if rebuild or not cfg.PROCESSED_PATH.exists():
        return make_hourly_dataset(save=True)
    df = pd.read_csv(cfg.PROCESSED_PATH, index_col=0, parse_dates=True)
    return df.asfreq("h")


def train_test_split_by_days(df, test_days: int = cfg.TEST_DAYS):
    """Split at midnight: the last `test_days` complete days form the test period."""
    test_start = df.index[-1].normalize() - pd.Timedelta(days=test_days - 1)
    return df.loc[: test_start - pd.Timedelta(hours=1)], df.loc[test_start:]


def forecast_origins(test_index: pd.DatetimeIndex, horizon: int = cfg.HORIZON) -> list:
    """Forecast origins: midnight of every test day. Each origin forecasts the following `horizon` hours."""
    return list(test_index[::horizon])
