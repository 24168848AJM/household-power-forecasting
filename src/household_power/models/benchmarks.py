"""
Benchmark forecasts (Part 3), as in Time Series Lecture/Tutorial 1.

Every function takes the history available at the forecast origin and returns `horizon` values.
`rolling_benchmark_forecasts` applies each benchmark at every daily origin of the test period.
"""
import numpy as np
import pandas as pd

from .. import config as cfg


def mean_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Average of all past observations."""
    return np.repeat(history.mean(), horizon)


def naive_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Last observed value, repeated."""
    return np.repeat(history.iloc[-1], horizon)


def seasonal_naive_forecast(history: pd.Series, horizon: int, season: int) -> np.ndarray:
    """Value from the same position in the last season (24 = same hour yesterday, 168 = same hour last week)."""
    last = history.iloc[-season:].to_numpy()
    return np.tile(last, int(np.ceil(horizon / season)))[:horizon]


def drift_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Straight line through the first and last observations, extended forward."""
    slope = (history.iloc[-1] - history.iloc[0]) / (len(history) - 1)
    return history.iloc[-1] + slope * np.arange(1, horizon + 1)


BENCHMARKS = {
    "mean": mean_forecast,
    "naive": naive_forecast,
    "seasonal_naive_daily": lambda h, H: seasonal_naive_forecast(h, H, cfg.DAILY_PERIOD),
    "seasonal_naive_weekly": lambda h, H: seasonal_naive_forecast(h, H, cfg.WEEKLY_PERIOD),
    "drift": drift_forecast,
}


def rolling_benchmark_forecasts(y: pd.Series, origins, horizon: int = cfg.HORIZON) -> pd.DataFrame:
    """
    For each origin (midnight), use all data before it and forecast the next `horizon` hours.
    Returns one column per benchmark, indexed by the forecast hours.
    """
    parts = []
    for origin in origins:
        history = y.loc[: origin - pd.Timedelta(hours=1)]
        idx = pd.date_range(origin, periods=horizon, freq="h")
        parts.append(pd.DataFrame({name: f(history, horizon) for name, f in BENCHMARKS.items()}, index=idx))
    return pd.concat(parts)
