"""
Feature engineering (Part 5) for a *day-ahead* forecast made at midnight.

The leakage rule: when forecasting hour t of tomorrow from an origin at midnight, the latest value we may use
is the one for the hour just before midnight. For any hour within the next 24 hours, that is guaranteed only
by values at least **24 hours** older than t. So every lag and rolling feature here is shifted by ≥ 24.

Calendar features (hour, weekday, month, ...) are known in advance and always safe.
Contemporaneous electrical variables (e.g. Global_intensity at hour t) are NOT known at the origin.
Using their realised values turns the forecast into a *conditional* forecast (see `conditional=True`).
"""
import numpy as np
import pandas as pd

from . import config as cfg

TARGET_LAGS = [24, 48, 72, 168, 336]                  # yesterday, 2 and 3 days ago, last week, 2 weeks ago
ROLL_WINDOWS = [24, 168]                              # last day, last week
ELECTRICAL_LAGS = [24, 168]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features, including cyclic sin/cos encodings so 23:00 sits next to 00:00."""
    out = df.copy()
    idx = out.index
    out["hour"] = idx.hour
    out["dayofweek"] = idx.dayofweek
    out["month"] = idx.month
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    return out


TIME_FEATURES = ["hour", "dayofweek", "month", "is_weekend", "hour_sin", "hour_cos",
                 "dow_sin", "dow_cos", "month_sin", "month_cos"]


def make_feature_table(df: pd.DataFrame, target: str = cfg.TARGET) -> pd.DataFrame:
    """
    Build every candidate feature. Groups:
      time        : calendar features (known in advance)
      lags        : target lags ≥ 24 h
      rolling     : rolling mean/std of the target, computed on values ≥ 24 h old
      electrical  : lagged (≥ 24 h) reactive power, voltage and intensity (known at the origin)
      conditional : the *same-hour* electrical variables, realised values (NOT known at the origin)
    """
    out = add_time_features(df[[target] + cfg.ELECTRICAL_VARS])
    y = out[target]

    for lag in TARGET_LAGS:
        out[f"lag_{lag}"] = y.shift(lag)

    base = y.shift(cfg.HORIZON)                       # newest value we may use for every hour of the day
    for w in ROLL_WINDOWS:
        out[f"roll_mean_{w}"] = base.rolling(w).mean()
        out[f"roll_std_{w}"] = base.rolling(w).std()
    # same-hour average over the previous 4 weeks: a smoothed "typical value for this hour"
    out["same_hour_mean_4w"] = pd.concat([y.shift(24 * 7 * k) for k in range(1, 5)], axis=1).mean(axis=1)

    for var in cfg.ELECTRICAL_VARS:
        for lag in ELECTRICAL_LAGS:
            out[f"{var}_lag_{lag}"] = out[var].shift(lag)
        out[f"{var}_roll_mean_24"] = out[var].shift(cfg.HORIZON).rolling(24).mean()

    out = out.rename(columns={v: f"{v}_now" for v in cfg.ELECTRICAL_VARS})
    return out


def feature_groups(columns) -> dict:
    """Map each feature group name to its columns."""
    cols = list(columns)
    return {
        "time": [c for c in TIME_FEATURES if c in cols],
        "lags": [c for c in cols if c.startswith("lag_")],
        "rolling": [c for c in cols if c.startswith("roll_") or c == "same_hour_mean_4w"],
        "electrical": [c for c in cols if any(c.startswith(v + "_lag") or c.startswith(v + "_roll")
                                              for v in cfg.ELECTRICAL_VARS)],
        "conditional": [c for c in cols if c.endswith("_now")],
    }


# Feature sets compared in the ablation study (each adds one group to the previous one)
FEATURE_SETS = {
    "1_time_only": ["time"],
    "2_time+lags": ["time", "lags"],
    "3_time+lags+rolling": ["time", "lags", "rolling"],
    "4_+lagged_electrical": ["time", "lags", "rolling", "electrical"],
    "5_conditional_(realised_future_electrical)": ["time", "lags", "rolling", "electrical", "conditional"],
}


def columns_for(feature_set: str, columns) -> list:
    groups = feature_groups(columns)
    return [c for g in FEATURE_SETS[feature_set] for c in groups[g]]
