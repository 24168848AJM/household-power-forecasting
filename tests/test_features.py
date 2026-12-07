import numpy as np
import pandas as pd

from household_power import config as cfg
from household_power import features as F


def _df(n=24 * 60):
    idx = pd.date_range("2010-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    d = {cfg.TARGET: rng.random(n)}
    for v in cfg.ELECTRICAL_VARS:
        d[v] = rng.random(n)
    return pd.DataFrame(d, index=idx)


def test_lag_features_do_not_use_future_target_values():
    """Changing the target from time t onwards must not change any realistic feature for hours < t + 24."""
    df = _df()
    t = df.index[24 * 40]
    a = F.make_feature_table(df)
    df2 = df.copy()
    df2.loc[t:, cfg.TARGET] = 1000.0
    b = F.make_feature_table(df2)
    realistic = [c for g in ["time", "lags", "rolling", "electrical"] for c in F.feature_groups(a.columns)[g]]
    window = slice(t, t + pd.Timedelta(hours=23))            # the whole day that starts at origin t
    pd.testing.assert_frame_equal(a.loc[window, realistic], b.loc[window, realistic])


def test_all_lags_at_least_one_day():
    for lag in F.TARGET_LAGS + F.ELECTRICAL_LAGS:
        assert lag >= cfg.HORIZON


def test_conditional_group_is_separate():
    groups = F.feature_groups(F.make_feature_table(_df()).columns)
    assert groups["conditional"] and all(c.endswith("_now") for c in groups["conditional"])
    for name, gs in F.FEATURE_SETS.items():
        assert ("conditional" in gs) == ("conditional" in name)


def test_electrical_features_do_not_use_future_values():
    """Changing the electrical variables from t onwards must not change the lagged electrical features that day."""
    df = _df()
    t = df.index[24 * 40]
    a = F.make_feature_table(df)
    df2 = df.copy()
    df2.loc[t:, cfg.ELECTRICAL_VARS] = 1000.0
    b = F.make_feature_table(df2)
    cols = F.feature_groups(a.columns)["electrical"]
    window = slice(t, t + pd.Timedelta(hours=23))
    pd.testing.assert_frame_equal(a.loc[window, cols], b.loc[window, cols])
