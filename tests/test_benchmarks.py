import numpy as np
import pandas as pd

from household_power.models import benchmarks as B


def _series(n=24 * 30):
    idx = pd.date_range("2010-01-01", periods=n, freq="h")
    return pd.Series(np.sin(2 * np.pi * np.arange(n) / 24) + np.arange(n) * 0.01, index=idx)


def test_forecast_lengths_match_test_period():
    y = _series()
    origins = list(y.index[-72:][::24])                       # 3 origins → 72 forecast hours
    fc = B.rolling_benchmark_forecasts(y, origins)
    assert len(fc) == 72
    assert fc.index.equals(y.index[-72:])
    assert set(fc.columns) == set(B.BENCHMARKS)


def test_seasonal_naive_repeats_last_season():
    y = _series()
    fc = B.seasonal_naive_forecast(y, 48, 24)
    assert np.allclose(fc[:24], y.iloc[-24:].values)
    assert np.allclose(fc[24:], y.iloc[-24:].values)


def test_benchmarks_use_only_past_data():
    y = _series()
    origin = y.index[-24]
    fc = B.rolling_benchmark_forecasts(y, [origin])
    y_changed = y.copy()
    y_changed.loc[origin:] = 999.0                           # changing the future must not change forecasts
    fc2 = B.rolling_benchmark_forecasts(y_changed, [origin])
    pd.testing.assert_frame_equal(fc, fc2)
