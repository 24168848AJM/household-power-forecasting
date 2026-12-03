import pandas as pd
import pytest

from household_power import config as cfg
from household_power import data as D


def test_fill_gaps_removes_all_missing_values():
    idx = pd.date_range("2010-01-01", periods=24 * 21, freq="h")
    df = pd.DataFrame({cfg.TARGET: range(len(idx))}, index=idx, dtype=float)
    df.iloc[30:32] = None                     # short gap → interpolation
    df.iloc[24 * 10: 24 * 13] = None          # 3-day gap → weekly fill
    out = D.fill_gaps(df)
    assert not out.isna().any().any()
    assert out.iloc[24 * 10, 0] == df.iloc[24 * 3, 0]       # copied from one week earlier


@pytest.mark.skipif(not cfg.PROCESSED_PATH.exists(), reason="processed data not built yet")
def test_processed_dataset_has_no_missing_target_values():
    df = D.load_hourly_dataset()
    assert df[cfg.TARGET].notna().all()
    assert df.index.freq == "h"
