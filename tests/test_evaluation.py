import numpy as np

from household_power import evaluation as E


def test_mase_is_zero_for_perfect_forecast():
    y_train = np.sin(np.arange(500) / 3) + 2
    y = np.array([1.0, 2.0, 3.0])
    assert E.mase(y, y, y_train, seasonality=24) == 0


def test_metrics_simple_values():
    y, f = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0])
    assert E.mae(y, f) == 2 / 3
    assert np.isclose(E.rmse(y, f), np.sqrt(2 / 3))
    assert E.bias(y, f) == 0


def test_interval_coverage():
    assert E.interval_coverage([1, 2, 3, 4], [0, 0, 0, 5], [2, 2, 4, 6]) == 0.75


def test_select_best_skips_non_converged_models():
    import pandas as pd
    from household_power.models.sarimax import select_best
    grid = pd.DataFrame({"order": [(6, 0, 6), (3, 0, 5)], "aic": [100.0, 101.0], "converged": [False, True]})
    assert select_best(grid, "order") == (3, 0, 5)
