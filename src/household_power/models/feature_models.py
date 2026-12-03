"""
Feature-based machine-learning model (Parts 5 and 6): gradient-boosted trees on lag, rolling, calendar and
electrical features.

Design:
* One **direct** model predicts each hour from features available at the preceding midnight (all lags ≥ 24 h).
  It is evaluated on exactly the same 14 test days and the same 24-hour day-ahead task as the other models.
* Hyperparameters and the feature set are chosen on a **validation** period (the 14 days before the test
  period), never on the test set. The model is then refitted on all pre-test data.
* XGBoost is used when installed (Chen & Guestrin, 2016). Otherwise scikit-learn's
  HistGradientBoostingRegressor, so the pipeline always runs.
"""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from .. import config as cfg
from ..evaluation import mae
from ..features import FEATURE_SETS, columns_for, feature_groups

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

PARAM_GRID = {"max_depth": [4, 6], "learning_rate": [0.03, 0.08], "n_estimators": [400]}


def make_model(max_depth=6, learning_rate=0.05, n_estimators=400):
    if HAS_XGB:
        return XGBRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                            random_state=cfg.RANDOM_STATE, n_jobs=-1, tree_method="hist")
    return HistGradientBoostingRegressor(max_depth=max_depth, learning_rate=learning_rate,
                                         max_iter=n_estimators, random_state=cfg.RANDOM_STATE)


def split_periods(table: pd.DataFrame, test_start: pd.Timestamp, val_days: int = cfg.VALIDATION_DAYS):
    """train | validation (last `val_days` before test) | test. Rows with missing lags are dropped."""
    table = table.dropna()
    val_start = test_start - pd.Timedelta(days=val_days)
    return table.loc[: val_start - pd.Timedelta(hours=1)], table.loc[val_start: test_start - pd.Timedelta(hours=1)], table.loc[test_start:]


def tune_on_validation(train, val, cols, target=cfg.TARGET):
    """Small grid search on the validation period. Returns the best parameters and their validation MAE."""
    best = None
    for md, lr, ne in product(PARAM_GRID["max_depth"], PARAM_GRID["learning_rate"], PARAM_GRID["n_estimators"]):
        m = make_model(md, lr, ne).fit(train[cols], train[target])
        score = mae(val[target], m.predict(val[cols]))
        if best is None or score < best[1]:
            best = ({"max_depth": md, "learning_rate": lr, "n_estimators": ne}, score)
    return best


def ablation_study(table: pd.DataFrame, test_start, target=cfg.TARGET) -> tuple:
    """
    Fit one model per feature set (each adds a feature group). Validation MAE selects the final realistic
    set. Test MAE is reported for every set (for discussion only, not for selection).
    Returns (results table, test predictions per set, fitted models per set).
    """
    train, val, test = split_periods(table, test_start)
    rows, preds, models = [], {}, {}
    for name in FEATURE_SETS:
        cols = columns_for(name, table.columns)
        params, val_mae = tune_on_validation(train, val, cols, target)
        full = pd.concat([train, val])
        model = make_model(**params).fit(full[cols], full[target])
        preds[name] = pd.Series(model.predict(test[cols]), index=test.index)
        models[name] = (model, cols)
        rows.append({"feature_set": name, "n_features": len(cols), **params,
                     "validation_MAE": val_mae, "test_MAE": mae(test[target], preds[name]),
                     "realistic_forecast": "conditional" not in name})
    return pd.DataFrame(rows), pd.DataFrame(preds), models


def select_final_set(ablation: pd.DataFrame) -> str:
    """The realistic (non-conditional) feature set with the lowest VALIDATION error."""
    realistic = ablation[ablation["realistic_forecast"]]
    return realistic.sort_values("validation_MAE").iloc[0]["feature_set"]


def grouped_permutation_importance(model, X, y, n_repeats=5) -> pd.DataFrame:
    """Permutation importance (increase in MAE when a feature is shuffled), per feature and per group."""
    r = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=cfg.RANDOM_STATE,
                               scoring="neg_mean_absolute_error", n_jobs=-1)
    imp = pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
    groups = feature_groups(X.columns)
    lookup = {c: g for g, cols in groups.items() for c in cols}
    imp["group"] = imp["feature"].map(lookup)
    return imp.sort_values("importance", ascending=False).reset_index(drop=True)
