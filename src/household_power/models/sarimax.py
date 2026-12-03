"""
SARIMA / SARIMAX models (Parts 4 and 5).

Workflow (Box–Jenkins, as in Time Series Lecture/Tutorial 2):
1. Grid search over (p, d, q) ∈ {0..6} × {0..2} × {0..6} = 147 models by AIC, with the daily seasonal part fixed
   at (1, 1, 1, 24) (stage 1). Then a smaller search over the seasonal (P, D, Q) for the best (p, d, q) (stage 2).
   The results are cached in outputs/metrics/, because 147 seasonal fits on hourly data take ~10–30 minutes.
2. Fit the selected model and check the residuals (ACF, histogram, Ljung–Box).
3. Rolling day-ahead forecasts with 95% confidence intervals: the parameters are estimated once, then at
   each midnight origin the model state is updated with the newly observed data (`append`, no refit).
"""
import time
import warnings
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config as cfg

warnings.filterwarnings("ignore")


def recent_window(y: pd.Series, weeks: int) -> pd.Series:
    """The last `weeks` weeks of a series (SARIMA on all 4 years of hourly data would be very slow)."""
    return y.iloc[-weeks * cfg.WEEKLY_PERIOD:]


def _fit_one(y, order, seasonal_order, exog=None, maxiter=cfg.SARIMA_MAXITER):
    """Fit one candidate and return its scores. Failures are recorded, never raised."""
    t0 = time.time()
    try:
        res = SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order,
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=maxiter)
        return {"order": order, "seasonal_order": seasonal_order, "aic": res.aic, "bic": res.bic,
                "converged": bool(res.mle_retvals.get("converged", False)), "seconds": round(time.time() - t0, 1)}
    except Exception as e:      # numerical failure for an extreme order: skip it
        return {"order": order, "seasonal_order": seasonal_order, "aic": np.nan, "bic": np.nan,
                "converged": False, "seconds": round(time.time() - t0, 1), "error": str(e)[:80]}


def _parse_tuples(df):
    for col in ("order", "seasonal_order"):
        df[col] = df[col].apply(lambda v: tuple(int(x) for x in str(v).strip("()").split(",")) if isinstance(v, str) else v)
    return df


def grid_search_sarima(y, p_range=cfg.SARIMA_P, d_range=cfg.SARIMA_D, q_range=cfg.SARIMA_Q,
                       seasonal_order=cfg.SARIMA_SEASONAL_STAGE1, n_jobs=cfg.SARIMA_N_JOBS,
                       cache_name="sarima_grid_stage1.csv", refit=False) -> pd.DataFrame:
    """Stage 1: every (p, d, q) with a fixed seasonal part, ranked by AIC (lowest = preferred). Cached."""
    cache = cfg.METRICS_DIR / cache_name
    if cache.exists() and not refit:
        return _parse_tuples(pd.read_csv(cache))
    orders = list(product(p_range, d_range, q_range))
    print(f"Fitting {len(orders)} SARIMA models (this can take 10-30 minutes; results are cached) ...")
    rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_fit_one)(y, o, seasonal_order) for o in orders)
    table = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    table.to_csv(cache, index=False)
    return table


def seasonal_grid_search(y, order, grid=cfg.SARIMA_SEASONAL_GRID, n_jobs=cfg.SARIMA_N_JOBS,
                         cache_name="sarima_grid_stage2_seasonal.csv", refit=False) -> pd.DataFrame:
    """Stage 2: seasonal (P, D, Q) at s = 24 for the best non-seasonal (p, d, q). Cached."""
    cache = cfg.METRICS_DIR / cache_name
    if cache.exists() and not refit:
        return _parse_tuples(pd.read_csv(cache))
    seasonals = [(P, D, Q, cfg.DAILY_PERIOD) for P, D, Q in product(grid["P"], grid["D"], grid["Q"])]
    rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_fit_one)(y, order, s) for s in seasonals)
    table = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    table.to_csv(cache, index=False)
    return table


def select_best(table: pd.DataFrame, column: str = "order"):
    """Lowest-AIC model among those whose optimiser CONVERGED.

    A non-converged fit has unreliable parameters (and its AIC may be an artefact of stopping early),
    so it is not selected even if its AIC is lowest. Falls back to the overall lowest AIC if none converged.
    """
    ok = table.dropna(subset=["aic"])
    conv = ok[ok["converged"].astype(bool)]
    return tuple((conv if len(conv) else ok).iloc[0][column])


def fit_sarimax(y, order, seasonal_order, exog=None, maxiter=200):
    """Fit the final SARIMA(X) model by maximum likelihood."""
    model = SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    return model.fit(disp=False, maxiter=maxiter)


# ── Exogenous regressors (Part 5) ──────────────────────────────────────────────────────────────
def calendar_exog(index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Regressors that are known in advance: the weekend indicator and two weekly Fourier pairs.
    The SARIMA seasonal part (s = 24) handles the daily cycle. These terms add the weekly pattern,
    which a seasonal period of 168 would handle too, but at a very high computational cost.
    """
    t = np.arange(len(index)) if not isinstance(index, pd.DatetimeIndex) else (
        (index - pd.Timestamp("2006-12-18")) / pd.Timedelta(hours=1)).to_numpy()
    X = pd.DataFrame(index=index)
    X["is_weekend"] = (index.dayofweek >= 5).astype(float)
    for k in (1, 2):
        X[f"week_sin_{k}"] = np.sin(2 * np.pi * k * t / cfg.WEEKLY_PERIOD)
        X[f"week_cos_{k}"] = np.cos(2 * np.pi * k * t / cfg.WEEKLY_PERIOD)
    return X


def conditional_exog(df: pd.DataFrame) -> pd.DataFrame:
    """Same-hour electrical measurements. Their FUTURE values are not known at the forecast origin."""
    return df[cfg.ELECTRICAL_VARS].copy()


# ── Rolling day-ahead forecasts ────────────────────────────────────────────────────────────────
def rolling_sarimax_forecasts(fit, y: pd.Series, origins, exog: pd.DataFrame = None,
                              horizon: int = cfg.HORIZON, alpha: float = 0.05, name: str = "sarima") -> pd.DataFrame:
    """
    For each midnight origin: append the data observed since the end of the fitting window (parameters
    unchanged), then forecast the next `horizon` hours with a (1 − alpha) confidence interval.
    """
    fit_end = fit.fittedvalues.index[-1]
    parts = []
    for origin in origins:
        new_y = y.loc[fit_end + pd.Timedelta(hours=1): origin - pd.Timedelta(hours=1)]
        new_x = None if exog is None else exog.loc[new_y.index]
        res = fit.append(new_y, exog=new_x) if len(new_y) else fit
        fut_idx = pd.date_range(origin, periods=horizon, freq="h")
        fc = res.get_forecast(steps=horizon, exog=None if exog is None else exog.loc[fut_idx])
        ci = fc.conf_int(alpha=alpha)
        parts.append(pd.DataFrame({name: fc.predicted_mean.to_numpy(),
                                   f"{name}_lower95": ci.iloc[:, 0].to_numpy(),
                                   f"{name}_upper95": ci.iloc[:, 1].to_numpy()}, index=fut_idx))
    return pd.concat(parts)


def future_forecast(y: pd.Series, order, seasonal_order, horizon: int = cfg.HORIZON,
                    weeks: int = cfg.SARIMA_FIT_WEEKS, alpha: float = 0.05) -> pd.DataFrame:
    """A genuine forecast of the 24 hours AFTER the last available observation (no actuals to compare)."""
    fit = fit_sarimax(recent_window(y, weeks), order, seasonal_order)
    fc = fit.get_forecast(steps=horizon)
    ci = fc.conf_int(alpha=alpha)
    return pd.DataFrame({"forecast": fc.predicted_mean, "lower95": ci.iloc[:, 0], "upper95": ci.iloc[:, 1]})
