"""
Accuracy metrics, rolling-origin helpers, statistical tests and stationarity tests (Parts 1, 2 and 8).
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss

from . import config as cfg


# ── Point-forecast metrics ──────────────────────────────────────────────────────────────────────
def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    # np.sqrt(MSE): sklearn's `squared=False` (used in the demo script) was removed in scikit-learn 1.6
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def bias(y_true, y_pred) -> float:
    """Mean of (forecast − actual): positive = over-forecasting, negative = under-forecasting."""
    return float(np.mean(np.asarray(y_pred) - np.asarray(y_true)))


def mase(y_true, y_pred, y_train, seasonality: int = cfg.DAILY_PERIOD) -> float:
    """
    Mean Absolute Scaled Error (Hyndman & Koehler, 2006): the forecast MAE divided by the in-sample MAE of a
    seasonal naive forecast on the training data. MASE < 1 means more accurate than a typical in-sample
    same-hour-yesterday forecast. Scale-free, so it can be compared across series.
    """
    y_train = np.asarray(y_train, dtype=float)
    scale = np.mean(np.abs(y_train[seasonality:] - y_train[:-seasonality]))
    return np.nan if scale == 0 else mae(y_true, y_pred) / scale


def evaluate_forecast(name, y_true, y_pred, y_train) -> dict:
    y_true = pd.Series(y_true, dtype=float)
    y_pred = pd.Series(np.asarray(y_pred, dtype=float), index=y_true.index)
    ok = y_true.notna() & y_pred.notna()
    return {"model": name, "MAE": mae(y_true[ok], y_pred[ok]), "RMSE": rmse(y_true[ok], y_pred[ok]),
            "MASE": mase(y_true[ok], y_pred[ok], y_train), "Bias": bias(y_true[ok], y_pred[ok]),
            "n_hours": int(ok.sum())}


def comparison_table(forecasts: pd.DataFrame, y_train, actual_col: str = "actual") -> pd.DataFrame:
    """Evaluate every forecast column against the actual values. Sorted by MASE, best first."""
    rows = [evaluate_forecast(c, forecasts[actual_col], forecasts[c], y_train)
            for c in forecasts.columns if c != actual_col and forecasts[c].notna().any()]
    return pd.DataFrame(rows).sort_values("MASE").reset_index(drop=True)


def skill_vs_benchmark(table: pd.DataFrame, benchmark: str) -> pd.Series:
    """Skill score = 1 − MAE_model / MAE_benchmark (positive = better than the benchmark)."""
    ref = table.set_index("model").loc[benchmark, "MAE"]
    return (1 - table.set_index("model")["MAE"] / ref).rename(f"skill_vs_{benchmark}")


def diebold_mariano(actual, f1, f2, h: int = cfg.HORIZON, power: int = 1) -> dict:
    """
    Diebold–Mariano test (1995) with the Harvey et al. (1997) small-sample correction: are forecasts f1 and f2
    equally accurate? Uses absolute (power=1) or squared (power=2) errors and a HAC variance with h−1 lags,
    because errors from multi-step forecasts are autocorrelated. Negative statistic = f1 more accurate.
    """
    a, f1, f2 = (np.asarray(x, dtype=float) for x in (actual, f1, f2))
    d = np.abs(a - f1) ** power - np.abs(a - f2) ** power
    n, d_bar = len(d), d.mean()
    gamma = [np.mean((d[k:] - d_bar) * (d[: n - k] - d_bar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return {"DM": np.nan, "p_value": np.nan}
    dm = d_bar / np.sqrt(var)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(np.abs(dm), df=n - 1)
    return {"DM": float(dm), "p_value": float(p)}


def interval_coverage(actual, lower, upper) -> float:
    a = np.asarray(actual)
    return float(np.mean((a >= np.asarray(lower)) & (a <= np.asarray(upper))))


def error_by_hour(forecasts: pd.DataFrame, actual_col: str = "actual") -> pd.DataFrame:
    """Mean absolute error of each model for each hour of the day (error diagnostics)."""
    err = forecasts.drop(columns=[actual_col]).sub(forecasts[actual_col], axis=0).abs()
    return err.groupby(err.index.hour).mean()


# ── Residual diagnostics ────────────────────────────────────────────────────────────────────────
def ljung_box(residuals, lags=(24, 48, 168)) -> pd.DataFrame:
    """Ljung–Box test. H0: residuals are white noise. p > 0.05 means no autocorrelation left."""
    res = pd.Series(residuals).dropna()
    out = acorr_ljungbox(res, lags=list(lags), return_df=True)
    out["white_noise_at_5pct"] = out["lb_pvalue"] > 0.05
    return out


# ── Stationarity tests (Part 1 / Part 4) ────────────────────────────────────────────────────────
def stationarity_tests(series: pd.Series, name: str) -> dict:
    """
    ADF (H0: unit root → non-stationary) and KPSS (H0: stationary) together (joint testing strategy):
      ADF rejects and KPSS does not  → stationary
      ADF fails and KPSS rejects     → non-stationary (difference it)
      both reject                    → trend/difference-stationary, mixed evidence
    """
    x = pd.Series(series).dropna()
    adf_stat, adf_p, adf_lags, *_ = adfuller(x, autolag="AIC")
    kpss_stat, kpss_p, *_ = kpss(x, regression="c", nlags="auto")     # KPSS p is capped to [0.01, 0.10]
    if adf_p <= 0.05 and kpss_p > 0.05:
        verdict = "stationary"
    elif adf_p > 0.05 and kpss_p <= 0.05:
        verdict = "non-stationary"
    elif adf_p <= 0.05 and kpss_p <= 0.05:
        verdict = "mixed (ADF: no unit root; KPSS: not level-stationary)"
    else:
        verdict = "inconclusive"
    return {"series": name, "n": len(x), "ADF_stat": round(adf_stat, 3), "ADF_p": round(adf_p, 4),
            "ADF_lags": adf_lags, "KPSS_stat": round(kpss_stat, 3), "KPSS_p": round(kpss_p, 3),
            "verdict": verdict}
