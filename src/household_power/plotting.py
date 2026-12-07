"""
Plotting helpers. Every figure has a title, axis labels with units and a legend, and is saved at 200 dpi in
outputs/figures/ so it can go straight into the report.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

from . import config as cfg

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10,
                     "axes.titlesize": 12, "axes.labelsize": 10, "legend.fontsize": 8})
KW = "Global active power (kW)"

# Consistent colours / styles per model across every figure
STYLE = {
    "actual": dict(color="black", lw=1.8), "mean": dict(color="#9e9e9e", ls=":"),
    "naive": dict(color="#bdbdbd", ls="--"), "drift": dict(color="#8d6e63", ls=":"),
    "seasonal_naive_daily": dict(color="#64b5f6", ls="--"), "seasonal_naive_weekly": dict(color="#1565c0", ls="--"),
    "sarima": dict(color="#ef6c00"), "sarimax": dict(color="#d84315"), "sarimax_conditional": dict(color="#ff8a65", ls="-."),
    "feature_model": dict(color="#2e7d32"), "feature_model_conditional": dict(color="#81c784", ls="-."),
    "foundation_model": dict(color="#6a1b9a"), "foundation_model_calendar": dict(color="#ba68c8", ls="-."),
}


def save(fig, name):
    path = cfg.FIGURE_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path


# ── Exploratory analysis (Part 1) ───────────────────────────────────────────────────────────────
def plot_overview(df):
    y = df[cfg.TARGET]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    y.resample("D").mean().plot(ax=axes[0], lw=0.8, label="Daily mean")
    y.resample("30D").mean().plot(ax=axes[0], lw=2, color="black", label="30-day mean")
    axes[0].set_title("Household global active power, Dec 2006 – Nov 2010 (daily means)")
    axes[0].set_ylabel(KW); axes[0].set_xlabel(""); axes[0].legend()
    y.loc["2010-10-04":"2010-10-17"].plot(ax=axes[1], lw=1)
    axes[1].set_title("Two weeks of hourly data (4–17 Oct 2010): daily cycle, evening peaks, weekend differences")
    axes[1].set_ylabel(KW); axes[1].set_xlabel("")
    monthly = y.groupby(y.index.month).mean()
    axes[2].bar(monthly.index, monthly.values, color="#1565c0")
    axes[2].set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    axes[2].set_title("Average by calendar month (annual seasonality: winter heating/lighting)")
    axes[2].set_ylabel(KW)
    fig.tight_layout()
    return fig


def plot_profiles(df):
    y = df[cfg.TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    prof = y.groupby([y.index.dayofweek >= 5, y.index.hour]).mean().unstack(0)
    prof.columns = ["Weekday", "Weekend"]
    prof.plot(ax=axes[0], marker="o", ms=3)
    axes[0].set_title("Average daily profile"); axes[0].set_xlabel("Hour of day"); axes[0].set_ylabel(KW)
    heat = y.groupby([y.index.dayofweek, y.index.hour]).mean().unstack()
    im = axes[1].imshow(heat, aspect="auto", cmap="viridis")
    axes[1].set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    axes[1].set_xlabel("Hour of day"); axes[1].set_title("Mean power by weekday and hour"); axes[1].grid(False)
    fig.colorbar(im, ax=axes[1], label=KW)
    fig.tight_layout()
    return fig


def plot_stl(y, period=cfg.DAILY_PERIOD, title="STL decomposition (period = 24 h)"):
    res = STL(y, period=period, robust=True).fit()
    fig = res.plot()
    fig.set_size_inches(12, 8)
    fig.suptitle(title, y=1.01)
    for ax in fig.axes:
        ax.set_xlabel("")
    fig.axes[0].set_ylabel(KW)
    return fig, res


def plot_acf_pacf(series, lags=200, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    plot_acf(series.dropna(), lags=lags, ax=axes[0], markersize=2)
    plot_pacf(series.dropna(), lags=min(lags, 100), ax=axes[1], method="ywm", markersize=2)
    axes[0].set_title(f"ACF {title}"); axes[1].set_title(f"PACF {title}")
    for ax in axes:
        ax.set_xlabel("Lag (hours)")
        for k in (24, 48, 168):
            if k <= ax.get_xlim()[1]:
                ax.axvline(k, color="red", alpha=0.25, lw=1)
    fig.tight_layout()
    return fig


# ── Forecast plots (Part 8) ─────────────────────────────────────────────────────────────────────
def plot_forecasts(forecasts, models, history=None, title="", intervals=None, ax=None):
    """Actual vs selected forecasts. `intervals`: dict model → (lower_col, upper_col, label)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(13, 4.8))
    else:
        fig = ax.figure
    if history is not None:
        history.plot(ax=ax, color="grey", alpha=0.6, lw=1, label="Training data")
    forecasts["actual"].plot(ax=ax, label="Actual (test)", **STYLE["actual"])
    for m in models:
        if m in forecasts and forecasts[m].notna().any():
            forecasts[m].plot(ax=ax, label=m, **STYLE.get(m, {}))
    for m, (lo, hi, lab) in (intervals or {}).items():
        if lo in forecasts:
            ax.fill_between(forecasts.index, forecasts[lo], forecasts[hi], alpha=0.15,
                            color=STYLE.get(m, {}).get("color", "grey"), label=lab)
    ax.set_title(title); ax.set_ylabel(KW); ax.set_xlabel("")
    ax.legend(ncol=4, loc="upper left")
    return fig


def plot_all_models_grid(forecasts, groups):
    """One panel per model family (keeps a 14-day plot readable): actual + that family's forecasts."""
    fig, axes = plt.subplots(len(groups), 1, figsize=(13, 3.0 * len(groups)), sharex=True)
    for ax, (title, models) in zip(np.atleast_1d(axes), groups.items()):
        plot_forecasts(forecasts, models, title=title, ax=ax)
    fig.suptitle("Rolling day-ahead forecasts over the 14-day test period (12–25 Nov 2010)", y=1.0, fontsize=13)
    fig.tight_layout()
    return fig


def plot_metric_bars(table, benchmark):
    t = table.set_index("model").sort_values("MASE")
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.5))
    colors = ["#c62828" if "conditional" in m else ("#1565c0" if m == benchmark else "#78909c") for m in t.index]
    ax.barh(t.index, t["MASE"], color=colors)
    ax.axvline(t.loc[benchmark, "MASE"], color="#1565c0", ls="--", lw=1, label=f"Strongest benchmark ({benchmark})")
    for i, v in enumerate(t["MASE"]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("MASE (lower is better; scaled by in-sample same-hour-yesterday error)")
    ax.set_title("Test-period accuracy of all models (red = conditional, uses realised future data)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_error_by_hour(err, models):
    fig, ax = plt.subplots(figsize=(11, 4))
    for m in models:
        if m in err:
            ax.plot(err.index, err[m], marker="o", ms=3, label=m, **{k: v for k, v in STYLE.get(m, {}).items() if k != "lw"})
    ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean absolute error (kW)")
    ax.set_title("Where the errors happen: MAE by hour of day over the test period")
    ax.legend(ncol=3)
    fig.tight_layout()
    return fig


def plot_importance(imp, top=20):
    t = imp.head(top).iloc[::-1]
    group_col = {"time": "#1565c0", "lags": "#2e7d32", "rolling": "#ef6c00", "electrical": "#6a1b9a"}
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(t) + 1.5))
    ax.barh(t["feature"], t["importance"], xerr=t["std"], color=[group_col.get(g, "grey") for g in t["group"]])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in group_col.values()]
    ax.legend(handles, group_col.keys(), title="Feature group", loc="lower right")
    ax.set_xlabel("Permutation importance: increase in validation MAE (kW) when shuffled\n(model fitted on the training period only)")
    ax.set_title("Feature importance of the final feature-based model")
    fig.tight_layout()
    return fig
