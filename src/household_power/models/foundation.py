"""
Time-series foundation model (Part 7): Amazon **Chronos-2** (Ansari et al., 2024; Chronos-2, 2025),
used zero-shot, i.e. no training on this household's data.

Two variants are run at the same 14 midnight origins:
* `chronos2`          : target-only. The model sees the last `CHRONOS_CONTEXT_HOURS` hours of past demand.
* `chronos2_calendar` : covariate-informed. It is also given calendar covariates (hour/weekday sin/cos,
                        weekend flag) for the past AND the next 24 hours. These are genuinely known in advance.

Chronos needs `pip install "chronos-forecasting>=2.3"` and downloads its weights from Hugging Face
(a GPU is faster but not required). Results are cached in outputs/forecasts/, so the rest of the pipeline
and the marker can re-run everything without a GPU. If neither Chronos nor a cache is available, the pipeline
skips this model and says so, instead of crashing.
"""
import numpy as np
import pandas as pd

from .. import config as cfg

CACHE_PATH = cfg.FORECAST_DIR / "foundation_chronos2_cache.csv"
CAL_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"]


def chronos_available() -> bool:
    try:
        from chronos import Chronos2Pipeline  # noqa: F401
        return True
    except ImportError:
        return False


def _calendar(index):
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * index.hour / 24), "hour_cos": np.cos(2 * np.pi * index.hour / 24),
        "dow_sin": np.sin(2 * np.pi * index.dayofweek / 7), "dow_cos": np.cos(2 * np.pi * index.dayofweek / 7),
        "is_weekend": (index.dayofweek >= 5).astype(float)}, index=index)


def _quantile_col(frame, q):
    for c in (str(q), q, f"{q:.1f}", f"{q:.2f}"):
        if c in frame.columns:
            return c
    raise KeyError(f"No column for quantile {q} in {list(frame.columns)}")


def chronos2_rolling_forecasts(y: pd.Series, origins, horizon=cfg.HORIZON, context_hours=cfg.CHRONOS_CONTEXT_HOURS,
                               quantiles=cfg.CHRONOS_QUANTILES, use_calendar=False, pipeline=None) -> pd.DataFrame:
    """
    One batched Chronos-2 call covering all origins: each origin becomes its own series ("item_id") whose
    context ends just before that midnight. Returns median, 10% and 90% quantiles for every test hour.
    """
    import torch
    from chronos import Chronos2Pipeline

    if pipeline is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pipeline = Chronos2Pipeline.from_pretrained(cfg.CHRONOS_MODEL, device_map=device)

    ctx_parts, fut_parts = [], []
    for i, origin in enumerate(origins):
        hist = y.loc[: origin - pd.Timedelta(hours=1)].iloc[-context_hours:]
        ctx = pd.DataFrame({"item_id": f"o{i:02d}", "timestamp": hist.index, "target": hist.to_numpy()})
        if use_calendar:
            ctx = pd.concat([ctx, _calendar(hist.index).reset_index(drop=True)], axis=1)
            fut_idx = pd.date_range(origin, periods=horizon, freq="h")
            fut = pd.concat([pd.DataFrame({"item_id": f"o{i:02d}", "timestamp": fut_idx}),
                             _calendar(fut_idx).reset_index(drop=True)], axis=1)
            fut_parts.append(fut)
        ctx_parts.append(ctx)

    kwargs = dict(prediction_length=horizon, quantile_levels=quantiles,
                  id_column="item_id", timestamp_column="timestamp", target="target")
    if use_calendar:
        kwargs["future_df"] = pd.concat(fut_parts, ignore_index=True)
    pred = pipeline.predict_df(pd.concat(ctx_parts, ignore_index=True), **kwargs)

    name = "chronos2_calendar" if use_calendar else "chronos2"
    pred = pred.sort_values(["item_id", "timestamp"])
    out = pd.DataFrame({
        name: pred[_quantile_col(pred, 0.5)].to_numpy(),
        f"{name}_q10": pred[_quantile_col(pred, 0.1)].to_numpy(),
        f"{name}_q90": pred[_quantile_col(pred, 0.9)].to_numpy(),
    }, index=pd.DatetimeIndex(pred["timestamp"].to_numpy()))
    return out


def run_or_load_foundation(y, origins, force=False) -> pd.DataFrame:
    """Run Chronos-2 (both variants) if possible and cache the result; otherwise load the cache, if present."""
    if CACHE_PATH.exists() and not force:
        print(f"Loading cached Chronos-2 forecasts from {CACHE_PATH.name}")
        return pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
    if not chronos_available():
        print("Chronos-2 not installed and no cache found: foundation model skipped. "
              'Install with  pip install "chronos-forecasting>=2.3"  (see notebooks/06_foundation_model.ipynb).')
        return pd.DataFrame()
    import torch
    from chronos import Chronos2Pipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(cfg.CHRONOS_MODEL, device_map=device)
    base = chronos2_rolling_forecasts(y, origins, pipeline=pipe, use_calendar=False)
    try:
        cal = chronos2_rolling_forecasts(y, origins, pipeline=pipe, use_calendar=True)
        out = base.join(cal)
    except Exception as e:          # covariate API differs between versions: keep the target-only result
        print(f"Calendar-covariate variant failed ({e}); keeping target-only Chronos-2.")
        out = base
    out.to_csv(CACHE_PATH)
    return out
