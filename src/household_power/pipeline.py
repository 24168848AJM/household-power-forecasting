"""
End-to-end pipeline (README "Running the pipeline", steps 1–12).

    python scripts/run_pipeline.py              # uses cached SARIMA grid / Chronos forecasts when present
    python scripts/run_pipeline.py --refit-grid # re-run the 147-model SARIMA grid search (~10–30 min)

Every model is evaluated on the SAME task: 14 rolling day-ahead forecasts (one per midnight, 24 hours each)
covering the last 14 complete days of the data (12–25 Nov 2010, 336 hours).
"""
import json

import numpy as np
import pandas as pd

from . import config as cfg
from . import data as D
from . import evaluation as E
from . import features as F
from . import plotting as P
from .models import benchmarks as B
from .models import feature_models as FM
from .models import foundation as FD
from .models import sarimax as S

BENCHMARK_NAMES = list(B.BENCHMARKS)
CONDITIONAL = ["sarimax_conditional", "feature_model_conditional"]


def run_benchmarks(y, origins):
    return B.rolling_benchmark_forecasts(y, origins)


def run_sarima(df, train, origins, refit_grid=False):
    """Grid search (cached), final fit, diagnostics and rolling forecasts for the three SARIMA variants."""
    y = df[cfg.TARGET]
    grid_y = S.recent_window(train[cfg.TARGET], cfg.SARIMA_GRID_WEEKS)
    stage1 = S.grid_search_sarima(grid_y, refit=refit_grid)
    order = S.select_best(stage1, "order")
    stage2 = S.seasonal_grid_search(grid_y, order, refit=refit_grid)
    seasonal = S.select_best(stage2, "seasonal_order")
    print(f"Selected SARIMA{order}x{seasonal}: lowest AIC among converged fits")

    fit_y = S.recent_window(train[cfg.TARGET], cfg.SARIMA_FIT_WEEKS)
    fits, out = {}, []
    variants = {
        "sarima": None,                                            # target only
        "sarimax": S.calendar_exog(df.index),                      # + calendar regressors (known in advance)
        "sarimax_conditional": S.conditional_exog(df),             # + realised same-hour electrical variables
    }
    for name, exog in variants.items():
        fit = S.fit_sarimax(fit_y, order, seasonal, exog=None if exog is None else exog.loc[fit_y.index])
        fits[name] = fit
        out.append(S.rolling_sarimax_forecasts(fit, y, origins, exog=exog, name=name))
    return pd.concat(out, axis=1), fits, {"order": order, "seasonal_order": seasonal}, stage1, stage2


def run_feature_model(df, test_start):
    table = F.make_feature_table(df)
    ablation, preds, models = FM.ablation_study(table, test_start)
    final_set = FM.select_final_set(ablation)
    cond_set = [s for s in F.FEATURE_SETS if "conditional" in s][0]
    forecasts = pd.DataFrame({"feature_model": preds[final_set], "feature_model_conditional": preds[cond_set]})
    _, cols = models[final_set]
    train, val, _ = FM.split_periods(table, test_start)
    # Importance is measured on the validation period with a model fitted on the TRAINING period only
    # (the final model has seen the validation days, which would make its importances in-sample).
    params = ablation.set_index("feature_set").loc[final_set, ["max_depth", "learning_rate", "n_estimators"]]
    imp_model = FM.make_model(int(params["max_depth"]), float(params["learning_rate"]), int(params["n_estimators"]))
    imp_model.fit(train[cols], train[cfg.TARGET])
    importance = FM.grouped_permutation_importance(imp_model, val[cols], val[cfg.TARGET])
    return forecasts, ablation, final_set, importance, models[final_set]


def run_pipeline(refit_grid=False, run_foundation=True, make_figures=True):
    # 1–4. data
    df = D.load_hourly_dataset()
    train, test = D.train_test_split_by_days(df)
    origins = D.forecast_origins(test.index)
    y, y_train = df[cfg.TARGET], train[cfg.TARGET]
    print(f"Train: {train.index[0]} → {train.index[-1]} ({len(train)} h) | "
          f"Test: {test.index[0]} → {test.index[-1]} ({len(test)} h, {len(origins)} origins)")

    # 5–10. models
    fc = pd.DataFrame({"actual": test[cfg.TARGET]})
    fc = fc.join(run_benchmarks(y, origins))
    sar, sar_fits, sar_spec, stage1, stage2 = run_sarima(df, train, origins, refit_grid)
    fc = fc.join(sar)
    feat, ablation, final_set, importance, (final_model, final_cols) = run_feature_model(df, test.index[0])
    fc = fc.join(feat)
    if run_foundation:
        fnd = FD.run_or_load_foundation(y, origins)
        if not fnd.empty:
            fnd = fnd.rename(columns=lambda c: c.replace("chronos2_calendar", "foundation_model_calendar")
                             .replace("chronos2", "foundation_model"))
            fc = fc.join(fnd)

    # 11. evaluation
    point_cols = [c for c in fc.columns if not any(s in c for s in ("_lower95", "_upper95", "_q10", "_q90"))]
    table = E.comparison_table(fc[point_cols], y_train)
    table["forecast_type"] = np.where(table["model"].isin(CONDITIONAL), "conditional (uses realised future data)",
                                      np.where(table["model"].isin(BENCHMARK_NAMES), "benchmark", "genuine forecast"))
    bench = table[table["model"].isin(BENCHMARK_NAMES)].iloc[0]["model"]
    table = table.join(E.skill_vs_benchmark(table, bench), on="model")
    dm = pd.DataFrame([{"model": m, **E.diebold_mariano(fc["actual"], fc[m], fc[bench])}
                       for m in table["model"] if m != bench])
    coverage = {"sarima_95%": E.interval_coverage(fc["actual"], fc["sarima_lower95"], fc["sarima_upper95"]),
                "sarimax_95%": E.interval_coverage(fc["actual"], fc["sarimax_lower95"], fc["sarimax_upper95"])}
    for m in ("foundation_model", "foundation_model_calendar"):
        if f"{m}_q10" in fc:
            coverage[f"{m}_80%"] = E.interval_coverage(fc["actual"], fc[f"{m}_q10"], fc[f"{m}_q90"])
    err_hour = E.error_by_hour(fc[point_cols])
    resid = sar_fits["sarima"].resid.iloc[cfg.DAILY_PERIOD + 1:]       # drop the start-up of the seasonal difference
    resid_lb = E.ljung_box(resid)
    future = S.future_forecast(y, sar_spec["order"], sar_spec["seasonal_order"])

    # 12. save outputs
    fc.to_csv(cfg.FORECAST_DIR / "all_forecasts.csv")
    future.to_csv(cfg.FORECAST_DIR / "sarima_future_24h_after_data_end.csv")
    table.to_csv(cfg.METRICS_DIR / "model_comparison.csv", index=False)
    dm.to_csv(cfg.METRICS_DIR / "diebold_mariano_vs_strongest_benchmark.csv", index=False)
    ablation.to_csv(cfg.METRICS_DIR / "feature_ablation.csv", index=False)
    importance.to_csv(cfg.METRICS_DIR / "feature_importance.csv", index=False)
    err_hour.to_csv(cfg.METRICS_DIR / "error_by_hour.csv")
    resid_lb.to_csv(cfg.METRICS_DIR / "sarima_residual_ljung_box.csv")
    summary = {"strongest_benchmark": bench, "sarima_order": sar_spec["order"],
               "sarima_seasonal_order": sar_spec["seasonal_order"], "feature_model_final_set": final_set,
               "interval_coverage": coverage, "test_period": [str(test.index[0]), str(test.index[-1])],
               "foundation_model_included": "foundation_model" in fc}
    (cfg.METRICS_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # fitted model objects (small files): SARIMA parameters and the final XGBoost model
    sar_fits["sarima"].params.rename("estimate").to_csv(cfg.MODEL_DIR / "sarima_parameters.csv")
    if hasattr(final_model, "save_model"):
        final_model.save_model(cfg.MODEL_DIR / "feature_model_xgboost.json")
    (cfg.MODEL_DIR / "feature_model_columns.json").write_text(json.dumps(final_cols, indent=2))

    if make_figures:
        groups = {"Benchmarks": ["seasonal_naive_daily", "seasonal_naive_weekly", "naive", "mean", "drift"],
                  "SARIMA / SARIMAX": ["sarima", "sarimax", "sarimax_conditional"],
                  "Feature-based model (XGBoost)": ["feature_model", "feature_model_conditional"],
                  "Foundation model (Chronos-2, zero-shot)": ["foundation_model", "foundation_model_calendar"]}
        groups = {k: v for k, v in groups.items() if any(m in fc for m in v)}
        P.save(P.plot_all_models_grid(fc, groups), "forecast_comparison.png")
        last = fc.loc[origins[-1]:]
        best_fm = "foundation_model_calendar" if "foundation_model_calendar" in fc else "foundation_model"
        main = [bench, "sarima", "feature_model", best_fm]
        P.save(P.plot_forecasts(last, main, history=y.loc[origins[-1] - pd.Timedelta(days=3): origins[-1] - pd.Timedelta(hours=1)],
                                intervals={"sarima": ("sarima_lower95", "sarima_upper95", "SARIMA 95% interval"),
                                           best_fm: (f"{best_fm}_q10", f"{best_fm}_q90", "Chronos-2 80% interval")},
                                title=f"Final 24-hour forecast ({origins[-1]:%d %b %Y}) with uncertainty"), "final_day_forecast.png")
        P.save(P.plot_metric_bars(table, bench), "model_comparison_mase.png")
        P.save(P.plot_error_by_hour(err_hour, main), "error_diagnostics.png")
        P.save(P.plot_acf_pacf(resid, lags=200, title="of SARIMA residuals"), "residual_acf.png")
        P.save(P.plot_importance(importance), "feature_importance.png")
        P.save(sar_fits["sarima"].plot_diagnostics(figsize=(12, 8), lags=48), "residual_diagnostics_sarima.png")

    print("\nModel comparison (test period, 336 h):")
    print(table.round(3).to_string(index=False))
    print(f"\nStrongest benchmark: {bench} | interval coverage: {coverage}")
    return {"forecasts": fc, "table": table, "dm": dm, "ablation": ablation, "importance": importance,
            "sarima_fits": sar_fits, "sarima_spec": sar_spec, "stage1": stage1, "stage2": stage2,
            "summary": summary, "future": future}
