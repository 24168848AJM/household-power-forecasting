# Household Power Consumption Forecasting

A reproducible time-series forecasting pipeline for **day-ahead household electricity demand**, comparing simple
benchmarks, SARIMA/SARIMAX, a feature-based machine-learning model (XGBoost) and a time-series foundation model
(Chronos-2).

**Module:** Data Analysis with AI. **Assignment 2:** Time Series Coding Case Study.
**Run it in Colab:** open any notebook from `notebooks/` via *File → Open notebook → GitHub* (instructions below).

## Project aim

Forecast short-term household electricity demand and test whether more complex models improve on simple
benchmark methods. The analysis answers the six questions of the brief:

1. Which benchmark model is strongest, and what does this reveal about household electricity demand?
2. Does SARIMAX improve on the strongest benchmark?
3. Does the feature-based model improve when lag, rolling, time and measured electrical variables are added?
4. Does the foundation model outperform the simpler models?
5. Which covariates would genuinely be known at the forecast origin?
6. Which model would be most suitable for practical household power forecasting, and why?

## Dataset

[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
(Hébrail & Bérard, 2006): one house in Sceaux, France, **one measurement per minute** from 16 Dec 2006 to
26 Nov 2010 (2,075,259 rows).

| Variable | Meaning |
|---|---|
| `Date`, `Time` | timestamp (parsed into one `DatetimeIndex`) |
| **`Global_active_power`** | **target**: household active power (kW) |
| `Global_reactive_power` | reactive power (kW) |
| `Voltage` | voltage (V) |
| `Global_intensity` | current (A) |
| `Sub_metering_1/2/3` | energy of kitchen, laundry and water-heater/AC circuits (Wh); **not used** as covariates, because they are components of the target |

All calendar timestamps are present, but 1.25% of the minutes have missing measurements (`?`), including
outages of up to 5 days.

## Forecasting task

| Item | Choice |
|---|---|
| Target | `Global_active_power`, **hourly mean** (kW) |
| Horizon | **24 hours** (`horizon = 24`) |
| Forecast origins | **every midnight** of the test period: a day-ahead forecast made with data up to 23:00 the day before |
| Test period | **last 14 complete days**, 12–25 Nov 2010 (the brief, Part 6): 14 origins × 24 h = **336 test hours** |
| Validation period | the 14 days before the test period, used for **all** model selection (never the test set) |
| Training period | 17 Dec 2006 – 11 Nov 2010 (34,224 hours) |
| Metrics | MAE, RMSE, MASE, Bias, skill vs the strongest benchmark, Diebold–Mariano test, interval coverage |

The README template suggests 28 test days. This project uses the **14 days required by the assignment brief**.
Using 14 rolling origins instead of a single 24-hour forecast makes the comparison far less dependent on one day.

## Models

| Class | Models | Code |
|---|---|---|
| Benchmarks | mean, naive, daily seasonal naive (lag 24), weekly seasonal naive (lag 168), drift | `models/benchmarks.py`, NB 03 |
| SARIMA/SARIMAX | AIC grid over **p, q ∈ 0..6, d ∈ 0..2** (147 models) with seasonal (1,1,1)₂₄, then seasonal P, Q ∈ 0..2, D ∈ 0..1. Selected: **SARIMA(3,0,5)(0,1,2)₂₄**, the lowest AIC among fits that converged. Variants: target only (`sarima`), + calendar regressors (`sarimax`), + realised electrical variables (`sarimax_conditional`). 95% confidence intervals. | `models/sarimax.py`, NB 04 |
| Feature-based | **XGBoost** direct day-ahead model. Feature groups added one at a time (ablation); hyperparameters and feature set chosen on validation; permutation importance | `features.py`, `models/feature_models.py`, NB 05 |
| Foundation model | **Chronos-2** (`amazon/chronos-2`), **zero-shot** (no training or fine-tuning), 2,048-hour context. Two variants: **target-only** (`foundation_model`) and **with calendar covariates** known in advance (`foundation_model_calendar`). Quantiles 10/50/90%. | `models/foundation.py`, NB 06 |

**How the foundation model is used:** it sees only past demand (and, in the calendar variant, hour/weekday
features for the past and the next 24 hours). It never sees future electrical measurements. Chronos-2 needs
`chronos-forecasting` and preferably a GPU, so it was run in Colab (T4 GPU). Its forecasts are cached in
`outputs/forecasts/foundation_chronos2_cache.csv`, so the rest of the pipeline reproduces every number without a GPU.

## Feature sources

* **Original measured variables:** `Global_active_power` (target), `Global_reactive_power`, `Voltage`, `Global_intensity`.
* **Time-based features** (known in advance): `hour`, `dayofweek`, `month`, `is_weekend`, and sin/cos encodings of hour, weekday and month.
* **Lag and rolling features** of the target: `lag_24`, `lag_48`, `lag_72`, `lag_168`, `lag_336`, 24 h and 168 h rolling mean/std, and the same-hour mean of the previous 4 weeks.
* **Lagged electrical features:** reactive power, voltage and intensity lagged 24 h and 168 h, plus their 24 h rolling mean.

**Why there is no `lag_1`:** the template's `lag_1` and `.shift(1)` are safe for a *one-hour-ahead* forecast.
For a forecast made at midnight for the whole next day, the value one hour before 15:00 tomorrow is not yet
known. Every lag and rolling feature is therefore shifted by **at least 24 hours**. This is tested in
`tests/test_features.py`.

## Repository structure

```text
household-power-forecasting/
├── README.md
├── requirements.txt
├── environment.yml
├── .gitignore
├── data/
│   ├── raw/                 ← UCI zip + txt (downloaded automatically, not committed)
│   ├── interim/
│   └── processed/           ← household_power_hourly.csv, feature_table.csv (rebuilt by the code)
├── notebooks/               ← the analysis, step by step (run in order)
│   ├── 01_data_download_and_cleaning.ipynb   Parts 1–2: download, missing values, resampling, problem definition
│   ├── 02_exploratory_analysis.ipynb         Part 1: patterns, STL components, ACF/PACF, ADF/KPSS, differencing
│   ├── 03_benchmark_models.ipynb             Part 3: the five benchmarks
│   ├── 04_sarimax_models.ipynb               Parts 4–5: AIC grid, residual checks, forecasts with 95% CIs, SARIMAX
│   ├── 05_feature_based_models.ipynb         Parts 5–6: leakage-safe features, XGBoost, ablation, importance
│   ├── 06_foundation_model.ipynb             Part 7: Chronos-2 zero-shot (Colab, GPU)
│   └── 07_model_comparison.ipynb             Parts 8–9: all models vs the strongest benchmark
├── src/household_power/     ← reusable, tested code imported by notebooks and scripts
│   ├── __init__.py
│   ├── config.py            ← every setting in one place (paths, horizon, test days, grids, seeds)
│   ├── pipeline.py          ← the end-to-end pipeline (steps 1–12 below)
│   ├── data.py              ← download, parse, missing values, hourly resampling, gap filling, split
│   ├── features.py          ← time, lag, rolling and electrical features (all lags ≥ 24 h)
│   ├── evaluation.py        ← MAE, RMSE, MASE, Bias, skill, Diebold–Mariano, coverage, Ljung–Box, ADF/KPSS
│   ├── plotting.py          ← all figures
│   └── models/
│       ├── __init__.py
│       ├── benchmarks.py
│       ├── sarimax.py
│       ├── feature_models.py
│       └── foundation.py
├── scripts/
│   ├── download_data.py     ← download + build the hourly dataset
│   ├── make_features.py     ← build and save the feature table
│   ├── run_pipeline.py      ← main entry point: all models, metrics and figures
│   └── evaluate_models.py   ← re-score saved forecasts without refitting
├── outputs/
│   ├── figures/             ← every figure used in the report
│   ├── forecasts/           ← all_forecasts.csv, Chronos-2 cache, SARIMA forecast beyond the data
│   ├── metrics/             ← model_comparison.csv, DM tests, AIC grids, ablation, importance, ...
│   └── model_objects/       ← SARIMA parameters, final XGBoost model (JSON) and its feature list
└── tests/
    ├── test_features.py     ← no lag/rolling/electrical feature uses future values
    ├── test_evaluation.py   ← MASE = 0 for a perfect forecast, metric values, coverage, model selection
    ├── test_benchmarks.py   ← forecast lengths match the test period, benchmarks use only past data
    └── test_data.py         ← gap filling, processed dataset has no missing target values
```

## Installation

```bash
git clone https://github.com/24168848AJM/household-power-forecasting.git
cd household-power-forecasting
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For the foundation model, also install `pip install "chronos-forecasting>=2.3"` (this pulls in `torch`). It is
optional, because the Chronos-2 forecasts are cached.

**In Google Colab:** *File → Open notebook → GitHub* → `24168848AJM/household-power-forecasting` → open a
notebook → *Runtime → Run all*. The first cell clones this repository and installs `requirements.txt`
automatically. For notebook 06, first choose *Runtime → Change runtime type → T4 GPU*.

## Running the pipeline

```bash
python scripts/download_data.py      # download the data and build the hourly dataset (~1 min)
python scripts/make_features.py      # optional: save the feature table
python scripts/run_pipeline.py       # all models, metrics and figures (~10 min on 2 CPUs)
python scripts/evaluate_models.py    # optional: re-score the saved forecasts
pytest                               # unit tests
```

`run_pipeline.py --refit-grid` re-runs the full 147-model SARIMA grid search (about 25 min on 2 CPUs) instead
of loading the cached results in `outputs/metrics/sarima_grid_stage*.csv`. `--no-foundation` skips Chronos-2.

| Pipeline step | Where |
|---|---|
| 1. Download or load the dataset | `data.download_data`, `data.load_raw_minute_data` |
| 2. Parse the timestamp from `Date` and `Time` | `data.load_raw_minute_data` |
| 3. Handle missing values: gaps ≤ 3 h interpolated; longer outages filled with the same hour one week earlier; `was_missing` flag kept | `data.fill_gaps` |
| 4. Resample one-minute data to hourly averages | `data.make_hourly_dataset` |
| 5. Create time, lag, rolling and measured-variable features | `features.make_feature_table` |
| 6. Split into train / validation / test | `data.train_test_split_by_days`, `feature_models.split_periods` |
| 7. Fit benchmark models | `models/benchmarks.py` |
| 8. Fit SARIMA/SARIMAX | `models/sarimax.py` |
| 9. Fit the feature-based model | `models/feature_models.py` |
| 10. Call the foundation model | `models/foundation.py` |
| 11. Evaluate all forecasts | `evaluation.py` |
| 12. Save forecasts, metrics and plots | `pipeline.run_pipeline` → `outputs/` |

## Outputs

| File | Content |
|---|---|
| `outputs/forecasts/all_forecasts.csv` | `actual`, `mean`, `naive`, `seasonal_naive_daily`, `seasonal_naive_weekly`, `drift`, `sarima`, `sarimax`, `sarimax_conditional`, `feature_model`, `feature_model_conditional`, `foundation_model`, `foundation_model_calendar`, plus interval columns |
| `outputs/forecasts/sarima_future_24h_after_data_end.csv` | SARIMA forecast for the 24 hours after the last observation |
| `outputs/metrics/model_comparison.csv` | `model`, `MAE`, `RMSE`, `MASE`, `Bias`, forecast type, skill vs the strongest benchmark |
| `outputs/metrics/diebold_mariano_vs_strongest_benchmark.csv` | DM statistic and p-value for every model |
| `outputs/metrics/sarima_grid_stage1.csv`, `sarima_grid_stage2_seasonal.csv` | AIC/BIC of every SARIMA candidate |
| `outputs/metrics/stationarity_tests.csv` | ADF and KPSS on the level and differenced series |
| `outputs/metrics/feature_ablation.csv`, `feature_importance.csv` | feature-group ablation and permutation importance |
| `outputs/metrics/error_by_hour.csv`, `sarima_residual_ljung_box.csv`, `run_summary.json` | error diagnostics, residual tests, interval coverage |
| `outputs/figures/forecast_comparison.png` | all model forecasts over the 14 test days |
| `outputs/figures/final_day_forecast.png` | the final test day with SARIMA 95% and Chronos-2 80% intervals |
| `outputs/figures/error_diagnostics.png`, `model_comparison_mase.png` | MAE by hour of day; ranking of all models |
| `outputs/figures/residual_acf.png`, `residual_diagnostics_sarima.png` | SARIMA residual ACF/PACF, histogram, Q–Q plot |
| `outputs/figures/feature_importance.png`, `feature_ablation.png` | feature-based model diagnostics |
| `outputs/figures/eda_*.png`, `sarima_*.png`, ... | EDA and per-model figures from the notebooks |

## Evaluation metrics

All models are evaluated on the **same 336 test hours**. MASE uses the in-sample MAE of the same-hour-yesterday
forecast as its scale (m = 24). Skill = 1 − MAE_model / MAE_benchmark, against the **strongest benchmark**
(lowest MASE). The Diebold–Mariano test (Harvey et al. small-sample correction, HAC variance for the 24-step
horizon) checks whether each model's improvement over that benchmark is statistically significant.

## Results (test period 12–25 Nov 2010, 336 hours)

The strongest benchmark is **weekly seasonal naive**.

| Model | Type | MAE (kW) | RMSE (kW) | MASE | Bias (kW) | Skill | DM p |
|---|---|---|---|---|---|---|---|
| **Chronos-2 + calendar covariates** | genuine forecast | **0.401** | **0.604** | **0.627** | −0.051 | **+30.1%** | 0.009 |
| Chronos-2 (target only) | genuine forecast | 0.402 | 0.609 | 0.630 | −0.063 | +29.8% | 0.010 |
| SARIMA(3,0,5)(0,1,2)₂₄ | genuine forecast | 0.438 | 0.640 | 0.684 | −0.004 | +23.7% | 0.049 |
| SARIMAX + calendar | genuine forecast | 0.449 | 0.655 | 0.702 | −0.009 | +21.8% | 0.063 |
| XGBoost (time + lags + rolling) | genuine forecast | 0.465 | 0.638 | 0.728 | +0.140 | +18.8% | 0.060 |
| Seasonal naive, weekly | benchmark | 0.573 | 0.832 | 0.897 | +0.063 | 0 | – |
| Seasonal naive, daily | benchmark | 0.585 | 0.906 | 0.915 | +0.017 | −2.0% | 0.908 |
| Mean | benchmark | 0.678 | 0.838 | 1.061 | −0.097 | −18.3% | 0.123 |
| Naive | benchmark | 0.809 | 1.094 | 1.266 | −0.627 | −41.1% | 0.001 |
| Drift | benchmark | 0.810 | 1.095 | 1.266 | −0.628 | −41.2% | 0.001 |
| SARIMAX conditional | *conditional (not a forecast)* | 0.016 | 0.028 | 0.025 | +0.002 | +97.2% | <0.001 |
| XGBoost conditional | *conditional (not a forecast)* | 0.017 | 0.046 | 0.026 | −0.001 | +97.1% | <0.001 |

Interval coverage on the test period: SARIMA 95% interval **95.8%**; Chronos-2 80% interval **72.0%**
(target only) and **74.4%** (calendar).

## Data leakage

How each kind of leakage listed in the template is avoided:

| Risk | How it is handled |
|---|---|
| Future target values in lag or rolling features | every lag/rolling feature is shifted ≥ 24 h; `tests/test_features.py` checks it |
| Rolling features without shifting first | rolling windows are computed on `y.shift(24)` |
| Scaling the full dataset before the split | no scaling is used (tree models and SARIMA do not need it) |
| Future covariates without discussing realism | realised same-hour electrical variables are used **only** in the `*_conditional` models, which are labelled and reported separately as **conditional forecasts** |
| Choosing the final model on the test set | SARIMA orders by AIC on training data; XGBoost settings and feature set on the validation period; the test set is used once, for reporting |

**Known at the forecast origin:** calendar variables (hour, weekday, weekend, month) and all past measurements.
**Not known:** future `Global_reactive_power`, `Voltage` and `Global_intensity`. Active power ≈ voltage ×
current × power factor, so their realised values make the "forecast" almost exact (MAE 0.016 kW). That is a
conditional forecast, not a real one.

## Tests

```bash
pytest
```
13 tests check that forecast lengths match the test period, that benchmarks use only past data, that MASE is
zero for a perfect forecast, that no lag, rolling or electrical feature uses future values, that gap filling
leaves no missing values, that the processed dataset has no missing target values, and that only converged
SARIMA fits are selected.

## Good practice and reproducibility

* Reusable code lives in `src/`; notebooks only call it and explain the results; scripts are small entry points.
* All settings are in `src/household_power/config.py`. Random seed `RANDOM_STATE = 0`.
* Raw and processed data are not committed. `scripts/download_data.py` recreates them from the UCI URL.
* Expensive steps are cached in `outputs/`: the SARIMA grid search and the Chronos-2 forecasts.
* Every advanced model is compared with the strongest benchmark, and every covariate is labelled as known or not known at the origin.
* Tested with Python 3.12/3.13, numpy 2.5, pandas 3.0, statsmodels 0.15, scikit-learn 1.9, xgboost 3.4 (and in
  Google Colab). XGBoost results can differ in the third decimal place across library versions or hardware.

## Use of AI tools

AI assistance (Anthropic's Claude) was used to help develop, test and debug the code, in line with the module's
AI-use policy.

## Data licence and citation

Hébrail, G. and Bérard, A. (2006). *Individual Household Electric Power Consumption* [Dataset]. UCI Machine
Learning Repository. https://doi.org/10.24432/C58K54 (CC BY 4.0).
