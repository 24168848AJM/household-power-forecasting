# Day-ahead Forecasting of Household Electricity Demand

**Module:** Data Analysis with AI. **Assignment 2:** Time Series Coding Case Study.
**Dataset:** [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
(one house in Sceaux, France, minute readings from Dec 2006 to Nov 2010).

> **Forecasting task.** Every midnight, forecast the household's **hourly `Global_active_power` (kW) for the next
> 24 hours**, using only information available at that moment. Evaluate on the **last 14 days**
> (12–25 Nov 2010): 14 rolling day-ahead forecasts, 336 test hours.

---

## 1. Repository structure

```
household-power-forecasting/
├── README.md                  ← this file
├── requirements.txt           ← pip dependencies
├── environment.yml            ← optional conda environment
├── data/
│   ├── raw/                   ← downloaded UCI zip + txt (NOT committed, see .gitignore)
│   ├── interim/
│   └── processed/             ← household_power_hourly.csv (rebuilt by the code)
├── notebooks/                 ← run these in order: the analysis, step by step
│   ├── 01_data_download_and_cleaning.ipynb   Part 1–2: download, missing values, hourly data, problem definition
│   ├── 02_exploratory_analysis.ipynb         Part 1: patterns, STL components, ACF/PACF, ADF/KPSS, differencing
│   ├── 03_benchmark_models.ipynb             Part 3: mean, naive, seasonal naive (daily/weekly), drift
│   ├── 04_sarimax_models.ipynb               Part 4–5: AIC grid search, residual checks, SARIMA/SARIMAX forecasts + CIs
│   ├── 05_feature_based_models.ipynb         Part 5–6: leakage-safe features, XGBoost, ablation, importance
│   ├── 06_foundation_model.ipynb             Part 7: Chronos-2 zero-shot (run in Colab with a GPU)
│   └── 07_model_comparison.ipynb             Part 8–9: all models vs strongest benchmark, DM tests, final plots
├── src/household_power/       ← reusable, tested functions (imported by notebooks and scripts)
│   ├── config.py              ← every setting in one place (paths, horizon, test days, grids)
│   ├── data.py                ← download, load, resample, fill gaps, train/test split
│   ├── features.py            ← calendar, lag and rolling features (all lags ≥ 24 h)
│   ├── evaluation.py          ← MAE, RMSE, MASE, bias, skill, Diebold–Mariano, coverage, ADF/KPSS
│   ├── plotting.py            ← all figures
│   ├── pipeline.py            ← runs everything end to end
│   └── models/
│       ├── benchmarks.py      ← the five simple benchmarks
│       ├── sarimax.py         ← grid search, SARIMA/SARIMAX fit, rolling forecasts
│       ├── feature_models.py  ← XGBoost, tuning, ablation, permutation importance
│       └── foundation.py      ← Chronos-2 wrapper with a cache
├── scripts/
│   ├── download_data.py       ← builds data/processed/household_power_hourly.csv
│   └── run_pipeline.py        ← one command: all models, metrics and figures
├── outputs/
│   ├── figures/               ← every plot used in the report
│   ├── forecasts/             ← all_forecasts.csv (+ Chronos cache)
│   └── metrics/               ← model_comparison.csv, DM tests, grid-search results, ablation …
└── tests/                     ← pytest unit tests (leakage, metrics, benchmarks, gap filling)
```

## 2. How to run

### Option A: Google Colab (easiest)
1. Open `https://colab.research.google.com` → **File → Open notebook → GitHub** → paste this repository's URL →
   pick a notebook.
2. In the first code cell, set `GITHUB_USER` to the account name that owns this repository. The cell clones the repository
   and installs `requirements.txt` automatically.
3. Run the notebooks **in order (01 → 07)**: *Runtime → Run all*. Notebook 01 downloads the data (~20 MB zip).
4. For notebook 06 (Chronos-2) choose *Runtime → Change runtime type → T4 GPU* first.

### Option B: on your own computer
```bash
git clone https://github.com/24168848AJM/household-power-forecasting.git
cd household-power-forecasting
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py        # download + build the hourly dataset (≈1 min)
python scripts/run_pipeline.py         # all models, metrics and figures (≈5 min with cached grid search)
pytest -q                              # unit tests
jupyter notebook notebooks/            # the step-by-step analysis
```
Options: `python scripts/run_pipeline.py --refit-grid` re-runs the full 147-model SARIMA grid search (≈25 min on 2
CPUs) instead of using the cached CSVs. `--no-foundation` skips Chronos-2.

If the UCI site is unavailable, download the zip manually and put it at
`data/raw/individual_household_electric_power_consumption.zip`.

## 3. Method summary

| Step | What is done | Where |
|---|---|---|
| Data preparation | Minute data → hourly means. 1.25% of minutes missing (`?`). Gaps ≤ 3 h interpolated in time; longer outages (up to 119 h) filled with the value one week earlier. A `was_missing` flag is kept. The test period has no filled hours. | `data.py`, NB 01 |
| Stationarity | STL decomposition; ACF/PACF; ADF + KPSS on the level, ∇, ∇₂₄, ∇₁₆₈ | `evaluation.py`, NB 02 |
| Split | Train up to 11 Nov 2010; validation = 14 days before the test period (for tuning only); test = last 14 days | `data.py` |
| Evaluation design | 14 rolling midnight origins × 24 h; every model only sees data before its origin | `pipeline.py` |
| Benchmarks | mean, naive, seasonal naive (24 h and 168 h), drift | `benchmarks.py`, NB 03 |
| SARIMA | AIC grid p, q ∈ 0..6, d ∈ 0..2 (147 models) with seasonal (1,1,1)₂₄, then seasonal P, Q ∈ 0..2, D ∈ 0..1. Lowest AIC among converged fits. Residual ACF, Q–Q, Ljung–Box. 95% intervals | `sarimax.py`, NB 04 |
| SARIMAX | (a) calendar regressors known in advance (weekend + weekly Fourier); (b) *conditional*: realised same-hour reactive power, voltage, intensity | `sarimax.py`, NB 04 |
| Feature model | XGBoost on calendar, lag (≥ 24 h), rolling, lagged electrical features; tuned on validation; ablation + permutation importance | `features.py`, `feature_models.py`, NB 05 |
| Foundation model | Chronos-2 zero-shot, 2,048 h context, target-only and with calendar covariates, 10/50/90% quantiles | `foundation.py`, NB 06 |
| Comparison | MAE, RMSE, MASE (m = 24), bias, skill vs strongest benchmark, Diebold–Mariano test, interval coverage, error by hour | `evaluation.py`, NB 07 |

### Leakage and "realistic" vs "conditional" forecasts
At midnight, none of tomorrow's measurements exist. So every lag/rolling feature is shifted by **≥ 24 h**
(tested in `tests/test_features.py`). The exogenous electrical variables are used in two ways:
* **Realistic**: only their past (lagged ≥ 24 h) values, or calendar variables, which are known in advance.
* **Conditional** (`*_conditional` models): their **realised same-hour** values. Because active power ≈
  voltage × current × power factor, this gives almost perfect "forecasts". These are reported separately and
  **never** counted as a genuine forecast.

## 4. Results (test period 12–25 Nov 2010, 336 hours)

Strongest benchmark: **weekly seasonal naive**. Skill = % reduction in MASE vs that benchmark. DM p = Diebold–Mariano
test p-value vs that benchmark (absolute errors).

| Model | Type | MAE (kW) | RMSE (kW) | MASE | Skill | DM p |
|---|---|---|---|---|---|---|
| **SARIMA(3,0,5)(0,1,2)₂₄** | genuine forecast | **0.438** | 0.640 | **0.684** | **+23.7%** | 0.049 |
| SARIMAX + calendar | genuine forecast | 0.449 | 0.655 | 0.702 | +21.7% | 0.063 |
| XGBoost (time + lags + rolling) | genuine forecast | 0.468 | **0.633** | 0.731 | +18.5% | 0.071 |
| **Chronos-2 + calendar covariates** | genuine forecast | **0.401** | **0.604** | **0.627** | **+30.1%** | 0.009 |
| Chronos-2 zero-shot (target only) | genuine forecast | 0.402 | 0.609 | 0.630 | +29.8% | 0.010 |
| Seasonal naive, weekly | benchmark | 0.573 | 0.832 | 0.897 | 0 | – |
| Seasonal naive, daily | benchmark | 0.585 | 0.906 | 0.915 | −2.0% | 0.908 |
| Mean | benchmark | 0.678 | 0.838 | 1.061 | −18.3% | 0.123 |
| Naive | benchmark | 0.809 | 1.094 | 1.266 | −41.1% | 0.001 |
| Drift | benchmark | 0.810 | 1.095 | 1.266 | −41.2% | 0.001 |
| SARIMAX conditional | *conditional (not a forecast)* | 0.016 | 0.028 | 0.025 | +97.2% | <0.001 |
| XGBoost conditional | *conditional (not a forecast)* | 0.016 | 0.044 | 0.025 | +97.2% | <0.001 |

SARIMA 95% interval coverage on the test period: 95.8%.

Full table: `outputs/metrics/model_comparison.csv`. Significance tests:
`outputs/metrics/diebold_mariano_vs_strongest_benchmark.csv`. Main figure: `outputs/figures/forecast_comparison.png`.

## 5. Reproducibility
* All settings are in `src/household_power/config.py`. `RANDOM_STATE = 0`.
* Expensive steps are cached in `outputs/`: the SARIMA grid search (`sarima_grid_stage*.csv`) and the Chronos-2
  forecasts (`foundation_chronos2_cache.csv`). Delete them, or use `--refit-grid`, to recompute.
* Raw and processed data are not committed (size). `scripts/download_data.py` recreates them exactly.

## 6. Use of AI tools
State here, honestly and in your own words, which AI tools you used and for what, as required by the module's
AI-use policy.

## 7. Data licence and citation
Hebrail, G. and Berard, A. (2006). *Individual Household Electric Power Consumption* [Dataset]. UCI Machine
Learning Repository. https://doi.org/10.24432/C58K54 (CC BY 4.0).
