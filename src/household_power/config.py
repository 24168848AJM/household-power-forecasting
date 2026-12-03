"""
Central configuration for the household power forecasting project.

Every path, constant and modelling setting lives here, so that notebooks, scripts and tests all use
exactly the same values, and a change made once applies everywhere.
"""
from pathlib import Path

# ── Reproducibility ─────────────────────────────────────────────────────────────────────────────
RANDOM_STATE = 0

# ── Paths (relative to the repository root, so the project runs from any fresh clone) ───────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "model_objects"

for _p in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, FORECAST_DIR, METRICS_DIR, FIGURE_DIR, MODEL_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ── Data source (UCI ML Repository, dataset 235) ─────────────────────────────────────────────────
DATA_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
ZIP_PATH = RAW_DIR / "individual_household_electric_power_consumption.zip"
TXT_PATH = RAW_DIR / "household_power_consumption.txt"
PROCESSED_PATH = PROCESSED_DIR / "household_power_hourly.csv"

# ── Variables ───────────────────────────────────────────────────────────────────────────────────
TARGET = "Global_active_power"                        # kW, hourly mean
ELECTRICAL_VARS = ["Global_reactive_power", "Voltage", "Global_intensity"]
SUBMETER_VARS = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]

# ── Gap filling (hourly data) ───────────────────────────────────────────────────────────────────
MAX_INTERPOLATE_HOURS = 3      # gaps up to 3 h: linear interpolation in time
# longer gaps (the data contain outages of up to 5 days): copy the same hour from the previous week

# ── Forecasting design ──────────────────────────────────────────────────────────────────────────
DAILY_PERIOD = 24              # hourly data: daily seasonality
WEEKLY_PERIOD = 168            # hourly data: weekly seasonality
HORIZON = 24                   # forecast the next 24 hours from each forecast origin
TEST_DAYS = 14                 # test period = last 14 complete days → 14 rolling day-ahead origins
VALIDATION_DAYS = 14           # model selection uses the 14 days *before* the test period, never the test set

# ── SARIMA grid search (brief: p = 0..6, d = 0..2, q = 0..6) ────────────────────────────────────
SARIMA_P = range(0, 7)
SARIMA_D = range(0, 3)
SARIMA_Q = range(0, 7)
SARIMA_SEASONAL_STAGE1 = (1, 1, 1, DAILY_PERIOD)       # fixed seasonal part while searching (p, d, q)
SARIMA_SEASONAL_GRID = {"P": [0, 1, 2], "D": [0, 1], "Q": [0, 1, 2]}   # stage 2: seasonal search
SARIMA_GRID_WEEKS = 4          # grid search on the last 4 weeks of training data (keeps 147 fits tractable)
SARIMA_FIT_WEEKS = 6           # final SARIMA(X) fitted on the last 6 weeks (starts after the 25–28 Sep 2010 outage)
SARIMA_MAXITER = 50
SARIMA_N_JOBS = -1             # parallel fits (all CPU cores)

# ── Foundation model (Chronos-2) ────────────────────────────────────────────────────────────────
CHRONOS_MODEL = "amazon/chronos-2"
CHRONOS_CONTEXT_HOURS = 2048   # ~12 weeks of history given to the model at each origin
CHRONOS_QUANTILES = [0.1, 0.5, 0.9]
