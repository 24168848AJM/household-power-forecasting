"""
Run the full forecasting pipeline from the command line:

    python scripts/run_pipeline.py                 # normal run (uses cached SARIMA grid / Chronos forecasts)
    python scripts/run_pipeline.py --refit-grid    # redo the 147-model SARIMA grid search (~10-30 min)
    python scripts/run_pipeline.py --no-foundation # skip Chronos-2 entirely

Outputs: outputs/forecasts/all_forecasts.csv, outputs/metrics/model_comparison.csv, outputs/figures/*.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power.pipeline import run_pipeline  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Household power forecasting pipeline")
    parser.add_argument("--refit-grid", action="store_true", help="re-run the SARIMA grid search")
    parser.add_argument("--no-foundation", action="store_true", help="skip the Chronos-2 foundation model")
    args = parser.parse_args()
    run_pipeline(refit_grid=args.refit_grid, run_foundation=not args.no_foundation)
