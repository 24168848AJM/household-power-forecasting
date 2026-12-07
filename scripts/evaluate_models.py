"""
Re-evaluate saved forecasts without refitting any model.

    python scripts/evaluate_models.py

Reads outputs/forecasts/all_forecasts.csv (written by scripts/run_pipeline.py) and prints MAE, RMSE, MASE and Bias
for every model, the skill against the strongest benchmark, and Diebold-Mariano tests against that benchmark.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as cfg  # noqa: E402
from household_power import data as D  # noqa: E402
from household_power import evaluation as E  # noqa: E402
from household_power.models.benchmarks import BENCHMARKS  # noqa: E402

if __name__ == "__main__":
    path = cfg.FORECAST_DIR / "all_forecasts.csv"
    if not path.exists():
        sys.exit("No forecasts found: run  python scripts/run_pipeline.py  first.")
    fc = pd.read_csv(path, index_col=0, parse_dates=True)
    train, _ = D.train_test_split_by_days(D.load_hourly_dataset())

    point = [c for c in fc.columns if not c.endswith(("_lower95", "_upper95", "_q10", "_q90"))]
    table = E.comparison_table(fc[point], train[cfg.TARGET])
    bench = table[table["model"].isin(BENCHMARKS)].iloc[0]["model"]
    table = table.join(E.skill_vs_benchmark(table, bench), on="model")
    dm = {m: E.diebold_mariano(fc["actual"], fc[m], fc[bench])["p_value"] for m in table["model"] if m != bench}
    table["DM_p_vs_benchmark"] = table["model"].map(dm)

    print(f"Strongest benchmark: {bench}\n")
    print(table.round(3).to_string(index=False))
