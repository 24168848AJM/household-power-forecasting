"""Download the UCI dataset into data/raw/ and build data/processed/household_power_hourly.csv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import data as D  # noqa: E402

if __name__ == "__main__":
    df = D.make_hourly_dataset(save=True)
    print(f"Hourly dataset: {df.shape[0]} rows, {df.index[0]} to {df.index[-1]}")
