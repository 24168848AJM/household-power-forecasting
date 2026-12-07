"""
Build the leakage-safe feature table used by the feature-based model and save it to data/processed/.

    python scripts/make_features.py

Every lag and rolling feature is shifted by at least 24 hours (see src/household_power/features.py), so all of
them are known at the midnight forecast origin. The `*_now` columns are realised same-hour electrical values:
they are kept only for the conditional comparison and are NOT known at the origin.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as cfg  # noqa: E402
from household_power import data as D  # noqa: E402
from household_power import features as F  # noqa: E402

if __name__ == "__main__":
    table = F.make_feature_table(D.load_hourly_dataset())
    out = cfg.PROCESSED_DIR / "feature_table.csv"
    table.to_csv(out)
    print(f"Feature table: {table.shape[0]} rows x {table.shape[1]} columns -> {out}")
    for group, cols in F.feature_groups(table.columns).items():
        print(f"  {group:12s} ({len(cols):2d}): {', '.join(cols)}")
