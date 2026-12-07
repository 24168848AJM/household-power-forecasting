# data/

Not committed to GitHub (≈130 MB). Created automatically by the code:

* `raw/` – the UCI zip and `household_power_consumption.txt` (downloaded by `python scripts/download_data.py`)
* `interim/` – reserved for intermediate files
* `processed/` – `household_power_hourly.csv` (hourly, gap-filled) and `feature_table.csv` (`python scripts/make_features.py`)

`src/household_power/config.py` creates these folders on first import.
