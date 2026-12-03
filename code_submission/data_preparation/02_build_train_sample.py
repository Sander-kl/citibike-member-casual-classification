# %%
"""
Step 02 - Build the 2024 training sample.

For every 2024 month found in Raw_data/, this script:
  1. combines that month's split CSV files (_1.csv, _2.csv, ...);
  2. draws a random 15% sample from that month (SAMPLE_FRAC);
  3. concatenates the monthly samples into one training file.
Sampling per month keeps the seasonal pattern of the full year.

Input:   Raw_data/2024*-citibike-tripdata*.csv   (from step 01)
Output:  Combined_data/train_2024_sample.parquet
Run:     python data_preparation/02_build_train_sample.py   (from the repo root)
"""
import pandas as pd
from pathlib import Path
import re

# %%
# --- config ---
RAW_DIR = Path("Raw_data")
OUT_DIR = Path("Combined_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

YEAR_PREFIX = "2024"
SAMPLE_FRAC = 0.15       # 15% per month, about 6.6M of the ~44.3M trips in 2024
RANDOM_STATE = 42        # fixed seed for reproducibility

# station ID columns contain a mix of string IDs and missing values;
# reading them as pandas' nullable "string" dtype avoids mixed-type
# issues that break Parquet saving later
ID_DTYPES = {
    "start_station_id": "string",
    "end_station_id": "string",
}

OUT_PATH = OUT_DIR / f"train_{YEAR_PREFIX}_sample.parquet"

# %%
# --- discover all months present for this year ---
all_csvs = list(RAW_DIR.glob(f"{YEAR_PREFIX}*-citibike-tripdata*.csv"))

if not all_csvs:
    raise FileNotFoundError(
        f"No files found matching '{YEAR_PREFIX}*-citibike-tripdata*.csv' in {RAW_DIR}. "
        "Check that your raw CSVs are in that folder."
    )

# extract the YYYYMM month code from each filename
month_pattern = re.compile(rf"({YEAR_PREFIX}\d\d)-citibike-tripdata")
months_found = sorted(set(
    month_pattern.search(f.name).group(1)
    for f in all_csvs
    if month_pattern.search(f.name)
))

print(f"Found {len(months_found)} months for {YEAR_PREFIX}: {months_found}")

# %%
# --- combine + sample each month ---
monthly_samples = []
report_rows = []

for month in months_found:
    month_files = sorted(RAW_DIR.glob(f"{month}-citibike-tripdata*.csv"))
    month_df = pd.concat(
        (pd.read_csv(f, dtype=ID_DTYPES) for f in month_files), ignore_index=True
    )

    sample_df = month_df.sample(frac=SAMPLE_FRAC, random_state=RANDOM_STATE)

    monthly_samples.append(sample_df)
    report_rows.append({
        "month": month,
        "total_trips": len(month_df),
        "sampled_trips": len(sample_df),
    })

    print(f"{month}: {len(month_df):,} total -> {len(sample_df):,} sampled")

# %%
# --- report ---
report_df = pd.DataFrame(report_rows)
print("\nPer-month summary:")
print(report_df.to_string(index=False))
print(f"\nTotal sampled trips across all months: {report_df['sampled_trips'].sum():,}")

# %%
# --- concatenate and save ---
train_df = pd.concat(monthly_samples, ignore_index=True)
print(f"\nFinal combined training set shape: {train_df.shape}")
print(train_df["member_casual"].value_counts())

train_df.to_parquet(OUT_PATH, index=False)
print(f"\nSaved training sample to: {OUT_PATH}")