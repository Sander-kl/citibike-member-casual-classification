# %%
"""
Step 08 - Build the 2025 test set with all features.

Builds the held-out 2025 test set and applies exactly the rules and
reference tables fixed on the 2024 training data, so nothing is learned
from the test data:
  Part A  a random 1% sample per 2025 month (same method as step 02);
  Part B  same duration rule, scope rules and features as steps 03 and 07;
          station density, ACS and subway distance are looked up from the
          2024 station tables, not recomputed on 2025 data;
  Part C  2025 hourly weather (same cleaning as step 04) and the final join.
The modelling scripts later cut the test period at TEST_END
(modeling/config.py).

The 2025 NOAA file must be downloaded by hand, like in step 04, and saved
as External_data/NOAA_2025.csv.

Input:   Raw_data/2025*-citibike-tripdata*.csv             (step 01)
         Combined_data/train_2024_cleaned.parquet           (step 03)
         External_data/stations_with_acs.parquet            (step 05)
         External_data/stations_with_subway_distance.parquet (step 06)
         External_data/out_of_scope_stations.csv            (step 06)
         External_data/NOAA_2025.csv
Output:  Combined_data/test_2025_sample.parquet
         Combined_data/test_2025_cleaned.parquet
         External_data/weather_2025_hourly.parquet
         Combined_data/test_2025_full_features.parquet
Run:     python data_preparation/08_build_test_set.py   (from the repo root)
"""
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
import re

# %%
# ============================================================
# PART A: 1% SAMPLE PER 2025 MONTH
# ============================================================
# --- config ---
RAW_DIR = Path("Raw_data")
OUT_DIR = Path("Combined_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

YEAR_PREFIX = "2025"
SAMPLE_FRAC = 0.01       # 1% per month
RANDOM_STATE = 42        # same seed as training, for consistency

# read station IDs as strings to avoid mixed types when saving to Parquet
# (same as step 02)
ID_DTYPES = {
    "start_station_id": "string",
    "end_station_id": "string",
}

OUT_PATH = OUT_DIR / f"test_{YEAR_PREFIX}_sample.parquet"

# %%
# --- discover all months present for this year ---
all_csvs = list(RAW_DIR.glob(f"{YEAR_PREFIX}*-citibike-tripdata*.csv"))

if not all_csvs:
    raise FileNotFoundError(
        f"No files found matching '{YEAR_PREFIX}*-citibike-tripdata*.csv' in {RAW_DIR}. "
        "Download and extract the 2025 monthly files first (step 01)."
    )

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
test_df = pd.concat(monthly_samples, ignore_index=True)
print(f"\nFinal combined test set shape: {test_df.shape}")
print(test_df["member_casual"].value_counts())

test_df.to_parquet(OUT_PATH, index=False)
print(f"\nSaved test sample to: {OUT_PATH}")

# %%
# ============================================================
# PART B: CLEAN AND BUILD FEATURES (rules fixed on 2024 data)
# ============================================================
# station reference tables built on the 2024 training data
stations_acs = pd.read_parquet("External_data/stations_with_acs.parquet")
stations_subway = pd.read_parquet("External_data/stations_with_subway_distance.parquet")
out_of_scope = pd.read_csv("External_data/out_of_scope_stations.csv")
out_of_scope_ids = set(out_of_scope["station_id"])

# %%
# datetime parsing and duration
test_df["started_at"] = pd.to_datetime(test_df["started_at"])
test_df["ended_at"] = pd.to_datetime(test_df["ended_at"])
test_df["duration_min"] = (test_df["ended_at"] - test_df["started_at"]).dt.total_seconds() / 60


# %%
# duration rule from step 03: keep 0 < duration <= 360 min
before = len(test_df)
test_df = test_df[(test_df["duration_min"] > 0) & (test_df["duration_min"] <= 360)]
after = len(test_df)
print(f"Duration rule: dropped {before - after:,} rows ({(before - after) / before * 100:.3f}%)")


# %%
# scope rules from step 07: drop trips before the year start and trips
# touching an out-of-scope station
before = len(test_df)
test_df = test_df[test_df["started_at"] >= "2025-01-01"]
after = len(test_df)
print(f"Pre-2025 stragglers: dropped {before - after:,} rows")

before = len(test_df)
test_df = test_df[
    ~test_df["start_station_id"].isin(out_of_scope_ids)
    & ~test_df["end_station_id"].isin(out_of_scope_ids)
]
after = len(test_df)
print(f"Out-of-scope stations: dropped {before - after:,} rows")


# %%
# temporal features (same as step 03; named hour_of_day directly, which is
# the name the training data gets after the merge in step 07)
test_df["hour_of_day"] = test_df["started_at"].dt.hour
test_df["day_of_week"] = test_df["started_at"].dt.day_name()
test_df["is_weekend"] = test_df["started_at"].dt.dayofweek >= 5
test_df["month"] = test_df["started_at"].dt.month


# %%
# distance (same haversine formula and (0, 0) fix as step 03)
def haversine_distance(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points on Earth, in km."""
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))

# treat (0, 0) end coordinates as missing before computing distance
test_df.loc[(test_df["end_lat"] == 0) & (test_df["end_lng"] == 0), ["end_lat", "end_lng"]] = np.nan

test_df["distance_km"] = haversine_distance(
    test_df["start_lat"], test_df["start_lng"], test_df["end_lat"], test_df["end_lng"]
)
print(test_df["distance_km"].describe())


# %%
# speed (same thresholds as step 03: NaN under 3 min or above 35 km/h)
test_df["speed_kmh"] = test_df["distance_km"] / (test_df["duration_min"] / 60)

MAX_PLAUSIBLE_SPEED_KMH = 35  # same ceiling as in training
test_df.loc[test_df["duration_min"] < 3, "speed_kmh"] = np.nan
test_df.loc[test_df["speed_kmh"] > MAX_PLAUSIBLE_SPEED_KMH, "speed_kmh"] = np.nan


# %%
# station density: look up the 2024 values from the training data instead
# of rebuilding the BallTree on 2025 stations (no information from the
# test period is used)
train_cleaned = pd.read_parquet("Combined_data/train_2024_cleaned.parquet")
density_lookup = train_cleaned[["start_station_id", "station_density"]].drop_duplicates(
    subset="start_station_id"
).rename(columns={"start_station_id": "station_id"})

test_df = test_df.merge(
    density_lookup, left_on="start_station_id", right_on="station_id", how="left"
).drop(columns=["station_id"])

print(f"Missing station_density (new/unseen stations): {test_df['station_density'].isnull().sum()}")


# %%
# check for new stations that do not appear in the 2024 data
test_station_ids = set(test_df["start_station_id"]) | set(test_df["end_station_id"])
known_station_ids = set(stations_acs["station_id"])
new_stations = test_station_ids - known_station_ids
print(f"Stations in 2025 not present in the 2024 ACS/subway lookup tables: {len(new_stations)}")
if len(new_stations) > 0:
    print("These rows will show NaN for ACS/subway features")

# %%
# how many trips actually touch a new/unseen station?
affected_rows = test_df[
    test_df["start_station_id"].isin(new_stations) | test_df["end_station_id"].isin(new_stations)
]
print(f"Trips touching a new station: {len(affected_rows)} out of {len(test_df)} ({len(affected_rows)/len(test_df)*100:.2f}%)")

# %%
# quick look at the new station names
new_station_names = test_df[
    test_df["start_station_id"].isin(new_stations)
][["start_station_id", "start_station_name"]].drop_duplicates()
print(new_station_names.head(20))
print(f"\nTotal unique new stations: {len(new_station_names)}")


# %%
# join ACS and subway distance from the 2024 station tables; both are
# geographic and do not use the target, so reusing them is safe
test_df = test_df.merge(
    stations_acs[["station_id", "geoid", "boroname", "B19013_001E", "B01003_001E"]],
    left_on="start_station_id", right_on="station_id", how="left"
).drop(columns=["station_id"])

test_df = test_df.merge(
    stations_subway[["station_id", "distance_to_subway_km"]],
    left_on="start_station_id", right_on="station_id", how="left"
).drop(columns=["station_id"])

print(f"Missing income: {test_df['B19013_001E'].isnull().sum()}")
print(f"Missing subway distance: {test_df['distance_to_subway_km'].isnull().sum()}")


# %%
# ============================================================
# FINAL CHECKS AND SAVE
# ============================================================
print(f"\nFinal test set shape: {test_df.shape}")
print(test_df["member_casual"].value_counts(normalize=True) * 100)

test_df.to_parquet("Combined_data/test_2025_cleaned.parquet", index=False)
print(f"\nSaved: Combined_data/test_2025_cleaned.parquet ({test_df.shape})")

# %%
# ============================================================
# PART C: 2025 WEATHER AND FINAL JOIN
# ============================================================
# NOAA LCD for NYC Central Park (WBAN:94728), 2025; same cleaning as step 04

EXT_DIR = Path("External_data")

# %%
# --- load raw NOAA file ---
weather_raw = pd.read_csv(EXT_DIR / "NOAA_2025.csv", low_memory=False)
print(f"Raw shape: {weather_raw.shape}")
weather_raw.head()

# %%
# --- select and rename the columns we need (same mapping as 2024) ---
weather_cols = {
    "DATE": "datetime",
    "HourlyDryBulbTemperature": "temp_c",
    "HourlyRelativeHumidity": "humidity_pct",
    "HourlyPrecipitation": "precip_mm",
    "HourlyWindSpeed": "wind_speed_ms",  # m/s in the metric export (checked on 2024)
}
weather = weather_raw[list(weather_cols.keys())].rename(columns=weather_cols)

weather["datetime"] = pd.to_datetime(weather["datetime"])
for col in ["temp_c", "humidity_pct", "precip_mm", "wind_speed_ms"]:
    weather[col] = pd.to_numeric(weather[col], errors="coerce")

weather["wind_speed_kmh"] = weather["wind_speed_ms"] * 3.6

# %%
# --- collapse multiple same-hour readings (routine + "special" METAR reports) ---
weather_hourly = (
    weather.groupby(weather["datetime"].dt.floor("h"))
    .agg({
        "temp_c": "mean",
        "humidity_pct": "mean",
        "precip_mm": "mean",
        "wind_speed_ms": "mean",
        "wind_speed_kmh": "mean",
    })
    .reset_index()
    .rename(columns={"datetime": "hour"})
)
print(f"Rows after dedup: {len(weather_hourly)}")

# %%
# --- fill any fully-missing hours, then interpolate remaining gaps ---
full_hour_range = pd.date_range(
    start=weather_hourly["hour"].min(), end=weather_hourly["hour"].max(), freq="h"
)
weather_hourly = (
    weather_hourly.set_index("hour")
    .reindex(full_hour_range)
    .rename_axis("hour")
    .reset_index()
)

numeric_cols = ["temp_c", "humidity_pct", "precip_mm", "wind_speed_ms", "wind_speed_kmh"]
weather_hourly[numeric_cols] = weather_hourly[numeric_cols].interpolate(
    method="linear", limit_direction="both"
)

print(f"Final shape: {weather_hourly.shape}")
print(weather_hourly.isnull().sum())
weather_hourly.describe()

# %%
# --- save the cleaned weather dataset ---
weather_hourly.to_parquet(EXT_DIR / "weather_2025_hourly.parquet", index=False)
print("Saved cleaned hourly weather data for 2025.")

# %%
# --- load the cleaned test set and validate the join ---
test_df = pd.read_parquet("Combined_data/test_2025_cleaned.parquet")
print(f"test_df shape: {test_df.shape}")

# %%
trip_hours = test_df["started_at"].dt.floor("h").unique()
weather_hours = set(weather_hourly["hour"])

unmatched = [h for h in trip_hours if h not in weather_hours]
print(f"Trip hours with no matching weather row: {len(unmatched)} out of {len(trip_hours)}")
if len(unmatched) > 0:
    print(sorted(unmatched)[:10])

# %%
# final merge: join weather onto the cleaned test set by start hour
test_df["trip_hour"] = test_df["started_at"].dt.floor("h")

before = len(test_df)
merged_test = test_df.merge(weather_hourly, left_on="trip_hour", right_on="hour", how="left")
after = len(merged_test)

print(f"Rows before: {before:,} | after: {after:,}")
assert before == after, "Row count changed during merge -- investigate before proceeding!"
print("Row count check passed.")

# %%
weather_cols = ["temp_c", "humidity_pct", "precip_mm", "wind_speed_ms", "wind_speed_kmh"]
missing_weather = merged_test[weather_cols].isnull().sum()
# trips after the last date in NOAA_2025.csv get no weather (in the thesis
# run about 35%, September-December 2025); these months fall after TEST_END
print("Missing weather values:")
print(missing_weather)
print(f"Missing weather %: {(missing_weather['temp_c'] / len(merged_test) * 100):.1f}%")

# %%
# drop the weather timestamp (redundant with trip_hour, as in step 07) and save
merged_test = merged_test.drop(columns=["hour"])

print(f"Final shape: {merged_test.shape}")
merged_test.to_parquet("Combined_data/test_2025_full_features.parquet", index=False)
print(f"Saved: Combined_data/test_2025_full_features.parquet ({merged_test.shape})")

# %%
# check that train and test have the same columns
train_cols = set(pq.read_schema("Combined_data/train_2024_full_features.parquet").names)
test_cols = set(merged_test.columns)
print(f"In train but not test: {train_cols - test_cols}")
print(f"In test but not train: {test_cols - train_cols}")
