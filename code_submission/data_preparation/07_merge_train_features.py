# %%
"""
Step 07 - Final scope rules and merge of all training features.

Part A applies two scope rules to the cleaned 2024 training data:
  1. drop trips that started before 2024-01-01 (stray December 2023 trips
     in the January 2024 file, found during the weather join check);
  2. drop trips that start or end at an out-of-scope (Jersey City/Hoboken)
     station (list from step 06).
Part B joins the three external sources onto the trips:
  weather by start hour, ACS and borough by start station, and subway
  distance by start station. The row count is checked after the merge.
Also writes fig16 (correlation matrix) and fig17 (duration vs distance).

Input:   Combined_data/train_2024_cleaned.parquet           (step 03)
         External_data/weather_2024_hourly.parquet           (step 04)
         External_data/stations_with_acs.parquet             (step 05)
         External_data/stations_with_subway_distance.parquet (step 06)
         External_data/out_of_scope_stations.csv             (step 06)
Output:  Combined_data/train_2024_final.parquet          (after part A)
         Combined_data/train_2024_full_features.parquet  (after part B)
Run:     python data_preparation/07_merge_train_features.py   (from the repo root)
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# thesis figure style: applies to every figure in this script
plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})
MEMBER_COLOR = "#2a78d6"   # blue, same as the error-analysis figures
CASUAL_COLOR = "#eb6834"   # orange
NEUTRAL_COLOR = "#52514e"  # grey, for figures that are not about the two classes
FIG_WIDTH = 6.3            # inches, about 16 cm = page width

FIG_DIR = Path("Figures")
FIG_DIR.mkdir(exist_ok=True)

pd.set_option("display.max_columns", None)

# %%
# ============================================================
# PART A: SCOPE RULES
# ============================================================
train_df = pd.read_parquet("Combined_data/train_2024_cleaned.parquet")
out_of_scope = pd.read_csv("External_data/out_of_scope_stations.csv")
out_of_scope_ids = set(out_of_scope["station_id"])

print(f"Starting rows: {len(train_df):,}")

# %%
# rule 1: drop pre-2024 stragglers
before = len(train_df)
train_df = train_df[train_df["started_at"] >= "2024-01-01"]
after = len(train_df)
print(f"Rule 1 (pre-2024 trips): dropped {before - after:,} rows")

# %%
# rule 2: drop trips touching an out-of-scope station (start or end)
before = len(train_df)
train_df = train_df[
    ~train_df["start_station_id"].isin(out_of_scope_ids)
    & ~train_df["end_station_id"].isin(out_of_scope_ids)
]
after = len(train_df)
print(f"Rule 2 (out-of-scope stations): dropped {before - after:,} rows")

# %%
print(f"\nFinal scope-clean row count: {len(train_df):,}")
print(train_df["member_casual"].value_counts(normalize=True) * 100)

# %%
# save the scope-clean checkpoint
train_df.to_parquet("Combined_data/train_2024_final.parquet", index=False)
print(f"\nSaved: Combined_data/train_2024_final.parquet")


# %%
# ============================================================
# PART B: MERGE THE EXTERNAL SOURCES
# ============================================================
# combine the scope-clean trips with weather, ACS and subway distance
# into one table with all candidate features
train_df = pd.read_parquet("Combined_data/train_2024_final.parquet")
weather = pd.read_parquet("External_data/weather_2024_hourly.parquet")
stations_acs = pd.read_parquet("External_data/stations_with_acs.parquet")
stations_subway = pd.read_parquet("External_data/stations_with_subway_distance.parquet")

print(f"train_df:        {train_df.shape}")
print(f"weather:         {weather.shape}")
print(f"stations_acs:    {stations_acs.shape}")
print(f"stations_subway: {stations_subway.shape}")


# %%
# ============================================================
# JOIN 1: WEATHER (by hour)
# ============================================================
train_df["trip_hour"] = train_df["started_at"].dt.floor("h")

before = len(train_df)
merged = train_df.merge(weather, left_on="trip_hour", right_on="hour", how="left")
after = len(merged)

print(f"Rows before: {before:,} | after: {after:,}")
print(f"Missing temp_c after join: {merged['temp_c'].isnull().sum()}")


# %%
# ============================================================
# JOIN 2: ACS (by start_station_id)
# ============================================================
before = len(merged)
merged = merged.merge(
    stations_acs[["station_id", "geoid", "boroname", "B19013_001E", "B01003_001E"]],
    left_on="start_station_id", right_on="station_id", how="left"
).drop(columns=["station_id"])
after = len(merged)

print(f"Rows before: {before:,} | after: {after:,}")
print(f"Missing income after join: {merged['B19013_001E'].isnull().sum()}")
print(f"Missing population after join: {merged['B01003_001E'].isnull().sum()}")


# %%
# ============================================================
# JOIN 3: SUBWAY DISTANCE (by start_station_id)
# ============================================================
before = len(merged)
merged = merged.merge(
    stations_subway[["station_id", "distance_to_subway_km"]],
    left_on="start_station_id", right_on="station_id", how="left"
).drop(columns=["station_id"])
after = len(merged)

print(f"Rows before: {before:,} | after: {after:,}")
print(f"Missing subway distance after join: {merged['distance_to_subway_km'].isnull().sum()}")


# %%
# ============================================================
# FIX COLUMN NAME COLLISION (hour_x / hour_y)
# ============================================================
# both the trips ("hour", from step 03) and the weather table ("hour")
# have an "hour" column, so the merge renamed them to hour_x and hour_y
merged = merged.rename(columns={
    "hour_x": "hour_of_day",   # engineered 0-23 hour-of-day feature
    "hour_y": "weather_hour",  # timestamp used to join weather, redundant with trip_hour
})
merged = merged.drop(columns=["weather_hour"])

print(merged.columns.tolist())


# %%
# ============================================================
# FINAL CHECKS
# ============================================================
print(f"Final shape: {merged.shape}")

assert len(merged) == len(train_df), "Row count changed during merge -- investigate before proceeding!"
print("Row count check passed: no trips gained or lost during merge.")

new_columns = [
    "temp_c", "humidity_pct", "precip_mm", "wind_speed_ms", "wind_speed_kmh",
    "geoid", "boroname", "B19013_001E", "B01003_001E", "distance_to_subway_km",
]
print(merged[new_columns].isnull().sum())


# %%
# ============================================================
# BIVARIATE / MULTIVARIATE CHECKS
# ============================================================
# correlation matrix of the numeric features (fig16)
numeric_features = ["duration_min", "distance_km", "speed_kmh", "station_density",
                     "distance_to_subway_km", "B19013_001E", "B01003_001E",
                     "temp_c", "humidity_pct", "precip_mm", "wind_speed_kmh"]

corr_matrix = merged[numeric_features].corr()

fig, ax = plt.subplots(figsize=(FIG_WIDTH, 5.0))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig16_correlation_matrix.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig16_correlation_matrix.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# duration vs distance for a random 20,000-trip sample, coloured by class (fig17)
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 4.5))
sample = merged.sample(20000, random_state=42)
for cls, color in [("member", MEMBER_COLOR), ("casual", CASUAL_COLOR)]:
    subset = sample[sample["member_casual"] == cls]
    ax.scatter(subset["duration_min"], subset["distance_km"], alpha=0.15, s=5, label=cls.capitalize(), color=color)
ax.set_xlim(0, 60)
ax.set_ylim(0, 10)
ax.set_xlabel("Duration (minutes)")
ax.set_ylabel("Distance (km)")
ax.legend(markerscale=3)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig17_duration_vs_distance_scatter.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig17_duration_vs_distance_scatter.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# range check for numeric columns not inspected earlier
numeric_cols = ["start_lat", "start_lng", "end_lat", "end_lng", "station_density",
                 "distance_to_subway_km", "B19013_001E", "B01003_001E"]
for col in numeric_cols:
    print(f"\n{col}:")
    print(merged[col].describe())


# %%
# ============================================================
# SAVE THE FULLY JOINED TRAINING SET
# ============================================================
merged.to_parquet("Combined_data/train_2024_full_features.parquet", index=False)
print(f"\nSaved: Combined_data/train_2024_full_features.parquet ({merged.shape})")
