# %%
"""
Step 03 - Exploratory data analysis, cleaning and trip-level features.

Explores the 2024 training sample, applies the cleaning rules and builds the
trip-level features. Main steps:
  1. missing values and duplicate checks;
  2. trip duration and the cleaning rule 0 < duration <= 360 minutes
     (removes negative durations from the DST change on 2024-11-03 and the
     ~25-hour system time-outs);
  3. temporal features (hour, day of week, weekend, month) and class patterns;
  4. leakage checks (near-pure stations, duration cliff at 30/45 minutes);
  5. distance (haversine), with (0, 0) end coordinates set to missing;
  6. speed, set to missing for trips under 3 minutes or above 35 km/h;
  7. station density: other stations within 400 m (BallTree, haversine).
Figures fig01-fig09 and fig18 are written to Figures/.

Input:   Combined_data/train_2024_sample.parquet   (from step 02)
Output:  Combined_data/train_2024_cleaned.parquet  (used by steps 04-08)
Run:     python data_preparation/03_eda_and_cleaning.py   (from the repo root)
"""
# ============================================================
# 0. SETUP
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.neighbors import BallTree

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
# 1. LOAD DATA AND CHECK STRUCTURE
# ============================================================
train_df = pd.read_parquet("Combined_data/train_2024_sample.parquet")
print(f"Shape: {train_df.shape}")
train_df.head()

# %%
train_df.info()


# %%
# ============================================================
# 2. MISSING VALUES
# ============================================================
print(train_df.isnull().sum())
print()
print((train_df.isnull().sum() / len(train_df) * 100).round(2))

# %%
# does missing end-station info correlate with bike type?
# e-bikes can be locked to street furniture instead of a docking station
missing_end_station = train_df[train_df["end_station_name"].isnull()]
print("Rideable type among rows missing end station:")
print(missing_end_station["rideable_type"].value_counts())
print("\nOverall rideable type distribution:")
print(train_df["rideable_type"].value_counts())

# %%
# a separate cluster: missing station name/id but NOT missing lat/lng
mismatch = train_df[train_df["end_station_name"].isnull() & train_df["end_lat"].notnull()]
print(f"Rows missing station name but with valid end coordinates: {len(mismatch)}")
mismatch.head()


# %%
# ============================================================
# 3. DUPLICATE CHECK
# ============================================================
n_duplicates = train_df["ride_id"].duplicated().sum()
print(f"Duplicate ride_ids: {n_duplicates}")


# %%
# ============================================================
# 4. TRIP DURATION
# ============================================================
train_df["started_at"] = pd.to_datetime(train_df["started_at"])
train_df["ended_at"] = pd.to_datetime(train_df["ended_at"])
train_df["duration_min"] = (train_df["ended_at"] - train_df["started_at"]).dt.total_seconds() / 60

print(train_df["duration_min"].describe())


# %%
# duration anomalies: the missing-station rows from Section 2 cluster
# at ~1500 min (25 hours)
mismatch = train_df[train_df["end_station_name"].isnull() & train_df["end_lat"].notnull()]
print("Duration of missing-station mismatch rows:")
print(mismatch["duration_min"].describe())

# %%
# negative durations
negative_duration = train_df[train_df["duration_min"] < 0]
print(f"Negative-duration trips: {len(negative_duration)}")
print(negative_duration["started_at"].dt.date.value_counts())
# all fall on 2024-11-03 (end of daylight saving time): the timestamps are
# not timezone-aware, so the clock change gives negative durations

# %%
# How many trips cluster near the ~1500-minute (25hr) system-timeout mark,
# regardless of missing station info?
near_cutoff = train_df[train_df["duration_min"].between(1490, 1510)]
print(f"Trips near 25hr system-timeout mark: {len(near_cutoff)}")
print(f"also missing end station: {near_cutoff['end_station_name'].isnull().sum()}")

# %%
# upper tail of the distribution: look for the natural gap to set a cutoff
print(train_df["duration_min"].quantile([0.95, 0.99, 0.995, 0.999, 0.9999, 1.0]))
# large empty gap between ~306 min (99.9th pct) and ~1500 min (99.99th pct)

# %%
# trips over 45 min (Citi Bike's member free-ride allowance) are NOT
# excluded, since these are plausible real trips and a behavioural signal
n_over_45 = (train_df["duration_min"] > 45).sum()
print(f"Trips over 45 min: {n_over_45:,} ({n_over_45 / len(train_df) * 100:.2f}%)")


# %%
# cleaning rule: keep only 0 < duration <= 360 min
# - removes negative (DST artifact) and ~1500 min (system time-out) cases
# - the cutoff sits inside the natural gap found in the quantiles above
# - keeps genuine long rides (up to 6 hours)
before = len(train_df)
train_df = train_df[(train_df["duration_min"] > 0) & (train_df["duration_min"] <= 360)]
after = len(train_df)
print(f"Dropped {before - after:,} rows ({(before - after) / before * 100:.3f}%)")
print(f"Remaining: {after:,} rows")


# %%
# ============================================================
# 5. TEMPORAL FEATURES AND CLASS PATTERNS
# ============================================================
train_df["hour"] = train_df["started_at"].dt.hour
train_df["day_of_week"] = train_df["started_at"].dt.day_name()
train_df["is_weekend"] = train_df["started_at"].dt.dayofweek >= 5
train_df["month"] = train_df["started_at"].dt.month


# %%
def compare_by_class(df, feature, normalize=True):
    """Cross-tab a feature against member_casual, optionally normalized within each class."""
    ct = pd.crosstab(df[feature], df["member_casual"], normalize="columns" if normalize else False)
    if normalize:
        ct *= 100
    return ct

# %%
# hourly pattern, normalized within each class
hourly_pct = compare_by_class(train_df, "hour")
print(hourly_pct)

fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
hourly_pct.plot(ax=ax, marker="o", markersize=3, color=[CASUAL_COLOR, MEMBER_COLOR])
ax.set_xlabel("Hour of day")
ax.set_ylabel("Share of the group's trips (%)")
ax.legend(["Casual", "Member"])
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig01_hourly_pattern_by_class.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig01_hourly_pattern_by_class.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# day of week
dow_pct = compare_by_class(train_df, "day_of_week").reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
)
print(dow_pct)

fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
dow_pct.plot(kind="bar", ax=ax, color=[CASUAL_COLOR, MEMBER_COLOR])
ax.set_xlabel("Day of week")
ax.set_ylabel("Share of the group's trips (%)")
ax.legend(["Casual", "Member"])
ax.grid(alpha=0.3, axis="y")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig02_weekday_pattern_by_class.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig02_weekday_pattern_by_class.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# weekend vs weekday split (single number per class)
print(compare_by_class(train_df, "is_weekend"))

# %%
# rideable type by class
print(compare_by_class(train_df, "rideable_type"))

# %%
# does the member commute peak actually flatten on weekends?
member_trips = train_df[train_df["member_casual"] == "member"]
weekday_hourly = pd.crosstab(
    member_trips[~member_trips["is_weekend"]]["hour"], "count", normalize="columns"
) * 100
weekend_hourly = pd.crosstab(
    member_trips[member_trips["is_weekend"]]["hour"], "count", normalize="columns"
) * 100

fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
ax.plot(weekday_hourly.index, weekday_hourly["count"], marker="o", markersize=3, color=MEMBER_COLOR, label="Member \u2014 Weekday")
ax.plot(weekend_hourly.index, weekend_hourly["count"], marker="o", markersize=3, color=MEMBER_COLOR, linestyle="--", label="Member \u2014 Weekend")
ax.set_xlabel("Hour of day")
ax.set_ylabel("% of member's trips (within weekday/weekend group)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig03_member_weekday_vs_weekend.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig03_member_weekday_vs_weekend.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# casual/member composition by month
month_pct = pd.crosstab(train_df["month"], train_df["member_casual"], normalize="index") * 100
print(month_pct)

fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
ax.plot(month_pct.index, month_pct["casual"], marker="o", color=CASUAL_COLOR, linewidth=2)
ax.set_xlabel("Month")
ax.set_ylabel("Casual share of trips (%)")
ax.set_xticks(range(1, 13))
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig18_casual_share_by_month.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig18_casual_share_by_month.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# duration: distribution and class comparison
print(train_df.groupby("member_casual")["duration_min"].describe())

# %%
# overall histogram
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
train_df["duration_min"].hist(bins=100, ax=ax, color=NEUTRAL_COLOR)
ax.set_xlabel("Duration (minutes)")
ax.set_ylabel("Count")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig04_duration_hist_overall.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig04_duration_hist_overall.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# histogram by class, zoomed to where most trips are
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
for cls, color in [("member", MEMBER_COLOR), ("casual", CASUAL_COLOR)]:
    train_df[train_df["member_casual"] == cls]["duration_min"].plot(
        kind="hist", bins=100, alpha=0.5, density=True, label=cls.capitalize(), ax=ax, color=color
    )
ax.set_xlim(0, 60)
ax.set_xlabel("Duration (minutes)")
ax.set_ylabel("Density")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "fig05_duration_hist_by_class.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig05_duration_hist_by_class.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# boxplot
fig, ax = plt.subplots(figsize=(4.5, 3.5))
train_df.boxplot(column="duration_min", by="member_casual", ax=ax, showfliers=False)
ax.set_xticklabels(["Casual", "Member"])
ax.set_xlabel("")
ax.set_title("")  # pandas boxplot(by=...) adds the column name as a title
plt.suptitle("")
ax.set_ylabel("Duration (minutes)")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig06_duration_boxplot_by_class.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig06_duration_boxplot_by_class.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# does duration vary by hour, and does that pattern differ by class?
duration_by_hour_class = train_df.groupby(["hour", "member_casual"])["duration_min"].median().unstack()
print(duration_by_hour_class)

fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
duration_by_hour_class.plot(ax=ax, marker="o", markersize=3, color=[CASUAL_COLOR, MEMBER_COLOR])
ax.legend(["Casual", "Member"])
ax.set_xlabel("Hour of day")
ax.set_ylabel("Median duration (minutes)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig07_duration_by_hour_by_class.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig07_duration_by_hour_by_class.png", dpi=300)  # PNG for Google Docs
plt.show()


# %%
# ============================================================
# 6. LEAKAGE AND RISK CHECKS
# ============================================================
# stations that are almost purely one class (with enough trips to not be noise)
station_stats = train_df.groupby("start_station_name")["member_casual"].agg(
    trip_count="count",
    pct_casual=lambda x: (x == "casual").mean() * 100,
)
suspicious = station_stats[
    ((station_stats["pct_casual"] > 95) | (station_stats["pct_casual"] < 5))
    & (station_stats["trip_count"] > 100)
].sort_values("trip_count", ascending=False)
print(f"Stations with >95% or <5% one class, with >100 trips: {len(suspicious)}")
print(suspicious.head(20))

# %%
# duration cliff check at Citi Bike's pricing thresholds
# (members: 45 min free allowance; casual riders: 30 min included per ride)
# equal-width 1-minute bins avoid boundary artefacts
bins = list(range(20, 56))
labels = bins[:-1]
subset = train_df[train_df["duration_min"].between(20, 55)].copy()
subset["duration_bin"] = pd.cut(subset["duration_min"], bins=bins, labels=labels, right=False)
duration_cliff_check = subset.groupby(["duration_bin", "member_casual"], observed=True).size().unstack()
print(duration_cliff_check)

# %%
# step-by-step % decline per class, to spot an anomaly against the local trend
pct_decline = duration_cliff_check.pct_change().dropna() * -100
print(pct_decline)
# finding: members show the largest single-step drop at 44->45 min, a modest
# cliff at their pricing threshold; casual riders show no such drop at 30 min


# %%
# ============================================================
# 7. TRIP DISTANCE
# ============================================================
def haversine_distance(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points on Earth, in km (Wang, 2016)."""
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))

train_df["distance_km"] = haversine_distance(
    train_df["start_lat"], train_df["start_lng"], train_df["end_lat"], train_df["end_lng"]
)
print(train_df["distance_km"].describe())
# NOTE: the max is implausibly large (~8665 km); investigated below

# %%
# find the corrupted coordinates behind the implausible max
print(train_df.nlargest(20, "distance_km")[
    ["start_lat", "start_lng", "end_lat", "end_lng", "distance_km", "member_casual"]
])

# %%
# all extreme cases have end_lat == end_lng == 0.0: a "null island"
# placeholder, not a real GPS reading. Check how many rows fall outside NYC:
bad_coords = train_df[
    (train_df["start_lat"] < 40.4) | (train_df["start_lat"] > 41.0)
    | (train_df["end_lat"] < 40.4) | (train_df["end_lat"] > 41.0)
    | (train_df["start_lng"] < -74.3) | (train_df["start_lng"] > -73.6)
    | (train_df["end_lng"] < -74.3) | (train_df["end_lng"] > -73.6)
]
print(f"Rows with coordinates outside plausible NYC bounding box: {len(bad_coords)}")

# %%
# fix: treat (0,0) as missing, then recompute
train_df.loc[(train_df["end_lat"] == 0) & (train_df["end_lng"] == 0), ["end_lat", "end_lng"]] = np.nan
train_df["distance_km"] = haversine_distance(
    train_df["start_lat"], train_df["start_lng"], train_df["end_lat"], train_df["end_lng"]
)
print(train_df["distance_km"].describe())

# %%
# class comparison
print(train_df.groupby("member_casual")["distance_km"].describe())

# %%
# histogram by class
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
for cls in ["member", "casual"]:
    train_df[train_df["member_casual"] == cls]["distance_km"].plot(
        kind="hist", bins=60, alpha=0.5, density=True, label=cls.capitalize(), ax=ax,
        color=MEMBER_COLOR if cls == "member" else CASUAL_COLOR
    )
ax.set_xlabel("Distance (km)")
ax.set_ylabel("Density")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "fig08_distance_hist_by_class.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig08_distance_hist_by_class.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# round-trip rate (distance < 0.1 km) within each class
# not added as a separate feature: distance_km already captures round trips
round_trip_rate = train_df.groupby("member_casual").apply(lambda g: (g["distance_km"] < 0.1).mean() * 100)
print("Round-trip rate by class (%):")
print(round_trip_rate)


# %%
# ============================================================
# 8. IMPLIED SPEED
# ============================================================
train_df["speed_kmh"] = train_df["distance_km"] / (train_df["duration_min"] / 60)
print(train_df.groupby("member_casual")["speed_kmh"].describe())
# NOTE: implausible max (~117 km/h); investigated below

# %%
# worst cases all pair very short duration with non-trivial distance
print(train_df.nlargest(20, "speed_kmh")[["distance_km", "duration_min", "speed_kmh", "member_casual"]])

# %%
# fix: set speed to NaN below 3 min duration (the ratio is unstable for
# very short trips) or above a physically implausible ceiling
MAX_PLAUSIBLE_SPEED_KMH = 35
train_df.loc[train_df["duration_min"] < 3, "speed_kmh"] = np.nan
train_df.loc[train_df["speed_kmh"] > MAX_PLAUSIBLE_SPEED_KMH, "speed_kmh"] = np.nan
print(f"Speed values set to NaN: {train_df['speed_kmh'].isnull().sum()} out of {len(train_df)}")
print(train_df.groupby("member_casual")["speed_kmh"].describe())

# %%
# histogram by class
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
for cls in ["member", "casual"]:
    train_df[train_df["member_casual"] == cls]["speed_kmh"].plot(
        kind="hist", bins=60, alpha=0.5, density=True, label=cls.capitalize(), ax=ax,
        color=MEMBER_COLOR if cls == "member" else CASUAL_COLOR
    )
ax.set_xlabel("Speed (km/h)")
ax.set_ylabel("Density")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "fig09_speed_hist_by_class.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig09_speed_hist_by_class.png", dpi=300)  # PNG for Google Docs
plt.show()


# %%
# ============================================================
# 9. STATION DENSITY (other stations within 400 m)
# ============================================================
# build a clean, unique station reference table (average lat/lng across
# all appearances of a station, since GPS jitter can vary slightly per trip)
start_stations = train_df[["start_station_id", "start_station_name", "start_lat", "start_lng"]].rename(
    columns={"start_station_id": "station_id", "start_station_name": "station_name", "start_lat": "lat", "start_lng": "lng"}
)
end_stations = train_df[["end_station_id", "end_station_name", "end_lat", "end_lng"]].rename(
    columns={"end_station_id": "station_id", "end_station_name": "station_name", "end_lat": "lat", "end_lng": "lng"}
)
all_station_appearances = pd.concat([start_stations, end_stations], ignore_index=True).dropna(subset=["station_id"])

stations = all_station_appearances.groupby("station_id").agg(
    station_name=("station_name", "first"), lat=("lat", "mean"), lng=("lng", "mean"),
).reset_index()

print(f"Before dropping NaN coords: {len(stations)}")
stations = stations.dropna(subset=["lat", "lng"])
print(f"After dropping NaN coords: {len(stations)}")

# %%
# BallTree with haversine metric to count neighbours within 400 m
coords_rad = np.radians(stations[["lat", "lng"]].values)
tree = BallTree(coords_rad, metric="haversine")

RADIUS_KM = 0.4
EARTH_RADIUS_KM = 6371
radius_rad = RADIUS_KM / EARTH_RADIUS_KM

counts = tree.query_radius(coords_rad, r=radius_rad, count_only=True)
stations["station_density"] = counts - 1  # exclude the station itself
print(stations["station_density"].describe())

# %%
# join back onto trip data via start_station_id
train_df = train_df.merge(
    stations[["station_id", "station_density"]],
    left_on="start_station_id", right_on="station_id", how="left"
).drop(columns=["station_id"])

print(f"Missing station_density: {train_df['station_density'].isnull().sum()}")
print(train_df["station_density"].describe())

# %%
# class comparison
print(train_df.groupby("member_casual")["station_density"].describe())


# %%
# ============================================================
# 10. SAVE CLEANED CHECKPOINT
# ============================================================
train_df.to_parquet("Combined_data/train_2024_cleaned.parquet", index=False)
print(f"Saved cleaned checkpoint: {train_df.shape}")
