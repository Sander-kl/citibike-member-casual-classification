# %%
"""
Step 06 - Distance from each station to the nearest subway station.

Downloads the MTA subway station list (data.ny.gov), computes for each Citi
Bike station the haversine distance to the nearest subway complex (BallTree),
and builds the list of out-of-scope stations: stations with no NYC census
tract (step 05) or more than 3 km from any subway station (Jersey City and
Hoboken, outside the study area). They are removed in steps 07 and 08. Also writes fig13 and fig14 to Figures/.

Needs a free NYC Open Data app token in the .env file in the repo root:
    NYC_OPENDATA_TOKEN=your_token

Input:   Combined_data/train_2024_cleaned.parquet   (from step 03)
         External_data/stations_with_acs.parquet     (from step 05)
         MTA subway stations (data.ny.gov, downloaded by the script)
Output:  External_data/subway_stations.parquet
         External_data/stations_with_subway_distance.parquet
         External_data/out_of_scope_stations.csv
Run:     python data_preparation/06_load_subway.py   (from the repo root)
"""
import requests
import numpy as np
import pandas as pd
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


# %%
# load the API token from .env, so it never ends up in the repository
def load_env(path=".env"):
    env_vars = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env_vars[key.strip()] = value.strip()
    return env_vars

env = load_env()
NYC_OPENDATA_TOKEN = env["NYC_OPENDATA_TOKEN"]
print(f"NYC token loaded: {'yes' if NYC_OPENDATA_TOKEN else 'no'}")

# %%
# download the MTA subway stations (one row per station complex)
SUBWAY_URL = "https://data.ny.gov/resource/5f5g-n3cz.json"
headers = {"X-App-Token": NYC_OPENDATA_TOKEN}

resp = requests.get(SUBWAY_URL, params={"$limit": 1000}, headers=headers)
print(f"Status code: {resp.status_code}")

subway_raw = pd.DataFrame(resp.json())
print(f"Rows returned: {len(subway_raw)}")
print(subway_raw.columns.tolist())
subway_raw.head()
# %%
# convert lat/lng from text (the JSON API returns strings) to numbers
subway = subway_raw[["complex_id", "stop_name", "borough", "latitude", "longitude"]].copy()
subway["latitude"] = pd.to_numeric(subway["latitude"])
subway["longitude"] = pd.to_numeric(subway["longitude"])

print(subway.isnull().sum())
subway["borough"].value_counts()

# %%
# sanity check: do the coordinates fall inside the NYC bounding box
# used for the Citi Bike data?
print(subway["latitude"].describe())
print(subway["longitude"].describe())

# %%
# rebuild the unique Citi Bike station table (same logic as step 03, Section 9)
train_df = pd.read_parquet("Combined_data/train_2024_cleaned.parquet")

start_stations = train_df[["start_station_id", "start_station_name", "start_lat", "start_lng"]].rename(
    columns={"start_station_id": "station_id", "start_station_name": "station_name", "start_lat": "lat", "start_lng": "lng"}
)
end_stations = train_df[["end_station_id", "end_station_name", "end_lat", "end_lng"]].rename(
    columns={"end_station_id": "station_id", "end_station_name": "station_name", "end_lat": "lat", "end_lng": "lng"}
)
all_appearances = pd.concat([start_stations, end_stations], ignore_index=True).dropna(subset=["station_id"])

stations = all_appearances.groupby("station_id").agg(
    station_name=("station_name", "first"), lat=("lat", "mean"), lng=("lng", "mean"),
).reset_index()
stations = stations.dropna(subset=["lat", "lng"])
print(f"Stations: {len(stations)}")

# %%
# build the tree on SUBWAY coordinates (what we're measuring distance TO)
subway_coords_rad = np.radians(subway[["latitude", "longitude"]].values)
subway_tree = BallTree(subway_coords_rad, metric="haversine")

# query with CITI BIKE STATION coordinates (what we're measuring FROM)
station_coords_rad = np.radians(stations[["lat", "lng"]].values)

EARTH_RADIUS_KM = 6371
distances_rad, indices = subway_tree.query(station_coords_rad, k=1)  # k=1: nearest single subway complex

stations["distance_to_subway_km"] = distances_rad.flatten() * EARTH_RADIUS_KM
stations["nearest_subway_name"] = subway.iloc[indices.flatten()]["stop_name"].values

print(stations["distance_to_subway_km"].describe())
stations[["station_name", "distance_to_subway_km", "nearest_subway_name"]].head(10)
# %%
# check the stations furthest from the subway
stations.nlargest(5, "distance_to_subway_km")[["station_name", "distance_to_subway_km", "nearest_subway_name"]]

# %%
# stations more than 3 km from a subway (compare with the stations that
# had no census tract in step 05)
print(stations[stations["distance_to_subway_km"] > 3][["station_name", "distance_to_subway_km"]])
print(f"\nTotal stations with implausibly large subway distance (>3km): {(stations['distance_to_subway_km'] > 3).sum()}")
# %%
# out-of-scope stations = no census tract (step 05) OR > 3 km from a subway
stations_acs = pd.read_parquet("External_data/stations_with_acs.parquet")
out_of_scope_ids_acs = set(stations_acs.loc[stations_acs["geoid"].isna(), "station_id"])
out_of_scope_ids_subway = set(stations[stations["distance_to_subway_km"] > 3]["station_id"])
out_of_scope_ids = out_of_scope_ids_acs | out_of_scope_ids_subway

print(f"Total out-of-scope stations: {len(out_of_scope_ids)}")

# %%
pd.DataFrame({"station_id": list(out_of_scope_ids)}).to_csv(
    "External_data/out_of_scope_stations.csv", index=False
)
print("Saved out-of-scope station list.")

# %%
# EDA: class comparison of subway distance, without out-of-scope stations
out_of_scope = pd.read_csv("External_data/out_of_scope_stations.csv")
out_of_scope_ids = set(out_of_scope["station_id"])

stations_clean = stations[~stations["station_id"].isin(out_of_scope_ids)]

trip_check_subway = train_df[
    ~train_df["start_station_id"].isin(out_of_scope_ids)
].merge(
    stations_clean[["station_id", "distance_to_subway_km"]],
    left_on="start_station_id", right_on="station_id", how="left"
)

print(f"Missing distance_to_subway: {trip_check_subway['distance_to_subway_km'].isnull().sum()}")
trip_check_subway.groupby("member_casual")["distance_to_subway_km"].describe()
# %%
# class mix within each distance quintile
trip_check_subway["subway_dist_quintile"] = pd.qcut(
    trip_check_subway["distance_to_subway_km"], q=5,
    labels=["Q1 (closest)", "Q2", "Q3", "Q4", "Q5 (farthest)"]
)

subway_class_composition = pd.crosstab(
    trip_check_subway["subway_dist_quintile"], trip_check_subway["member_casual"], normalize="index"
) * 100
print(subway_class_composition)

# %%
# save the raw (cleaned) subway complex data itself, for provenance
subway.to_parquet("External_data/subway_stations.parquet", index=False)
print(f"Saved subway stations: {subway.shape}")

# %%
# save the station-to-subway distance table; steps 07 and 08 load it
stations[["station_id", "station_name", "lat", "lng", "distance_to_subway_km", "nearest_subway_name"]].to_parquet(
    "External_data/stations_with_subway_distance.parquet", index=False
)
print(f"Saved station-subway distances: {len(stations)}")

# %%
# distribution of subway distance over stations (fig13)
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
stations_clean["distance_to_subway_km"].hist(bins=50, ax=ax, color=NEUTRAL_COLOR)
ax.set_xlabel("Distance to nearest subway (km)")
ax.set_ylabel("Number of stations")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig13_subway_distance_distribution.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig13_subway_distance_distribution.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# class mix by subway-distance quintile (fig14)
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
subway_class_composition.plot(kind="bar", ax=ax, color=[CASUAL_COLOR, MEMBER_COLOR])
ax.set_xlabel("Distance-to-subway quintile")
ax.set_ylabel("% of trips in that quintile")
ax.legend(["Casual", "Member"])
ax.grid(alpha=0.3, axis="y")
ax.tick_params(axis="x", rotation=15)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig14_subway_quintile_composition.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig14_subway_quintile_composition.png", dpi=300)  # PNG for Google Docs
plt.show()
