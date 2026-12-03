# %%
"""
Step 05 - Census (ACS) data per station.

Downloads ACS 5-year estimates (2024) for all NYC census tracts from the
Census API: median household income (B19013_001E) and total population
(B01003_001E). Each Citi Bike station is then matched to the census tract
that contains it (spatial join), which also gives the borough (boroname).
Stations that fall in no NYC tract (Jersey City/Hoboken) are flagged in
step 06. Also writes fig11, fig12 and fig19 to Figures/.

Needs a free Census API key in a .env file in the repo root:
    CENSUS_API_KEY=your_key      (https://api.census.gov/data/key_signup.html)

Input:   Combined_data/train_2024_cleaned.parquet   (from step 03)
         NYC 2020 census tracts (NYC Open Data, downloaded by the script)
         ACS 5-year estimates (Census API, downloaded by the script)
Output:  External_data/stations_with_acs.parquet
Run:     python data_preparation/05_load_acs.py   (from the repo root)
"""
import pandas as pd
import numpy as np
import requests
import os
from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt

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
# load the API key from .env rather than hard-coding it in this script,
# so the key never ends up in the repository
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
CENSUS_API_KEY = env["CENSUS_API_KEY"]

# confirm it loaded WITHOUT printing the actual key
print(f"Key loaded: {'yes' if CENSUS_API_KEY else 'no'} (length: {len(CENSUS_API_KEY)})")
# %%
# NYC census tract boundaries, 2020 vintage, from NYC Open Data
# (a shapefile packaged as a zip; geopandas can read directly from a URL)
NYC_TRACTS_URL = "https://data.cityofnewyork.us/api/geospatial/63ge-mke6?method=export&format=Shapefile"

tracts = gpd.read_file(NYC_TRACTS_URL)
print(f"Tracts loaded: {len(tracts)}")
tracts.head()
# %%
# pull ACS 5-year estimates for every census tract in NYC's 5 boroughs
ACS_YEAR = 2024
NY_STATE_FIPS = "36"
NYC_COUNTY_FIPS = ["061", "047", "081", "005", "085"]  # Manhattan, Brooklyn, Queens, Bronx, Staten Island

variables = "NAME,B19013_001E,B01003_001E"  # median household income, total population

acs_frames = []
for county in NYC_COUNTY_FIPS:
    url = (
        f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"
        f"?get={variables}&for=tract:*&in=state:{NY_STATE_FIPS}+county:{county}"
        f"&key={CENSUS_API_KEY}"
    )
    resp = requests.get(url)
    data = resp.json()
    df = pd.DataFrame(data[1:], columns=data[0])
    acs_frames.append(df)

acs_data = pd.concat(acs_frames, ignore_index=True)
print(f"ACS rows pulled: {len(acs_data)}")
acs_data.head()
# %%
acs_data["B19013_001E"] = pd.to_numeric(acs_data["B19013_001E"], errors="coerce")
acs_data["B01003_001E"] = pd.to_numeric(acs_data["B01003_001E"], errors="coerce")

# Census uses -666666666 as a sentinel for "not applicable" -- convert to real NaN
acs_data.loc[acs_data["B19013_001E"] == -666666666, "B19013_001E"] = np.nan

print(f"Rows with missing/NA income: {acs_data['B19013_001E'].isnull().sum()} out of {len(acs_data)}")
acs_data.describe()
# %%
# build geoid matching the shapefile's format: state + county + tract, no separators
acs_data["geoid"] = acs_data["state"] + acs_data["county"] + acs_data["tract"]
acs_data["geoid"] = acs_data["geoid"].astype(str)

acs_data[["NAME", "geoid", "B19013_001E", "B01003_001E"]].head()

# %%
# sanity check: do these geoids match the ones in the shapefile?
print(f"ACS geoids: {acs_data['geoid'].nunique()}")
print(f"Shapefile geoids: {tracts['geoid'].nunique()}")
overlap = set(acs_data["geoid"]) & set(tracts["geoid"].astype(str))
print(f"Matching geoids: {len(overlap)}")


# %%
# rebuild the unique station table (same logic as step 03, Section 9):
# one row per station, with its mean coordinates
train_df = pd.read_parquet("Combined_data/train_2024_cleaned.parquet")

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
stations = stations.dropna(subset=["lat", "lng"])

print(f"Stations rebuilt: {len(stations)}")

# %%
# merge ACS data onto the tract shapefile via geoid
tracts_with_acs = tracts.merge(
    acs_data[["geoid", "B19013_001E", "B01003_001E"]], on="geoid", how="left"
)
print(f"Tracts with ACS data joined: {len(tracts_with_acs)}")

# %%
# turn the stations into a GeoDataFrame of points, then join them to tracts
from shapely.geometry import Point

station_points = gpd.GeoDataFrame(
    stations.copy(),
    geometry=[Point(lng, lat) for lng, lat in zip(stations["lng"], stations["lat"])],
    crs="EPSG:4326",  # standard lat/lng coordinate system
)

# make sure the tract shapefile is in the same coordinate system
tracts_with_acs = tracts_with_acs.to_crs("EPSG:4326")

# %%
# spatial join: for each station point, find the tract polygon that contains it
stations_with_tract = gpd.sjoin(
    station_points, tracts_with_acs[["geoid", "boroname", "B19013_001E", "B01003_001E", "geometry"]],
    how="left", predicate="within"
)

print(f"Stations joined: {len(stations_with_tract)}")
print(f"Stations with no matching tract: {stations_with_tract['geoid'].isnull().sum()}")
stations_with_tract.head()
# %%
# save the station-to-tract mapping; steps 06-08 load it from here
stations_with_tract_clean = stations_with_tract.drop(columns=["geometry", "index_right"])
stations_with_tract_clean.to_parquet("External_data/stations_with_acs.parquet", index=False)
print(f"Saved: {stations_with_tract_clean.shape}")

# %%
# EDA: join onto trip data (via start_station_id) to check missing values
# and compare the classes, as for the other features
trip_check = train_df.merge(
    stations_with_tract_clean[["station_id", "B19013_001E", "B01003_001E"]],
    left_on="start_station_id", right_on="station_id", how="left"
)

print(f"Missing income after join: {trip_check['B19013_001E'].isnull().sum()} ({trip_check['B19013_001E'].isnull().sum()/len(trip_check)*100:.2f}%)")

# %%
trip_check.groupby("member_casual")["B19013_001E"].describe()
# %%
# bin neighbourhoods into income quintiles, then check the class mix WITHIN
# each bin (comparing class averages could hide neighbourhood patterns)
trip_check["income_quintile"] = pd.qcut(
    trip_check["B19013_001E"], q=5,
    labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]
)

income_class_composition = pd.crosstab(
    trip_check["income_quintile"], trip_check["member_casual"], normalize="index"
) * 100
print(income_class_composition)

# %%
# the reverse view: within each class, how are trips spread ACROSS
# the income quintiles?
income_within_class = pd.crosstab(
    trip_check["income_quintile"], trip_check["member_casual"], normalize="columns"
) * 100
print(income_within_class)

# %%
# same quintile-composition check, this time for population
trip_check["population_quintile"] = pd.qcut(
    trip_check["B01003_001E"], q=5,
    labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]
)

pop_class_composition = pd.crosstab(
    trip_check["population_quintile"], trip_check["member_casual"], normalize="index"
) * 100
print(pop_class_composition)

# %%
pop_within_class = pd.crosstab(
    trip_check["population_quintile"], trip_check["member_casual"], normalize="columns"
) * 100
print(pop_within_class)

# %%
# income quintile composition (fig11)
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
income_class_composition.plot(kind="bar", ax=ax, color=[CASUAL_COLOR, MEMBER_COLOR])
ax.set_xlabel("Household income quintile (by start-station tract)")
ax.set_ylabel("% of trips in that quintile")
ax.legend(["Casual", "Member"])
ax.grid(alpha=0.3, axis="y")
ax.tick_params(axis="x", rotation=15)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig11_income_quintile_composition.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig11_income_quintile_composition.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# population quintile composition (fig12)
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5))
pop_class_composition.plot(kind="bar", ax=ax, color=[CASUAL_COLOR, MEMBER_COLOR])
ax.set_xlabel("Population quintile (by start-station tract)")
ax.set_ylabel("% of trips in that quintile")
ax.legend(["Casual", "Member"])
ax.grid(alpha=0.3, axis="y")
ax.tick_params(axis="x", rotation=15)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig12_population_quintile_composition.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig12_population_quintile_composition.png", dpi=300)  # PNG for Google Docs
plt.show()

# %%
# borough composition check
trip_borough = train_df.merge(
    stations_with_tract_clean[["station_id", "boroname"]],
    left_on="start_station_id", right_on="station_id", how="left"
)

borough_pct = pd.crosstab(trip_borough["boroname"], trip_borough["member_casual"], normalize="index") * 100
print(borough_pct)
print(trip_borough["boroname"].value_counts())

# %%
# casual share by borough (fig19)
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.0))
borough_pct["casual"].sort_values().plot(kind="barh", ax=ax, color=CASUAL_COLOR)
ax.set_xlabel("% of trips that are casual")
ax.set_ylabel("Borough")
ax.grid(alpha=0.3, axis="x")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig19_casual_share_by_borough.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig19_casual_share_by_borough.png", dpi=300)  # PNG for Google Docs
plt.show()
