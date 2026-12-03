# %%
"""
Step 04 - Load and clean the 2024 hourly weather data.

Loads NOAA Local Climatological Data (LCD) for NYC Central Park
(WBAN:94728), keeps temperature, humidity, precipitation and wind speed,
averages multiple reports within the same hour, fills missing hours by
linear interpolation, and checks that every trip hour has a weather row.
Also writes fig15 (temperature by class) to Figures/.

The NOAA file must be downloaded by hand (metric units, Central Park
station, 2024) from https://www.ncei.noaa.gov/cdo-web/ and saved as
External_data/NOAA.csv.

Input:   External_data/NOAA.csv
         Combined_data/train_2024_cleaned.parquet   (from step 03)
Output:  External_data/weather_2024_hourly.parquet
Run:     python data_preparation/04_load_weather.py   (from the repo root)
"""
import pandas as pd
from pathlib import Path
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

EXT_DIR = Path("External_data")
FIG_DIR = Path("Figures")

# %%
# --- load raw NOAA file ---
weather_raw = pd.read_csv(EXT_DIR / "NOAA.csv", low_memory=False)
print(f"Raw shape: {weather_raw.shape}")
weather_raw.head()

# %%
# --- select and rename the columns we need ---
weather_cols = {
    "DATE": "datetime",
    "HourlyDryBulbTemperature": "temp_c",
    "HourlyRelativeHumidity": "humidity_pct",
    "HourlyPrecipitation": "precip_mm",
    "HourlyWindSpeed": "wind_speed_ms",  # NOAA metric export reports this in m/s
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
weather_hourly.to_parquet(EXT_DIR / "weather_2024_hourly.parquet", index=False)
print("Saved cleaned hourly weather data.")

# %%
# --- load the cleaned training data (from step 03) ---
train_df = pd.read_parquet("Combined_data/train_2024_cleaned.parquet")
print(f"train_df shape: {train_df.shape}")

# %%
# --- validate the join: does every trip hour have a matching weather row? ---
trip_hours = train_df["started_at"].dt.floor("h").unique()
weather_hours = set(weather_hourly["hour"])

unmatched = [h for h in trip_hours if h not in weather_hours]
print(f"Trip hours with no matching weather row: {len(unmatched)} out of {len(trip_hours)}")

# %%
print(unmatched)  # list the unmatched hours, if any

# %%
# join weather onto trips via the hour of started_at
train_df["trip_hour"] = train_df["started_at"].dt.floor("h")

trip_weather = train_df.merge(
    weather_hourly, left_on="trip_hour", right_on="hour", how="left"
)

print(f"Missing weather after join: {trip_weather['temp_c'].isnull().sum()} out of {len(trip_weather)}")

# %%
# class comparison for all four weather variables at once
trip_weather.groupby("member_casual")[["temp_c", "humidity_pct", "precip_mm", "wind_speed_kmh"]].describe().T

# %%
# temperature by class (fig15)
fig, ax = plt.subplots(figsize=(4.5, 3.5))
trip_weather.boxplot(column="temp_c", by="member_casual", ax=ax, showfliers=False)
ax.set_xticklabels(["Casual", "Member"])
ax.set_xlabel("")
ax.set_title("")  # pandas boxplot(by=...) adds the column name as a title
plt.suptitle("")
ax.set_ylabel("Temperature (\u00b0C)")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig15_temperature_by_class.pdf", dpi=300)
fig.savefig(FIG_DIR / "fig15_temperature_by_class.png", dpi=300)  # PNG for Google Docs
plt.show()
