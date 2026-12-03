"""
Central configuration for the modelling pipeline.

All modelling scripts import paths, dates, the seed and the feature
definitions from here. Paths are built from this file's location, so the
scripts run from any working directory.
"""

from pathlib import Path

# ------------------------------------------------------------------
# Paths (absolute, derived from this file -> works from any folder)
# ------------------------------------------------------------------
# This file lives in <repo>/modeling/config.py
ROOT = Path(__file__).resolve().parents[1]          # repo root
DATA_DIR = ROOT / "Combined_data"                   # written by data_preparation/

# All modelling output goes into <repo>/outputs/
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = OUTPUT_DIR / "models"

TRAIN_PATH = DATA_DIR / "train_2024_full_features_downcast.parquet"
TEST_PATH = DATA_DIR / "test_2025_full_features_downcast.parquet"

for d in (FIG_DIR, TABLE_DIR, MODEL_DIR):
    if d.exists() and not d.is_dir():
        raise FileExistsError(
            f"{d} is a FILE, not a folder. Delete it; config.py will "
            "create the folder automatically."
        )
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------
SEED = 42

# ------------------------------------------------------------------
# Hardware: "auto" uses a GPU when one is available (GPU4EDU) and the CPU
# otherwise. Only XGBoost and the neural network use the GPU;
# the other models always run on the CPU. Set "cpu" to force the CPU.
# ------------------------------------------------------------------
DEVICE = "auto"

# ------------------------------------------------------------------
# Target
# ------------------------------------------------------------------
TARGET = "member_casual"      # int8 after downcast: casual = 1, member = 0

# ------------------------------------------------------------------
# Test period (2025). End date is EXCLUSIVE.
# NOAA weather is available up to and including 2025-08-25, so the
# test set is 2025-01-01 .. 2025-08-25 for ALL models and feature sets.
# If NOAA publishes more data: move TEST_END forward BEFORE the final
# test run, never after looking at test results.
# ------------------------------------------------------------------
TEST_START = "2025-01-01"
TEST_END = "2025-08-26"

# ------------------------------------------------------------------
# Validation: expanding window over the 2024 months
# Fold k trains on months 1..(MIN_TRAIN_MONTHS + k - 1) and validates on
# the next month. With MIN_TRAIN_MONTHS = 3: first fold trains Jan-Mar,
# validates Apr; last fold trains Jan-Nov, validates Dec -> 9 folds.
# ------------------------------------------------------------------
MIN_TRAIN_MONTHS = 3

# Early stopping (GBMs / NN): the LAST N days of each training window,
# not a random slice, so no future-to-past leakage inside a fold.
EARLY_STOP_DAYS = 14

# ------------------------------------------------------------------
# Columns that are NEVER features
# ------------------------------------------------------------------
NON_FEATURES = [
    "ride_id",                                   # identifier
    "started_at", "ended_at",                    # used for splitting only
    "trip_hour",                                 # weather join key
    "start_station_name", "start_station_id",    # identifiers (not encoded)
    "end_station_name", "end_station_id",
    "start_lat", "start_lng", "end_lat", "end_lng",  # summarised elsewhere
    "geoid",                                     # ACS join key
    "wind_speed_ms",                             # duplicate of wind_speed_kmh
    TARGET,
]

# ------------------------------------------------------------------
# Feature groups (RQ2 adds these step by step)
# ------------------------------------------------------------------
FEATURE_GROUPS = {
    # month excluded: under the expanding window the validation month is never
    # in the training window, so month cannot be learned in cross-validation.
    # Seasonal variation enters through the weather features (contextual).
    "temporal":    ["hour_of_day", "day_of_week", "is_weekend"],
    "spatial":     ["distance_km", "station_density", "distance_to_subway_km"],
    "behavioural": ["duration_min", "speed_kmh", "rideable_type"],
    "contextual":  ["temp_c", "humidity_pct", "precip_mm", "wind_speed_kmh",
                    "B19013_001E", "B01003_001E", "boroname"],
}

# RQ2: cumulative feature sets, added by meaning:
# temporal -> + spatial -> + behavioural -> + contextual
RQ2_STEPS = [
    ["temporal"],
    ["temporal", "spatial"],
    ["temporal", "spatial", "behavioural"],
    ["temporal", "spatial", "behavioural", "contextual"],
]

# RQ1 baseline feature set (the same for every model): temporal only
BASELINE_GROUPS = RQ2_STEPS[0]

# Columns needing special encoding
CATEGORICAL = ["rideable_type", "boroname"]          # one-hot for LR/NN
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]          # day_of_week -> 0..6


def features_for(groups: list[str]) -> list[str]:
    """Flat list of feature columns for a list of group names."""
    return [col for g in groups for col in FEATURE_GROUPS[g]]
