"""
Data preparation for the modelling pipeline.

Two ways to use this file:

1. As a module (every later script does this):
       from prepare_data import load_train, load_test, build_xy

2. As a script, to run the sanity checks. Always from the repo root:
       - interactive window: run the cells from top to bottom
       - terminal:           python modeling/prepare_data.py

What happens HERE (deterministic, nothing is "learned" from the data):
  - load only the columns that are needed
  - apply the 2025 test cutoff (config.TEST_START .. TEST_END)
  - day_of_week -> 0..6 (Monday = 0), is_weekend -> 0/1
  - missingness indicators (<col>_missing) for features that can be NaN
  - categorical columns: kept as category (trees) or one-hot (linear / NN)

What does NOT happen here, on purpose (it must be fitted per fold, on the
training months only, to avoid leakage):
  - imputation of missing values
  - scaling
  - threshold choice
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% imports
import numpy as np
import pandas as pd

from config import (
    TRAIN_PATH, TEST_PATH, TARGET, TEST_START, TEST_END,
    FEATURE_GROUPS, CATEGORICAL, DAY_ORDER, TABLE_DIR, features_for,
)

# %% fixed column lists
ALL_FEATURES = [c for cols in FEATURE_GROUPS.values() for c in cols]

# Needed besides the features: the timestamp for the time splits + the target
EXTRA_COLS = ["started_at", TARGET]

# Features that can be missing by design (see data_preparation/):
#   speed_kmh       : duration < 3 min or > 35 km/h set to NaN
#   distance_km     : missing end coordinates
#   station_density, distance_to_subway_km, ACS, boroname :
#                     stations not in the 2024 lookup tables (new in 2025)
#   B19013_001E     : also no published income for zero-population tracts
# These get a <col>_missing indicator whenever they are in the feature set.
#
# Weather is NOT on this list: 2024 gaps were interpolated and the test
# cutoff (TEST_END) removes the 2025 trips without weather, so weather is
# never missing. main() checks this for both train and test.
CAN_BE_MISSING = [
    "speed_kmh", "distance_km", "station_density", "distance_to_subway_km",
    "B19013_001E", "B01003_001E", "boroname",
]


# %% loading
# ------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------
def _load(path, columns=None) -> pd.DataFrame:
    """Read the timestamp, target and the requested features, then recode."""
    cols = EXTRA_COLS + (columns if columns is not None else ALL_FEATURES)
    df = pd.read_parquet(path, columns=list(dict.fromkeys(cols)))
    return _clean(df)


def load_train(columns=None) -> pd.DataFrame:
    """All of 2024. `columns`: feature columns to load (default: all)."""
    return _load(TRAIN_PATH, columns)


def load_test(columns=None) -> pd.DataFrame:
    """2025 test set, restricted to TEST_START <= started_at < TEST_END."""
    df = _load(TEST_PATH, columns)
    mask = (df["started_at"] >= TEST_START) & (df["started_at"] < TEST_END)
    return df.loc[mask].reset_index(drop=True)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fixed, deterministic recoding. Identical for train and test."""
    df = df.sort_values("started_at").reset_index(drop=True)

    if "day_of_week" in df:
        df["day_of_week"] = (
            df["day_of_week"].astype(str).map({d: i for i, d in enumerate(DAY_ORDER)})
        )
        if df["day_of_week"].isna().any():
            raise ValueError("day_of_week contains values outside Monday..Sunday")
        df["day_of_week"] = df["day_of_week"].astype("int8")

    if "is_weekend" in df:
        df["is_weekend"] = df["is_weekend"].astype("int8")

    df[TARGET] = df[TARGET].astype("int8")
    return df


# %% feature matrix
# ------------------------------------------------------------------
# Feature matrix
# ------------------------------------------------------------------
def build_xy(df: pd.DataFrame, groups: list[str], encoding: str = "tree"):
    """
    Build X and y for a list of feature groups.

    encoding="tree"   : categoricals stay pandas 'category'
                        (LightGBM / XGBoost handle them natively)
    encoding="onehot" : categoricals become 0/1 columns, first level dropped
                        (Logistic Regression, NN, and sklearn trees)

    Missing values are LEFT as NaN; imputation happens per fold.
    """
    if encoding not in ("tree", "onehot"):
        raise ValueError("encoding must be 'tree' or 'onehot'")

    feats = features_for(groups)
    missing_cols = [c for c in feats if c not in df.columns]
    if missing_cols:
        raise KeyError(f"Columns not loaded: {missing_cols}")

    X = df[feats].copy()

    # Missingness indicators, always for the same columns (train = test)
    for col in feats:
        if col in CAN_BE_MISSING:
            X[f"{col}_missing"] = X[col].isna().astype("int8")

    cats = [c for c in CATEGORICAL if c in feats]
    if encoding == "onehot" and cats:
        X = pd.get_dummies(X, columns=cats, drop_first=True, dtype="int8",
                           dummy_na=False)

    y = df[TARGET].to_numpy()
    return X, y


# %% sanity checks
# ------------------------------------------------------------------
# Sanity checks (run this file as a script)
# ------------------------------------------------------------------
def _report(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Print size, period, class share and missing values; return per-month counts."""
    print(f"\n=== {name} ===")
    print(f"rows: {len(df):,}")
    print(f"period: {df['started_at'].min()}  ->  {df['started_at'].max()}")
    print(f"casual share: {df[TARGET].mean():.3f}")

    nan = df[ALL_FEATURES].isna().mean().mul(100)
    nan = nan[nan > 0].sort_values(ascending=False)
    print("missing values (% of rows):")
    print("  none" if nan.empty else nan.round(3).to_string())

    monthly = (df.groupby(df["started_at"].dt.month)[TARGET]
                 .agg(trips="size", casual_share="mean"))
    monthly.index.name = "month"
    print("per month:")
    print(monthly.round(3).to_string())
    return monthly.assign(dataset=name)


def main() -> None:
    """Sanity checks on train and test; writes data_summary_per_month.csv."""
    train = load_train()
    test = load_test()

    summary = pd.concat([_report("train 2024", train),
                         _report(f"test 2025 ({TEST_START} .. < {TEST_END})", test)])
    out = TABLE_DIR / "data_summary_per_month.csv"
    summary.to_csv(out)
    print(f"\nsaved -> {out}")

    # Hard checks: these must hold, otherwise stop
    assert train["started_at"].dt.year.eq(2024).all(), "train contains non-2024 trips"
    assert test["started_at"].max() < pd.Timestamp(TEST_END), "test cutoff not applied"
    assert set(np.unique(train[TARGET])) <= {0, 1}, "target is not 0/1"
    weather = FEATURE_GROUPS["contextual"][:4]
    assert train[weather].isna().sum().sum() == 0, "train has missing weather"
    assert test[weather].isna().sum().sum() == 0, "test still has missing weather"

    # Shape of X for every RQ2 step, both encodings, and train/test column match
    from config import RQ2_STEPS
    print("\nfeature matrices (train):")
    for groups in RQ2_STEPS:
        for enc in ("tree", "onehot"):
            Xtr, _ = build_xy(train, groups, enc)
            Xte, _ = build_xy(test, groups, enc)
            assert list(Xtr.columns) == list(Xte.columns), \
                f"train/test columns differ for {groups} ({enc})"
            print(f"  {'+'.join(groups):<45} {enc:<7} {Xtr.shape[1]:>3} columns")

    print("\nAll checks passed.")


# %% run the checks
if __name__ == "__main__":
    main()
