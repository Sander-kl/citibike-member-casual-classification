"""
Check the expanding-window folds before any model is trained.

Run from the repo root:
    - interactive window: run the cells from top to bottom
    - terminal:           python modeling/check_folds.py

For every fold (and the final split) it prints and saves:
    - the exact first/last date of fit, inner and validation
    - number of trips and casual share in each group

and it stops with an error if:
    - groups overlap, or are not in time order (fit < inner < val)
    - full is not exactly fit + inner
    - a validation group is not exactly one calendar month
    - a group is empty

Output: outputs/tables/folds_overview.csv  (usable as a thesis table)
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% imports
import numpy as np
import pandas as pd

from config import TARGET, TABLE_DIR
from prepare_data import load_train
from folds import make_folds, make_final_split

# %% load only the date and the target (fast)
train = load_train(columns=[])
dates = train["started_at"]
y = train[TARGET].to_numpy()
print(f"loaded {len(train):,} trips")

# %% build the folds
folds = make_folds(dates)
final = make_final_split(dates)
print(f"{len(folds)} folds + final split")


# %% checks and overview
def describe(rows: np.ndarray) -> dict:
    """First/last date, trip count and casual share of a group of rows."""
    return {
        "first": dates.iloc[rows[0]].date(),
        "last": dates.iloc[rows[-1]].date(),
        "trips": len(rows),
        "casual": round(float(y[rows].mean()), 3),
    }


def check(f: dict) -> None:
    """Assert non-empty groups, full == fit + inner, time order, one val month."""
    name = f"fold {f['fold']}"
    groups = ["fit", "inner", "full"] + (["val"] if "val" in f else [])
    for g in groups:
        assert len(f[g]) > 0, f"{name}: '{g}' is empty"

    # full == fit + inner, nothing more, nothing less
    assert np.array_equal(f["full"], np.concatenate([f["fit"], f["inner"]])), \
        f"{name}: full is not exactly fit + inner"

    # time order and no overlap (rows are sorted by date)
    assert f["fit"][-1] < f["inner"][0], f"{name}: fit and inner overlap"
    if "val" in f:
        assert f["full"][-1] < f["val"][0], f"{name}: training and validation overlap"
        months = dates.iloc[f["val"]].dt.month.unique()
        assert list(months) == [f["val_month"]], \
            f"{name}: validation is not exactly month {f['val_month']}"


rows = []
for f in folds + [final]:
    check(f)
    row = {"fold": f["fold"], "train_months": f["train_months"],
           "val_month": f["val_month"]}
    for g in ("fit", "inner", "val"):
        if g in f:
            row.update({f"{g}_{k}": v for k, v in describe(f[g]).items()})
    row["full_trips"] = len(f["full"])
    rows.append(row)

overview = pd.DataFrame(rows)
# the final split has no validation month: keep whole numbers despite the gap
overview[["val_month", "val_trips"]] = overview[["val_month", "val_trips"]].astype("Int64")
print("All checks passed.\n")

# %% print a readable version
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
show = overview[[
    "fold", "fit_first", "fit_last", "inner_first", "inner_last",
    "val_month", "full_trips", "inner_casual", "val_trips", "val_casual",
]]
print(show.to_string(index=False))

# %% save
out = TABLE_DIR / "folds_overview.csv"
overview.to_csv(out, index=False)
print(f"\nsaved -> {out}")
