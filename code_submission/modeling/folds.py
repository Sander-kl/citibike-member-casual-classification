"""
Expanding-window folds over 2024.

Module: imported by check_folds.py, tune.py, run_cv.py, final_test.py and
interpretability.py. To inspect the folds, run check_folds.py.

For every fold it returns four groups of ROW NUMBERS (not copies of the data):

    fit    : training window minus the last EARLY_STOP_DAYS days
    inner  : the last EARLY_STOP_DAYS days of the training window
             -> early stopping and threshold choice
    full   : fit + inner -> the refit
    val    : the next month -> the fold's score

With MIN_TRAIN_MONTHS = 3 and EARLY_STOP_DAYS = 14:
    fold 1: fit Jan 1 - Mar 17 | inner Mar 18 - 31 | val April
    ...
    fold 9: fit Jan 1 - Nov 16 | inner Nov 17 - 30 | val December

make_final_split() gives the same groups for the final test:
    fit Jan 1 - Dec 17 | inner Dec 18 - 31 | full = all of 2024
(the 2025 test set itself comes from prepare_data.load_test).

The data must be sorted by started_at (prepare_data does this).
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% imports
import numpy as np
import pandas as pd

from config import MIN_TRAIN_MONTHS, EARLY_STOP_DAYS


# %% helpers
def _rows(mask) -> np.ndarray:
    """Row numbers where mask is True."""
    return np.flatnonzero(np.asarray(mask))


def _split_window(dates: pd.Series, window_end: pd.Timestamp) -> dict:
    """
    Split the training window [start of data, window_end) into fit / inner / full.
    window_end is exclusive: the first moment that is NOT training data.
    """
    inner_start = window_end - pd.Timedelta(days=EARLY_STOP_DAYS)
    return {
        "fit":   _rows(dates < inner_start),
        "inner": _rows((dates >= inner_start) & (dates < window_end)),
        "full":  _rows(dates < window_end),
        "inner_start": inner_start,
    }


# %% folds
def make_folds(dates: pd.Series) -> list[dict]:
    """
    Expanding-window folds for one calendar year of data.

    dates : the started_at column (sorted).
    Returns a list of dicts, one per fold.
    """
    year = int(dates.iloc[0].year)
    if not (dates.dt.year == year).all():
        raise ValueError("make_folds expects data from a single calendar year")

    folds = []
    for k, val_month in enumerate(range(MIN_TRAIN_MONTHS + 1, 13), start=1):
        val_start = pd.Timestamp(year, val_month, 1)
        val_end = val_start + pd.offsets.MonthBegin(1)

        fold = _split_window(dates, window_end=val_start)
        fold.update({
            "fold": k,
            "train_months": f"1-{val_month - 1}",
            "val_month": val_month,
            "val": _rows((dates >= val_start) & (dates < val_end)),
        })
        folds.append(fold)
    return folds


def make_final_split(dates: pd.Series) -> dict:
    """Fit / inner / full over the whole year, for the final test."""
    year = int(dates.iloc[0].year)
    split = _split_window(dates, window_end=pd.Timestamp(year + 1, 1, 1))
    split.update({"fold": "final", "train_months": "1-12", "val_month": None})
    return split
