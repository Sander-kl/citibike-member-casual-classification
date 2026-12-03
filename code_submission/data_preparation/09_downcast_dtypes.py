"""
Step 09 - Downcast column types to save memory.

Makes the train and test files small enough to model on, without changing
values beyond float32 rounding. The types are decided on the TRAIN data only,
and the test data follows them. Steps:
1. Downcasts column by column:
   - int64            -> smallest int that fits (int8/16/32)
   - float64          -> float32 (checked: max abs change is reported)
   - low-cardinality  -> category, with the SAME categories in train and test
     object/strings      (fixed from train; so the codes mean the same thing
                          in both files)
   - member_casual    -> int8 target (casual = 1, member = 0)
   - bool             -> kept as bool (already 1 byte)
   - datetimes        -> kept as datetime64 (needed for the time-based splits)
   - high-cardinality -> left as string (e.g. ride_id); drop these before
     strings             modelling anyway
2. Verifies nothing changed beyond float32 rounding.
3. Writes *_downcast.parquet next to the originals and prints memory
   before/after plus a per-column report. Nothing is overwritten.

Input:   Combined_data/train_2024_full_features.parquet   (step 07)
         Combined_data/test_2025_full_features.parquet    (step 08)
Output:  Combined_data/train_2024_full_features_downcast.parquet
         Combined_data/test_2025_full_features_downcast.parquet
         (these two files are the input of all modelling scripts)
Run:     python data_preparation/09_downcast_dtypes.py   (from the repo root)
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("Combined_data")
TRAIN_IN = DATA_DIR / "train_2024_full_features.parquet"
TEST_IN = DATA_DIR / "test_2025_full_features.parquet"

TARGET = "member_casual"
POSITIVE_CLASS = "casual"      # minority class = 1, matching casual-class F1

# A string column becomes 'category' if it has at most this many unique values.
# Station names/ids (~2,000 unique) qualify; ride_id (millions) does not.
MAX_CATEGORIES = 5_000

# Columns never converted to category even if cardinality is low enough.
KEEP_AS_IS = {"ride_id"}


def mem_mb(df: pd.DataFrame) -> float:
    """Memory use of a DataFrame in MB (deep, so strings are counted)."""
    return df.memory_usage(deep=True).sum() / 1024**2


def plan_dtypes(train: pd.DataFrame) -> dict:
    """Decide target dtypes from the TRAIN data only (test must follow train)."""
    plan = {}
    for col in train.columns:
        s = train[col]

        if col == TARGET:
            plan[col] = ("target", None)

        elif pd.api.types.is_bool_dtype(s):
            plan[col] = ("keep", None)

        elif pd.api.types.is_datetime64_any_dtype(s):
            plan[col] = ("keep", None)

        elif pd.api.types.is_integer_dtype(s):
            plan[col] = ("int", None)  # decided per file below, range-checked

        elif pd.api.types.is_float_dtype(s):
            plan[col] = ("float32", None)

        elif isinstance(s.dtype, pd.CategoricalDtype):
            plan[col] = ("category", list(s.cat.categories))

        elif pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            n_unique = s.nunique(dropna=True)
            if col not in KEEP_AS_IS and n_unique <= MAX_CATEGORIES:
                plan[col] = ("category", sorted(s.dropna().unique().tolist()))
            else:
                plan[col] = ("keep", None)
        else:
            plan[col] = ("keep", None)
    return plan


def smallest_int(s: pd.Series) -> str:
    """Smallest integer dtype that holds the full range of s."""
    lo, hi = s.min(), s.max()
    for t in ("int8", "int16", "int32", "int64"):
        info = np.iinfo(t)
        if lo >= info.min and hi <= info.max:
            return t
    return "int64"


def apply_plan(df: pd.DataFrame, plan: dict, name: str) -> tuple[pd.DataFrame, list]:
    """Convert each column of df as decided in plan; return the new frame and a report."""
    out = df.copy()
    report = []
    for col, (kind, cats) in plan.items():
        if col not in out.columns:
            report.append((col, "MISSING in " + name, "", ""))
            continue
        before = str(out[col].dtype)

        if kind == "target":
            vals = out[col].astype(str).str.lower()
            unexpected = set(vals.unique()) - {"casual", "member"}
            if unexpected:
                raise ValueError(f"{name}: unexpected target values {unexpected}")
            out[col] = (vals == POSITIVE_CLASS).astype("int8")

        elif kind == "int":
            if out[col].isna().any():
                # Nullable ints: keep pandas nullable type but shrink it
                t = smallest_int(out[col].dropna())
                out[col] = out[col].astype(t.capitalize())  # e.g. 'Int16'
            else:
                out[col] = out[col].astype(smallest_int(out[col]))

        elif kind == "float32":
            out[col] = out[col].astype("float32")

        elif kind == "category":
            unseen = set(out[col].dropna().unique()) - set(cats)
            if unseen:
                # Values in test that never appear in train (e.g. new stations
                # opened in 2025). Keep them as extra categories at the END so
                # the train codes stay identical; report how many rows.
                n_rows = out[col].isin(unseen).sum()
                report.append((col, f"{len(unseen)} unseen values in {name}",
                               f"{n_rows:,} rows", ""))
                cats = list(cats) + sorted(unseen)
            out[col] = pd.Categorical(out[col], categories=cats)

        after = str(out[col].dtype)
        if before != after:
            report.append((col, before, "->", after))
    return out, report


def verify(original: pd.DataFrame, new: pd.DataFrame, name: str) -> None:
    """Check values survived the conversion."""
    print(f"\nVerification ({name}):")
    worst = []
    for col in original.columns:
        a, b = original[col], new[col]
        if col == TARGET:
            ok = ((a.astype(str).str.lower() == POSITIVE_CLASS).astype("int8")
                  .values == b.values).all()
        elif pd.api.types.is_float_dtype(a):
            diff = np.nanmax(np.abs(a.to_numpy(dtype="float64")
                                    - b.to_numpy(dtype="float64")))
            same_nan = (a.isna().values == b.isna().values).all()
            worst.append((col, diff))
            ok = same_nan
        else:
            ok = a.astype("object").fillna("<NA>").equals(
                b.astype("object").fillna("<NA>"))
        if not ok:
            raise AssertionError(f"{name}: column '{col}' changed after downcast")
    print("  all non-float columns identical, NaN pattern preserved")
    if worst:
        worst.sort(key=lambda x: -x[1])
        print("  largest float32 rounding (max abs change):")
        for col, d in worst[:8]:
            print(f"    {col:<30} {d:.6g}")


def process(path: Path, plan: dict, name: str) -> None:
    """Downcast one file, verify it and save it as *_downcast.parquet."""
    df = pd.read_parquet(path)
    m0 = mem_mb(df)
    new, report = apply_plan(df, plan, name)
    m1 = mem_mb(new)

    print(f"\n=== {name}: {path.name} ===")
    print(f"rows: {len(df):,}   memory: {m0:,.0f} MB -> {m1:,.0f} MB "
          f"({100 * (1 - m1 / m0):.0f}% smaller)")
    for r in report:
        print("  ", *r)

    verify(df, new, name)

    out_path = path.with_name(path.stem + "_downcast.parquet")
    new.to_parquet(out_path, index=False)
    print(f"  saved -> {out_path}")


def main() -> None:
    train = pd.read_parquet(TRAIN_IN)
    plan = plan_dtypes(train)
    del train

    process(TRAIN_IN, plan, "train")
    if TEST_IN.exists():
        process(TEST_IN, plan, "test")
    else:
        print(f"\n(test file not found at {TEST_IN}, skipped)")

    print("\nLeft as string (drop or ignore before modelling):",
          [c for c, (k, _) in plan.items()
           if k == "keep" and c not in (TARGET,)
           and not c.startswith(("started", "ended"))])


if __name__ == "__main__":
    main()
