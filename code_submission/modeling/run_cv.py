"""
Cross-validation: every model x every feature set x every fold.

Run from the repo root:
    - interactive window: run the cells from top to bottom
    - terminal:           python modeling/run_cv.py

Use it in two stages:
    1. SAMPLE_FRAC = 0.02 -> quick test on 2% of every month: catches bugs
    2. SAMPLE_FRAC = None -> full run: the results reported in the thesis

SAMPLE_FRAC comes from the settings cell, unless the environment variable
SAMPLE_FRAC is set (the GPU4EDU job scripts do this), so the code itself
never has to be edited on the server:
    SAMPLE_FRAC=0.02 python -u modeling/run_cv.py   -> test run
    SAMPLE_FRAC=full python -u modeling/run_cv.py   -> full run

Per model, feature set and fold it does the four steps:
    1. fit on 'fit'               (GBMs, NN: early stopping on 'inner')
    2. choose threshold on 'inner'
    3. refit on 'full'            (same settings / number of trees / epochs)
    4. score the validation month
and it also scores the training window ('full', at most TRAIN_EVAL_MAX
random trips) with the same threshold: train_* columns. A large gap between
train_* and the validation scores means overfitting.

Output (separate files for the test run and the full run, never mixed):
    outputs/tables/cv_results[_sample2].csv
        one row per model x feature set x fold, saved IMMEDIATELY after
        each run. Restarting skips everything already in this file.
    outputs/tables/predictions[_sample2]/<model>__<feature set>__fold<k>.parquet
        per validation trip: row number, true label, probability, prediction
        (only for the full feature set; used by error_analysis.py)
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% settings
SAMPLE_FRAC = 0.02         # 0.02 = quick test on 2% per month | None = full run
MODELS = ["majority", "logreg", "tree", "forest", "xgboost", "lightgbm", "nn"]
SAVE_PREDICTIONS_FOR = "temporal+spatial+behavioural+contextual"   # full set
TRAIN_EVAL_MAX = 500_000   # training score on at most this many random trips

# a job script can override SAMPLE_FRAC: "full" = all data, a number = that share
import os
if "SAMPLE_FRAC" in os.environ:
    _v = os.environ["SAMPLE_FRAC"].strip().lower()
    SAMPLE_FRAC = None if _v in ("full", "none", "1", "1.0") else float(_v)

# %% imports
import time
import warnings

import numpy as np
import pandas as pd

from config import RQ2_STEPS, SEED, TABLE_DIR
from prepare_data import load_train, build_xy
from folds import make_folds
from models import Model, resolve_device
from evaluate import choose_threshold, evaluate

# LightGBM warns that 'eval_set' will be renamed in a future version: harmless
warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

# %% output locations (test run and full run kept apart)
tag = "" if SAMPLE_FRAC is None else f"_sample{int(SAMPLE_FRAC * 100)}"
RESULTS = TABLE_DIR / f"cv_results{tag}.csv"
PRED_DIR = TABLE_DIR / f"predictions{tag}"
PRED_DIR.mkdir(parents=True, exist_ok=True)
print(f"results     -> {RESULTS}")
print(f"predictions -> {PRED_DIR}")
print(f"device      -> {resolve_device()} (used by xgboost and nn)")
print(f"sample      -> {'full data' if SAMPLE_FRAC is None else f'{SAMPLE_FRAC:.0%} per month'}")

# %% load data (and sample per month for the test run)
df = load_train()
if SAMPLE_FRAC is not None:
    df = (df.groupby(df["started_at"].dt.month, group_keys=False)
            .sample(frac=SAMPLE_FRAC, random_state=SEED)
            .sort_values("started_at", kind="stable")
            .reset_index(drop=True))
folds = make_folds(df["started_at"])
print(f"{len(df):,} trips, {len(folds)} folds")

# %% what is already done (so a restart continues where it stopped)
done = set()
if RESULTS.exists():
    r = pd.read_csv(RESULTS)
    done = set(zip(r["model"], r["feature_set"], r["fold"]))


def save_result(row: dict) -> None:
    """Add one row and rewrite the file (safe even if columns were added later)."""
    new = pd.DataFrame([row])
    if RESULTS.exists():
        new = pd.concat([pd.read_csv(RESULTS), new], ignore_index=True)
    new.to_csv(RESULTS, index=False)


# %% the loop
total = len(RQ2_STEPS) * len(folds) * len(MODELS)
print(f"{len(done)} of {total} runs already done\n")

for groups in RQ2_STEPS:
    set_name = "+".join(groups)
    X, y = build_xy(df, groups, encoding="tree")

    for f in folds:
        for name in MODELS:
            if (name, set_name, f["fold"]) in done:
                continue
            t0 = time.perf_counter()

            # 1. fit (+ early stopping on inner for the GBMs and NN)
            m = Model(name).fit(X.iloc[f["fit"]], y[f["fit"]],
                                X.iloc[f["inner"]], y[f["inner"]])
            # 2. threshold on inner
            threshold = choose_threshold(y[f["inner"]], m.predict_proba(X.iloc[f["inner"]]))
            # 3. refit on fit + inner
            m.refit(X.iloc[f["full"]], y[f["full"]])
            # 4. score the validation month
            p_val = m.predict_proba(X.iloc[f["val"]])
            scores = evaluate(y[f["val"]], p_val, threshold)
            # training score (overfitting check), same threshold
            rng = np.random.default_rng(SEED)
            tr_rows = f["full"] if len(f["full"]) <= TRAIN_EVAL_MAX else \
                np.sort(rng.choice(f["full"], TRAIN_EVAL_MAX, replace=False))
            train = evaluate(y[tr_rows], m.predict_proba(X.iloc[tr_rows]), threshold)
            seconds = time.perf_counter() - t0

            n_iter = getattr(m.est, "n_iter_", None)          # logreg: iterations used
            save_result({
                "model": name, "feature_set": set_name, "n_features": X.shape[1],
                "fold": f["fold"], "val_month": f["val_month"],
                "train_trips": len(f["full"]),
                **scores,
                "train_f1": train["f1"], "train_pr_auc": train["pr_auc"],
                "train_roc_auc": train["roc_auc"],
                "best_iteration": m.best_iteration,
                "logreg_iterations": int(np.max(n_iter)) if n_iter is not None else None,
                "seconds": round(seconds, 1),
            })

            if set_name == SAVE_PREDICTIONS_FOR and name != "majority":
                pd.DataFrame({
                    "row": f["val"].astype("int32"),
                    "y": y[f["val"]].astype("int8"),
                    "p": p_val.astype("float32"),
                    "pred": (p_val >= threshold).astype("int8"),
                }).to_parquet(PRED_DIR / f"{name}__{set_name}__fold{f['fold']}.parquet",
                              index=False)

            print(f"{name:<9} {set_name:<42} fold {f['fold']}  "
                  f"t={threshold:.2f}  F1={scores['f1']:.3f}  "
                  f"PR-AUC={scores['pr_auc']:.3f} (train {train['pr_auc']:.3f})  "
                  f"{seconds:7.1f}s", flush=True)

print("\nAll runs done.")

# %% summary: mean +- std over the folds
r = pd.read_csv(RESULTS)
summary = (r.groupby(["feature_set", "model"], sort=False)
             .agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                  pr_auc_mean=("pr_auc", "mean"), roc_auc_mean=("roc_auc", "mean"),
                  train_pr_auc_mean=("train_pr_auc", "mean"),
                  minutes=("seconds", lambda s: s.sum() / 60))
             .round(3))
print(summary.to_string())
summary.to_csv(TABLE_DIR / f"cv_summary{tag}.csv")
