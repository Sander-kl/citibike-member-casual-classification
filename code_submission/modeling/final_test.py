"""
Final test: train on all of 2024, score ONCE on the 2025 test period.

Run this only when every choice is final (models, settings, features).
The test set is used once; nothing may be changed afterwards because of it.

Run from the repo root:
    - server (normal):   sbatch jobs/final_test.sh
    - terminal:          python modeling/final_test.py
    - dry run first:     DRY_RUN=1 python modeling/final_test.py
      (2% of the data, checks that everything works; prints NO scores)

Per model and feature set, the same four steps as in run_cv.py:
    1. fit on Jan 1 - Dec 17 2024     (GBMs / NN: early stopping on 'inner')
    2. choose threshold on the inner slice (Dec 18 - 31 2024)
    3. refit on all of 2024           (same settings / number of trees)
    4. score the test period          (2025-01-01 up to TEST_END in config.py)

Output (full run):
    outputs/tables/final_test_results.csv
        one row per model x feature set, saved IMMEDIATELY after each run.
        A restart skips everything already in this file.
    outputs/tables/final_test_monthly.csv
        F1 / PR-AUC / ROC-AUC per test month, full feature set
    outputs/tables/predictions_test/<model>__<feature set>.parquet
        per test trip: row number in load_test(), true label, probability,
        prediction (full feature set only; for a later error analysis)
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% settings
import os
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
DRY_FRAC = 0.02
MODELS = ["majority", "logreg", "tree", "forest", "xgboost", "lightgbm", "nn"]
SAVE_PREDICTIONS_FOR = "temporal+spatial+behavioural+contextual"   # full set
TRAIN_EVAL_MAX = 500_000          # training rows scored for the overfitting check

# %% imports
import time
import warnings

import numpy as np
import pandas as pd

from config import RQ2_STEPS, SEED, TABLE_DIR, TEST_START, TEST_END
from prepare_data import load_train, load_test, build_xy
from folds import make_final_split
from models import Model
from evaluate import choose_threshold, evaluate

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

# %% output locations (dry run kept apart, and without scores)
tag = "_dryrun" if DRY_RUN else ""
RESULTS = TABLE_DIR / f"final_test_results{tag}.csv"
MONTHLY = TABLE_DIR / f"final_test_monthly{tag}.csv"
PRED_DIR = TABLE_DIR / f"predictions_test{tag}"
PRED_DIR.mkdir(parents=True, exist_ok=True)
print(f"{'DRY RUN (no scores shown or saved)' if DRY_RUN else 'FINAL TEST'}")
print(f"results -> {RESULTS}")
print(f"test period: {TEST_START} up to (not incl.) {TEST_END}")

# %% load data
train = load_train()
test = load_test()
if DRY_RUN:
    train = (train.groupby(train["started_at"].dt.month, group_keys=False)
                  .sample(frac=DRY_FRAC, random_state=SEED)
                  .sort_values("started_at", kind="stable").reset_index(drop=True))
    test = (test.sample(frac=DRY_FRAC, random_state=SEED)
                .sort_values("started_at", kind="stable").reset_index(drop=True))

split = make_final_split(train["started_at"])
print(f"train: {len(train):,} trips (fit {len(split['fit']):,} | inner {len(split['inner']):,})")
print(f"test:  {len(test):,} trips, {test['started_at'].min()} .. {test['started_at'].max()}")

rng = np.random.default_rng(SEED)
train_eval_rows = (np.sort(rng.choice(split["full"], TRAIN_EVAL_MAX, replace=False))
                   if len(split["full"]) > TRAIN_EVAL_MAX else split["full"])


# %% helpers
def align_categories(X_train: pd.DataFrame, X_test: pd.DataFrame) -> pd.DataFrame:
    """
    Give the test categoricals exactly the training categories, in the same order.
    Train and test come from different files, so their category lists can differ;
    integer codes (sklearn trees, XGBoost) would then mean different things.
    A test value never seen in training becomes missing (and is filled per model).
    """
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("train and test have different feature columns")
    X_test = X_test.copy()
    for c in X_train.columns:
        if isinstance(X_train[c].dtype, pd.CategoricalDtype):
            before = X_test[c].notna().sum()
            X_test = X_test.assign(**{c: pd.Categorical(
                X_test[c].astype(object), categories=X_train[c].cat.categories)})
            lost = before - X_test[c].notna().sum()
            if lost:
                print(f"  note: {lost:,} test values of '{c}' not seen in training -> missing")
    return X_test


# %% what is already done (so a restart continues where it stopped)
done = set()
if RESULTS.exists():
    r = pd.read_csv(RESULTS)
    done = set(zip(r["model"], r["feature_set"]))
print(f"{len(done)} of {len(RQ2_STEPS) * len(MODELS)} runs already done\n")

# %% the loop

for groups in RQ2_STEPS:
    set_name = "+".join(groups)
    X_tr, y_tr = build_xy(train, groups, encoding="tree")
    X_te, y_te = build_xy(test, groups, encoding="tree")
    X_te = align_categories(X_tr, X_te)

    for name in MODELS:
        if (name, set_name) in done:
            continue
        t0 = time.perf_counter()

        # 1. fit (+ early stopping on the inner slice)
        m = Model(name).fit(X_tr.iloc[split["fit"]], y_tr[split["fit"]],
                            X_tr.iloc[split["inner"]], y_tr[split["inner"]])
        # 2. threshold on the inner slice
        threshold = choose_threshold(y_tr[split["inner"]],
                                     m.predict_proba(X_tr.iloc[split["inner"]]))
        # 3. refit on all of 2024
        m.refit(X_tr.iloc[split["full"]], y_tr[split["full"]])
        # 4. score the test period (once)
        p_te = m.predict_proba(X_te)
        scores = evaluate(y_te, p_te, threshold)
        train_scores = evaluate(y_tr[train_eval_rows],
                                m.predict_proba(X_tr.iloc[train_eval_rows]), threshold)
        seconds = time.perf_counter() - t0

        row = {"model": name, "feature_set": set_name, "n_features": X_tr.shape[1],
               "train_trips": len(split["full"]), "test_trips": len(y_te),
               "threshold": threshold, "best_iteration": m.best_iteration,
               "seconds": round(seconds, 1)}
        if not DRY_RUN:
            row.update(scores)
            row.update({"train_f1": train_scores["f1"],
                        "train_pr_auc": train_scores["pr_auc"],
                        "train_roc_auc": train_scores["roc_auc"]})
        # append one row immediately (header only for a new file)
        pd.DataFrame([row]).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)

        if set_name == SAVE_PREDICTIONS_FOR and name != "majority" and not DRY_RUN:
            pd.DataFrame({
                "row": np.arange(len(y_te), dtype="int32"),
                "y": y_te.astype("int8"),
                "p": p_te.astype("float32"),
                "pred": (p_te >= threshold).astype("int8"),
            }).to_parquet(PRED_DIR / f"{name}__{set_name}.parquet", index=False)

        if DRY_RUN:
            print(f"{name:<9} {set_name:<42} ok  {seconds:6.1f}s")
        else:
            print(f"{name:<9} {set_name:<42} t={threshold:.2f}  F1={scores['f1']:.3f}  "
                  f"PR-AUC={scores['pr_auc']:.3f}  ROC-AUC={scores['roc_auc']:.3f}  "
                  f"{seconds:6.1f}s")

print("\nAll runs done.")

# %% scores per test month (full feature set, from the saved predictions)
if not DRY_RUN:
    months = test["started_at"].dt.to_period("M").astype(str).to_numpy()
    rows = []
    for name in MODELS:
        path = PRED_DIR / f"{name}__{SAVE_PREDICTIONS_FOR}.parquet"
        if not path.exists():
            continue
        pr = pd.read_parquet(path)
        thr_row = pd.read_csv(RESULTS).query("model == @name and feature_set == @SAVE_PREDICTIONS_FOR")
        thr = float(thr_row["threshold"].iloc[0])
        for mo in np.unique(months):
            sel = months[pr["row"].to_numpy()] == mo
            s = evaluate(pr["y"].to_numpy()[sel], pr["p"].to_numpy()[sel], thr)
            rows.append({"model": name, "month": mo, "n": int(sel.sum()),
                         "casual_share": s["casual_share"], "f1": s["f1"],
                         "pr_auc": s["pr_auc"], "roc_auc": s["roc_auc"]})
    pd.DataFrame(rows).to_csv(MONTHLY, index=False)
    print(f"monthly scores -> {MONTHLY}")

# %% summary
r = pd.read_csv(RESULTS)
cols = ["model", "feature_set", "threshold", "seconds"]
if not DRY_RUN:
    cols = ["model", "feature_set", "f1", "precision", "recall", "pr_auc", "roc_auc",
            "train_pr_auc", "threshold"]
pd.set_option("display.width", 200)
print(r[cols].round(3).to_string(index=False))
