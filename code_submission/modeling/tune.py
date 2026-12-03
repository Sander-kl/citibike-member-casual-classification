"""
Hyperparameter tuning: exhaustive grid search per model.

Every combination in GRID runs through the SAME validation as run_cv.py:
the nine expanding-window folds, threshold + early stopping on the inner
slice, refit, score on the validation month. Only on the full feature set
and on a sample (SAMPLE_FRAC, default 10% per month), to keep it feasible.
The winner per model = the combination with the highest mean validation F1.

Run from the repo root. Three ways to use it:

    python modeling/tune.py list        -> show every combination + its number
    python modeling/tune.py 7           -> run combination 7 only
                                               (GPU4EDU job array: one per job)
    python modeling/tune.py all         -> run every combination in turn
                                               (sequential; slow)
    python modeling/tune.py summary     -> combine the results, pick the
                                               winners, write best_params.json

Output:
    outputs/tables/tuning[_sample10]/combo_<nn>.csv   one file per combination,
        9 rows (one per fold); a finished combination is skipped on a rerun
    outputs/tables/tuning_summary[_sample10].csv      mean +- std per combination
    outputs/tables/best_params.json                   the winners; from then on
        models.py (and so run_cv.py) uses these settings automatically

The 2025 test set is never touched here.
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% settings
SAMPLE_FRAC = 0.10                 # share of every month used for tuning
TRAIN_EVAL_MAX = 500_000           # training score on at most this many trips

# The grid: per model, every combination of these values is tried.
# Values not listed here stay at their fixed setting in models.py.
GRID = {
    "logreg":   {"C": [0.01, 0.1, 1.0, 10.0]},
    "tree":     {"max_depth": [10, 20, None], "min_samples_leaf": [50, 200, 1000]},
    "forest":   {"min_samples_leaf": [20, 50, 200], "max_features": ["sqrt", 0.5]},
    "xgboost":  {"max_depth": [4, 6, 8], "min_child_weight": [1, 10, 50]},
    "lightgbm": {"num_leaves": [15, 31, 63], "min_child_samples": [100, 500, 2000]},
    "nn":       {"hidden": [[128, 64], [256, 128]], "lr": [1e-3, 3e-4],
                 "dropout": [0.2, 0.4]},
}

# %% imports
import itertools
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

from config import RQ2_STEPS, SEED, TABLE_DIR, TARGET
from prepare_data import load_train, build_xy
from folds import make_folds
from models import Model, TUNED_PARAMS_PATH, resolve_device
from evaluate import choose_threshold, evaluate

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

# a job script can override the sample: SAMPLE_FRAC=0.05 python ... tune.py 3
if "SAMPLE_FRAC" in os.environ:
    _v = os.environ["SAMPLE_FRAC"].strip().lower()
    SAMPLE_FRAC = None if _v in ("full", "none", "1", "1.0") else float(_v)

FEATURE_SET = RQ2_STEPS[-1]                     # full feature set only
SET_NAME = "+".join(FEATURE_SET)
TAG = "" if SAMPLE_FRAC is None else f"_sample{int(round(SAMPLE_FRAC * 100))}"
OUT_DIR = TABLE_DIR / f"tuning{TAG}"
SUMMARY = TABLE_DIR / f"tuning_summary{TAG}.csv"


# %% the combinations, numbered 0 .. N-1 in a fixed order (45 in total)
COMBOS = []
for name, grid in GRID.items():
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        COMBOS.append((name, dict(zip(keys, values))))


# %% one combination through all folds
def run_combo(i: int, df: pd.DataFrame, X: pd.DataFrame, y: np.ndarray, folds: list) -> None:
    """Run combination i through all folds; one CSV row per fold (val and train scores)."""
    name, params = COMBOS[i]
    out = OUT_DIR / f"combo_{i:02d}.csv"
    if out.exists() and len(pd.read_csv(out)) == len(folds):
        print(f"combo {i:02d} {name} {params}: already done, skipped", flush=True)
        return

    rows = []
    for f in folds:
        t0 = time.perf_counter()
        # use_tuned=False: always start from the defaults, never from an earlier tuning
        m = Model(name, params=params, use_tuned=False)
        m.fit(X.iloc[f["fit"]], y[f["fit"]], X.iloc[f["inner"]], y[f["inner"]])
        threshold = choose_threshold(y[f["inner"]], m.predict_proba(X.iloc[f["inner"]]))
        m.refit(X.iloc[f["full"]], y[f["full"]])
        scores = evaluate(y[f["val"]], m.predict_proba(X.iloc[f["val"]]), threshold)

        rng = np.random.default_rng(SEED)
        tr = f["full"] if len(f["full"]) <= TRAIN_EVAL_MAX else \
            np.sort(rng.choice(f["full"], TRAIN_EVAL_MAX, replace=False))
        train = evaluate(y[tr], m.predict_proba(X.iloc[tr]), threshold)
        seconds = time.perf_counter() - t0

        rows.append({
            "combo": i, "model": name, "params": json.dumps(params),
            "fold": f["fold"], "val_month": f["val_month"],
            "threshold": threshold, "f1": scores["f1"], "pr_auc": scores["pr_auc"],
            "roc_auc": scores["roc_auc"], "train_f1": train["f1"],
            "train_pr_auc": train["pr_auc"], "best_iteration": m.best_iteration,
            "seconds": round(seconds, 1),
        })
        print(f"combo {i:02d} {name:<9} {json.dumps(params):<48} fold {f['fold']}  "
              f"F1={scores['f1']:.3f}  PR-AUC={scores['pr_auc']:.3f} "
              f"(train {train['pr_auc']:.3f})  {seconds:6.1f}s", flush=True)

    # written only when all folds are done: a half-finished combination reruns whole
    pd.DataFrame(rows).to_csv(out, index=False)


def load_data():
    """Load 2024 (optionally a per-month sample), build X/y and the folds."""
    df = load_train()
    if SAMPLE_FRAC is not None:
        df = (df.groupby(df["started_at"].dt.month, group_keys=False)
                .sample(frac=SAMPLE_FRAC, random_state=SEED)
                .sort_values("started_at", kind="stable")
                .reset_index(drop=True))
    X, y = build_xy(df, FEATURE_SET, encoding="tree")
    folds = make_folds(df["started_at"])
    print(f"{len(df):,} trips | feature set: {SET_NAME} | {len(folds)} folds | "
          f"device: {resolve_device()}", flush=True)
    return df, X, y, folds


# %% summary: combine, pick the winners, write best_params.json
def summary() -> None:
    """Combine the combo files, pick the best mean F1 per model, write best_params.json."""
    files = sorted(OUT_DIR.glob("combo_*.csv"))
    if not files:
        print(f"No results in {OUT_DIR} yet.")
        return
    r = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    done = set(r["combo"])
    missing = [i for i in range(len(COMBOS)) if i not in done]
    if missing:
        print(f"WARNING: {len(missing)} combination(s) not finished: {missing}")

    s = (r.groupby(["model", "combo", "params"])
          .agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"),
               pr_auc_mean=("pr_auc", "mean"), train_pr_auc_mean=("train_pr_auc", "mean"),
               folds=("fold", "count"), minutes=("seconds", lambda x: x.sum() / 60))
          .reset_index()
          .sort_values(["model", "f1_mean"], ascending=[True, False]))
    s["winner"] = s.groupby("model")["f1_mean"].rank(ascending=False, method="first") == 1
    s.round(4).to_csv(SUMMARY, index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print(s.round(3).to_string(index=False))

    best = {row.model: json.loads(row.params) for row in s[s["winner"]].itertuples()}
    best_complete = {m: p for m, p in best.items()
                     if not any(COMBOS[i][0] == m for i in missing)}
    TUNED_PARAMS_PATH.write_text(json.dumps(best_complete, indent=2))
    print(f"\nsummary -> {SUMMARY}")
    print(f"winners -> {TUNED_PARAMS_PATH}")
    print(json.dumps(best_complete, indent=2))
    skipped = sorted(set(best) - set(best_complete))
    if skipped:
        print(f"NOT written (still has unfinished combinations): {skipped}")


# %% entry point
if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SLURM_ARRAY_TASK_ID", "list")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if arg == "list":
        for i, (name, params) in enumerate(COMBOS):
            print(f"{i:02d}  {name:<9} {json.dumps(params)}")
        print(f"\n{len(COMBOS)} combinations -> job array: --array=0-{len(COMBOS) - 1}")
    elif arg == "summary":
        summary()
    elif arg == "all":
        _, X, y, folds = load_data()
        for i in range(len(COMBOS)):
            run_combo(i, None, X, y, folds)
        summary()
    else:
        i = int(arg)
        if not 0 <= i < len(COMBOS):
            raise SystemExit(f"combination {i} does not exist (0..{len(COMBOS) - 1})")
        _, X, y, folds = load_data()
        run_combo(i, None, X, y, folds)
