"""
Threshold choice + metrics.

Module: imported by tune.py, run_cv.py and final_test.py.

    t = choose_threshold(y_inner, p_inner)      # step 2: on the inner slice
    scores = evaluate(y_val, p_val, t)          # step 4: on the validation month

Casual (= 1) is the positive class everywhere, so "F1" means casual-class F1.

Metrics returned by evaluate():
    f1, precision, recall      at the chosen threshold (the main numbers)
    f1_at_05, ...              the same at 0.5, for comparison
    pr_auc, roc_auc            threshold-free: how well casual trips are
                               ranked above member trips
    tp, fp, fn, tn             the confusion matrix (counts)
    casual_share               true share of casual trips in this data
    pred_casual_share          share the model CALLS casual
    n                          number of trips
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% imports
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

# Thresholds tried on the inner slice: 0.05, 0.06, ..., 0.95
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


# %% building blocks
def _counts(y: np.ndarray, pred: np.ndarray) -> dict:
    """Confusion matrix counts. y and pred are 0/1 arrays."""
    y = y.astype(bool)
    pred = pred.astype(bool)
    return {
        "tp": int(np.sum(pred & y)),      # called casual, is casual
        "fp": int(np.sum(pred & ~y)),     # called casual, is member
        "fn": int(np.sum(~pred & y)),     # called member, is casual
        "tn": int(np.sum(~pred & ~y)),    # called member, is member
    }


def _prf(c: dict) -> tuple[float, float, float]:
    """Precision, recall and F1 from confusion counts (0 when undefined)."""
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


# %% threshold choice (step 2, inner slice)
def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """
    Threshold with the highest casual-class F1 on these rows.
    If no threshold gives F1 > 0 (e.g. the majority model), return 0.5.
    """
    best_t, best_f1 = 0.5, 0.0
    for t in THRESHOLDS:
        _, _, f1 = _prf(_counts(y, p >= t))
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


# %% metrics (step 4, validation month)
def evaluate(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """All metrics for one set of predictions. See the module description."""
    c = _counts(y, p >= threshold)
    precision, recall, f1 = _prf(c)
    p05, r05, f05 = _prf(_counts(y, p >= 0.5))

    both_classes = len(np.unique(y)) == 2
    return {
        "threshold": threshold,
        "f1": f1, "precision": precision, "recall": recall,
        "f1_at_05": f05, "precision_at_05": p05, "recall_at_05": r05,
        "pr_auc": float(average_precision_score(y, p)) if both_classes else np.nan,
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else np.nan,
        **c,
        "casual_share": float(np.mean(y)),
        "pred_casual_share": float(np.mean(p >= threshold)),
        "n": int(len(y)),
    }
