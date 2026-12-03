"""
Model comparison across the nine validation folds (RQ1 + RQ2).

Run from the repo root:
    - interactive window: run the cells from top to bottom
    - terminal:           python modeling/compare_models.py

Input:  outputs/tables/cv_results.csv   (the full run, run_cv.py)

What it does
------------
Every model is scored on the SAME nine validation months, so models are
compared month by month (paired), which removes the seasonal effect that
hits every model equally.

  RQ1  which model is best?   -> all model pairs, full feature set only
  RQ2  what does a group add? -> each feature step vs the previous one,
                                 within each model

Tests: Wilcoxon signed-rank on the nine paired differences, for F1 (primary)
and PR-AUC (threshold-free check); Holm correction within each test table.
ROC-AUC is reported descriptively only.

Limits:
  - n = 9: the smallest possible p-value is 0.0039 (one model wins all nine)
  - folds share training data (expanding window): p-values are optimistic
  - report effect size + wins out of nine; p-values are supporting evidence

Output
------
outputs/tables/compare_per_fold_<metric>.csv     score per fold x model (full set)
outputs/tables/compare_ranks.csv                 mean rank per model per metric
outputs/tables/compare_rq1_pairs.csv             RQ1 pairwise tests
outputs/tables/compare_rq2_steps.csv             RQ2 step-vs-previous tests
outputs/tables/compare_gap_logreg.csv            gap best model vs Logistic Regression per step
outputs/figures/f1_per_month.png               F1 per validation month per model
outputs/figures/rq2_buildup.png                PR-AUC per feature step per model
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% imports
import itertools

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import RQ2_STEPS, TABLE_DIR, FIG_DIR

# %% settings
MODELS = ["logreg", "tree", "forest", "xgboost", "lightgbm", "nn"]   # majority = floor, not tested
LABELS = {"logreg": "Logistic Regression", "tree": "Decision Tree", "forest": "Random Forest",
          "xgboost": "XGBoost", "lightgbm": "LightGBM", "nn": "Neural network"}
TEST_METRICS = ["f1", "pr_auc"]                  # tested
ALL_METRICS = ["f1", "pr_auc", "roc_auc"]        # described
STEPS = ["+".join(s) for s in RQ2_STEPS]
STEP_LABELS = ["Temporal", "+ Spatial", "+ Behavioural", "+ Contextual"]
FULL = STEPS[-1]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# %% load
r = pd.read_csv(TABLE_DIR / "cv_results.csv")
n_folds = r["fold"].nunique()
expected = len(r["model"].unique()) * len(STEPS) * n_folds
assert len(r) == expected, f"cv_results.csv has {len(r)} rows, expected {expected}: run not complete?"
print(f"{len(r)} runs | {r['model'].nunique()} models | {len(STEPS)} feature steps | {n_folds} folds")


# %% helpers
def holm(p: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values (step-down, kept monotone)."""
    order = np.argsort(p.to_numpy())
    m, adj, running = len(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p.iloc[i]))
        adj[i] = running
    return pd.Series(adj, index=p.index)


def paired(a: pd.Series, b: pd.Series) -> dict:
    """Paired comparison of two per-fold score series (A minus B)."""
    d = (a - b).dropna()
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    return {"mean_diff": d.mean(), "median_diff": d.median(),
            "wins_A": int((d > 0).sum()), "wins_B": int((d < 0).sum()),
            "folds": len(d), "p": p}


def per_fold(metric: str, step: str = FULL) -> pd.DataFrame:
    """Fold x model table of one metric for one feature set, with month and casual share."""
    t = (r[r["feature_set"] == step]
         .pivot(index="fold", columns="model", values=metric)[MODELS])
    t.insert(0, "val_month", r.groupby("fold")["val_month"].first())
    t.insert(1, "casual_share", r.groupby("fold")["casual_share"].first())
    return t


# %% per-fold tables + mean ranks (full feature set)
ranks = {}
for metric in ALL_METRICS:
    t = per_fold(metric)
    t.round(4).to_csv(TABLE_DIR / f"compare_per_fold_{metric}.csv")
    ranks[metric] = t[MODELS].rank(axis=1, ascending=False).mean()
ranks = pd.DataFrame(ranks).rename(index=LABELS).round(2)
ranks.to_csv(TABLE_DIR / "compare_ranks.csv")
print("\nMean rank per model, full feature set (1 = best of 6):")
print(ranks.to_string())

f1_full = per_fold("f1")
season_corr = np.corrcoef(f1_full[MODELS].mean(axis=1), f1_full["casual_share"])[0, 1]
print(f"\nCorrelation of mean F1 with the month's casual share: {season_corr:.3f}")

# %% RQ1: all model pairs, full feature set
rows = []
for metric in TEST_METRICS:
    t = per_fold(metric)
    for a, b in itertools.combinations(MODELS, 2):
        rows.append({"metric": metric, "A": a, "B": b, **paired(t[a], t[b])})
rq1 = pd.DataFrame(rows)
rq1["p_holm"] = rq1.groupby("metric", group_keys=False)["p"].apply(holm)
rq1.round(4).to_csv(TABLE_DIR / "compare_rq1_pairs.csv", index=False)
print("\nRQ1 - pairwise, full feature set (A minus B):")
print(rq1.round(4).to_string(index=False))

# %% RQ2: each step vs the previous one, within each model
rows = []
for metric in TEST_METRICS:
    for model in MODELS:
        t = (r[r["model"] == model].pivot(index="fold", columns="feature_set", values=metric))
        for prev, step, label in zip(STEPS[:-1], STEPS[1:], STEP_LABELS[1:]):
            rows.append({"metric": metric, "model": model, "step": label,
                         **paired(t[step], t[prev])})
rq2 = pd.DataFrame(rows).rename(columns={"wins_A": "folds_improved", "wins_B": "folds_worse"})
rq2["p_holm"] = rq2.groupby("metric", group_keys=False)["p"].apply(holm)
rq2.round(4).to_csv(TABLE_DIR / "compare_rq2_steps.csv", index=False)
print("\nRQ2 - gain of each step over the previous one (step minus previous):")
print(rq2.round(4).to_string(index=False))

# %% bridge RQ1-RQ2: gap between the best model and Logistic Regression per step
s = r[r["model"].isin(MODELS)].groupby(["feature_set", "model"])[ALL_METRICS].mean()
gap = []
for step, label in zip(STEPS, STEP_LABELS):
    for metric in ALL_METRICS:
        v = s.loc[step][metric]
        gap.append({"step": label, "metric": metric, "logreg": v["logreg"],
                    "best_model": LABELS[v.idxmax()], "best": v.max(),
                    "gap": v.max() - v["logreg"]})
gap = pd.DataFrame(gap)
gap.round(4).to_csv(TABLE_DIR / "compare_gap_logreg.csv", index=False)
print("\nGap between the best model and Logistic Regression per feature step:")
print(gap.round(4).to_string(index=False))

# %% figures
import matplotlib
matplotlib.use("Agg")            # save to file, no window needed (also works on the server)
import matplotlib.pyplot as plt

# Fixed categorical order (validated palette, light mode). Colour follows the model.
COLORS = {"logreg": "#2a78d6", "tree": "#eb6834", "forest": "#1baf7a",
          "xgboost": "#eda100", "lightgbm": "#e87ba4", "nn": "#008300"}
MARKERS = {"logreg": "o", "tree": "s", "forest": "^", "xgboost": "D", "lightgbm": "v", "nn": "P"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"   # white page background
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9})
FIG_WIDTH = 6.3            # inches, about 16 cm = page width


def save_fig(fig, name):
    """Save as PDF (for LaTeX) and PNG at 300 dpi."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    plt.close(fig)


def style(ax):
    """Light y-grid, no top/right spines."""
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# F1 per validation month
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.6))
x = f1_full["val_month"].to_numpy()
for m in MODELS:
    ax.plot(x, f1_full[m], color=COLORS[m], marker=MARKERS[m], markersize=6,
            linewidth=2, label=LABELS[m])
ax.set_xticks(x, [MONTHS[i - 1] for i in x])
ax.set_xlabel("Validation month (2024)")
ax.set_ylabel("Casual-class F1")
style(ax)
ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=9)
save_fig(fig, "f1_per_month")

# RQ2 build-up: PR-AUC per feature step
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.6))
xs = np.arange(len(STEPS))
for m in MODELS:
    y = [s.loc[(step, m), "pr_auc"] for step in STEPS]
    ax.plot(xs, y, color=COLORS[m], marker=MARKERS[m], markersize=6, linewidth=2, label=LABELS[m])
base = r[r["model"] == "majority"]["pr_auc"].mean()
ax.axhline(base, color=INK2, linewidth=1, linestyle="--")
ax.text(xs[-1], base + 0.004, "Majority baseline", ha="right", va="bottom", color=INK2, fontsize=9)
ax.set_xticks(xs, STEP_LABELS)
ax.set_xlabel("Feature set (cumulative)")
ax.set_ylabel("Mean PR-AUC over 9 folds")
style(ax)
ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 0.1), fontsize=9)
save_fig(fig, "rq2_buildup")

print(f"\nTables  -> {TABLE_DIR}/compare_*.csv")
print(f"Figures -> {FIG_DIR}/f1_per_month.png, rq2_buildup.png")
