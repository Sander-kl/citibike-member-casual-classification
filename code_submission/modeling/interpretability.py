"""
Interpretability (RQ3): which features do the models rely on?

Run from the repo root:
    - quick check first:  QUICK=1 python modeling/interpretability.py
                          (2% of the data, a few minutes; output kept apart)
    - full run:           python modeling/interpretability.py
    - interactive window: run the cells from top to bottom

Models: Logistic Regression, Random Forest and XGBoost, full feature set.

Training: exactly as in final_test.py, so these are the models that were
tested. Fit on 1 Jan - 17 Dec 2024 (XGBoost stops early on the inner slice
18-31 Dec), then refit on all of 2024 with the same settings.
Trained models are saved; a restart reuses them instead of training again.

Explained on: a random sample of trips from the 2025 test set (default
50,000). The test set is only used to illustrate here; nothing is chosen
or changed based on it.

Methods
-------
1. Permutation importance (all three models)
   Shuffle one feature in the sample, predict again and measure how much
   PR-AUC drops. A large drop = the model relies on that feature. A feature
   and its missing indicator are shuffled together (they belong together).
   Repeated 5 times with different shuffles; mean and standard deviation.
   Also per feature GROUP: all features of a group shuffled at once (RQ2).
2. SHAP values (XGBoost)
   For every trip, how much each feature pushes the prediction towards
   casual (+) or member (-), in log-odds. Computed exactly with XGBoost's
   own TreeSHAP (pred_contribs). A feature and its missing indicator are
   added up.
3. Built-in importance (XGBoost gain, Random Forest impurity), for comparison
   only: known to favour features with many distinct values.

Output (full run; QUICK=1 adds the suffix _quick)
    outputs/tables/interp_permutation.csv          per model x feature: mean / sd PR-AUC drop
    outputs/tables/interp_permutation_groups.csv   per model x feature group
    outputs/tables/interp_shap_xgboost.csv         per feature: mean |SHAP|, mean SHAP
    outputs/tables/interp_builtin.csv              built-in importances
    outputs/tables/interp_shap_values_xgboost.parquet   SHAP value per trip (for later plots)
    outputs/figures/interp_permutation.png / .pdf
    outputs/figures/interp_shap_importance.png / .pdf
    outputs/figures/interp_shap_dependence.png / .pdf
    outputs/models/interp_<model>.joblib           trained models
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% settings
import os
QUICK = os.environ.get("QUICK", "0") == "1"
QUICK_FRAC = 0.02
MODELS = ["logreg", "forest", "xgboost"]
LABELS = {"logreg": "Logistic Regression", "forest": "Random Forest", "xgboost": "XGBoost"}
N_EXPLAIN = 5_000 if QUICK else 50_000      # test trips to explain
N_REPEATS = 5                               # shuffles per feature
FULL_SET = ["temporal", "spatial", "behavioural", "contextual"]

# %% imports
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import SEED, TABLE_DIR, FIG_DIR, MODEL_DIR, FEATURE_GROUPS
from prepare_data import load_train, load_test, build_xy
from folds import make_final_split
from models import Model

tag = "_quick" if QUICK else ""
print("QUICK CHECK (2% of the data)" if QUICK else "FULL RUN")

# figure style (same as the other thesis figures)
plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})
MODEL_COLORS = {"logreg": "#2a78d6", "forest": "#1baf7a", "xgboost": "#eda100"}
NEUTRAL_COLOR = "#52514e"
FIG_WIDTH = 6.3

# readable feature names for tables and figures
NICE = {
    "hour_of_day": "Hour of day", "day_of_week": "Day of week", "is_weekend": "Weekend",
    "distance_km": "Distance", "station_density": "Station density",
    "distance_to_subway_km": "Distance to subway", "duration_min": "Duration",
    "speed_kmh": "Speed", "rideable_type": "Bike type", "temp_c": "Temperature",
    "humidity_pct": "Humidity", "precip_mm": "Precipitation", "wind_speed_kmh": "Wind speed",
    "B19013_001E": "Median household income", "B01003_001E": "Population",
    "boroname": "Borough",
}
UNITS = {"duration_min": " (minutes)", "speed_kmh": " (km/h)", "distance_km": " (km)",
         "distance_to_subway_km": " (km)", "temp_c": " (\u00b0C)", "humidity_pct": " (%)",
         "precip_mm": " (mm)", "wind_speed_kmh": " (km/h)", "B19013_001E": " (USD)",
         "station_density": " (stations within 400 m)", "hour_of_day": " (0\u201323)"}
GROUP_OF = {f: g for g, feats in FEATURE_GROUPS.items() for f in feats}


# %% load data
t0 = time.perf_counter()
train = load_train()
test = load_test()
if QUICK:
    train = (train.groupby(train["started_at"].dt.month, group_keys=False)
                  .sample(frac=QUICK_FRAC, random_state=SEED)
                  .sort_values("started_at", kind="stable").reset_index(drop=True))
split = make_final_split(train["started_at"])

X_tr, y_tr = build_xy(train, FULL_SET, encoding="tree")
X_te, y_te = build_xy(test, FULL_SET, encoding="tree")

# test categories = training categories (same as final_test.py)
for c in X_tr.columns:
    if isinstance(X_tr[c].dtype, pd.CategoricalDtype):
        X_te[c] = pd.Categorical(X_te[c].astype(object), categories=X_tr[c].cat.categories)
assert list(X_tr.columns) == list(X_te.columns)

rng = np.random.default_rng(SEED)
sample_rows = np.sort(rng.choice(len(X_te), size=min(N_EXPLAIN, len(X_te)), replace=False))
X_s = X_te.iloc[sample_rows].reset_index(drop=True)
y_s = np.asarray(y_te)[sample_rows]
print(f"train {len(X_tr):,} trips | explained {len(X_s):,} test trips "
      f"(casual share {y_s.mean():.3f}) | {time.perf_counter() - t0:.0f}s")

# a feature and its missing indicator belong together
BASE = [c for c in X_tr.columns if not c.endswith("_missing")]
COLS_OF = {b: [b] + ([f"{b}_missing"] if f"{b}_missing" in X_tr.columns else []) for b in BASE}


# %% train (or load) the three models, exactly as in final_test.py
def train_model(name: str) -> Model:
    """Fit + refit as in final_test.py; cached in MODEL_DIR so a rerun reuses it."""
    path = MODEL_DIR / f"interp_{name}{tag}.joblib"
    if path.exists():
        print(f"{name:<8} loaded from {path.name}")
        return joblib.load(path)
    t = time.perf_counter()
    m = Model(name).fit(X_tr.iloc[split["fit"]], y_tr[split["fit"]],
                        X_tr.iloc[split["inner"]], y_tr[split["inner"]])
    m.refit(X_tr.iloc[split["full"]], y_tr[split["full"]])
    joblib.dump(m, path)
    print(f"{name:<8} trained in {time.perf_counter() - t:.0f}s"
          f"{'' if m.best_iteration is None else f' ({m.best_iteration} trees)'} -> {path.name}")
    return m


models = {name: train_model(name) for name in MODELS}


# %% 1. permutation importance
def shuffled(X: pd.DataFrame, cols: list, seed: int) -> pd.DataFrame:
    """Copy of X with the given columns shuffled together (same order for all)."""
    order = np.random.default_rng(seed).permutation(len(X))
    Xs = X.copy()
    for c in cols:
        col = X[c].iloc[order]
        col.index = X.index
        Xs[c] = col
    return Xs


perm_rows, group_rows = [], []
for name, m in models.items():
    t = time.perf_counter()
    base = average_precision_score(y_s, m.predict_proba(X_s))
    for b in BASE:
        drops = [base - average_precision_score(y_s, m.predict_proba(shuffled(X_s, COLS_OF[b], SEED + r)))
                 for r in range(N_REPEATS)]
        perm_rows.append({"model": name, "feature": b, "group": GROUP_OF.get(b, "?"),
                          "baseline_pr_auc": base,
                          "drop_mean": float(np.mean(drops)), "drop_sd": float(np.std(drops))})
    for g in FULL_SET:
        cols = [c for b in FEATURE_GROUPS[g] for c in COLS_OF[b]]
        drops = [base - average_precision_score(y_s, m.predict_proba(shuffled(X_s, cols, SEED + r)))
                 for r in range(N_REPEATS)]
        group_rows.append({"model": name, "group": g, "baseline_pr_auc": base,
                           "drop_mean": float(np.mean(drops)), "drop_sd": float(np.std(drops))})
    print(f"{name:<8} permutation importance done in {time.perf_counter() - t:.0f}s "
          f"(PR-AUC on sample {base:.3f})")

perm = pd.DataFrame(perm_rows)
perm_groups = pd.DataFrame(group_rows)
perm.to_csv(TABLE_DIR / f"interp_permutation{tag}.csv", index=False)
perm_groups.to_csv(TABLE_DIR / f"interp_permutation_groups{tag}.csv", index=False)

pd.set_option("display.width", 200)
print("\npermutation importance: drop in PR-AUC when the feature is shuffled")
print(perm.pivot(index="feature", columns="model", values="drop_mean")[MODELS]
          .sort_values("xgboost", ascending=False).round(4).to_string())
print("\nper feature group")
print(perm_groups.pivot(index="group", columns="model", values="drop_mean")
                 .loc[FULL_SET, MODELS].round(4).to_string())


# %% 2. SHAP values for XGBoost (exact TreeSHAP from XGBoost itself)
import xgboost as xgb

t = time.perf_counter()
mx = models["xgboost"]
Xp = mx.prep.transform(X_s)
contrib = mx.est.get_booster().predict(xgb.DMatrix(Xp, enable_categorical=True),
                                       pred_contribs=True)
shap_cols = pd.DataFrame(contrib[:, :-1], columns=Xp.columns)
# sanity check: contributions + bias add up to the model's log-odds
logit = np.log(mx.predict_proba(X_s) / (1 - mx.predict_proba(X_s)))
assert np.allclose(contrib.sum(axis=1), logit, atol=1e-3), "SHAP values do not add up"

shap = pd.DataFrame({b: shap_cols[COLS_OF[b]].sum(axis=1) for b in BASE})
shap.to_parquet(TABLE_DIR / f"interp_shap_values_xgboost{tag}.parquet", index=False)
shap_summary = pd.DataFrame({
    "feature": BASE,
    "group": [GROUP_OF.get(b, "?") for b in BASE],
    "mean_abs_shap": [shap[b].abs().mean() for b in BASE],
    "mean_shap": [shap[b].mean() for b in BASE],
}).sort_values("mean_abs_shap", ascending=False)
shap_summary.to_csv(TABLE_DIR / f"interp_shap_xgboost{tag}.csv", index=False)
print(f"\nSHAP (XGBoost) done in {time.perf_counter() - t:.0f}s")
print(shap_summary.round(4).to_string(index=False))


# %% 3. built-in importances (comparison only)
rows = []
gain = mx.est.get_booster().get_score(importance_type="gain")
for b in BASE:
    rows.append({"model": "xgboost", "feature": b, "type": "gain",
                 "importance": sum(gain.get(c, 0.0) for c in COLS_OF[b])})
mf = models["forest"]
fcols = list(mf.prep.transform(X_s.head(5)).columns)
imp = dict(zip(fcols, mf.est.feature_importances_))
for b in BASE:
    rows.append({"model": "forest", "feature": b, "type": "impurity",
                 "importance": sum(imp.get(c, 0.0) for c in COLS_OF[b])})
builtin = pd.DataFrame(rows)
builtin["share"] = builtin["importance"] / builtin.groupby("model")["importance"].transform("sum")
builtin.to_csv(TABLE_DIR / f"interp_builtin{tag}.csv", index=False)


# %% figures
def save(fig, name):
    """Save as PDF (for LaTeX) and PNG at 300 dpi."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}{tag}.pdf")
    fig.savefig(FIG_DIR / f"{name}{tag}.png", dpi=300)
    plt.close(fig)


# permutation importance, three models side by side, ordered by XGBoost
order = (perm[perm["model"] == "xgboost"].sort_values("drop_mean")["feature"].tolist())
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 5.5))
y = np.arange(len(order))
h = 0.26
for i, name in enumerate(MODELS):
    d = perm[perm["model"] == name].set_index("feature").loc[order]
    ax.barh(y + (i - 1) * h, d["drop_mean"], height=h, xerr=d["drop_sd"],
            color=MODEL_COLORS[name], label=LABELS[name], error_kw={"elinewidth": 0.8})
ax.set_yticks(y, [NICE.get(f, f) for f in order])
ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
ax.axvline(0, color=NEUTRAL_COLOR, linewidth=0.8)
ax.legend(frameon=False, loc="lower right")
save(fig, "interp_permutation")

# mean |SHAP| for XGBoost
s = shap_summary.sort_values("mean_abs_shap")
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 4.5))
ax.barh([NICE.get(f, f) for f in s["feature"]], s["mean_abs_shap"], color=MODEL_COLORS["xgboost"])
ax.set_xlabel("Mean absolute SHAP value (log-odds)")
save(fig, "interp_shap_importance")

# dependence: feature value vs SHAP for the six most important numeric features
numeric = [f for f in shap_summary["feature"]
           if not isinstance(X_s[f].dtype, pd.CategoricalDtype)][:6]
fig, axes = plt.subplots(3, 2, figsize=(FIG_WIDTH, 7.5))
for ax, f in zip(axes.ravel(), numeric):
    x = X_s[f].to_numpy(dtype=float)
    ok = ~np.isnan(x)
    lo, hi = np.nanpercentile(x, [1, 99])
    keep = ok & (x >= lo) & (x <= hi)
    ax.scatter(x[keep], shap[f].to_numpy()[keep], s=2, alpha=0.15, color=MODEL_COLORS["xgboost"])
    ax.axhline(0, color=NEUTRAL_COLOR, linewidth=0.8)
    ax.set_xlabel(NICE.get(f, f) + UNITS.get(f, ""))
    ax.set_ylabel("SHAP value")
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    if f == "day_of_week":
        ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    if f in ("B19013_001E", "B01003_001E"):      # large numbers: show in thousands
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
save(fig, "interp_shap_dependence")

print(f"\ntables  -> {TABLE_DIR}\nfigures -> {FIG_DIR}\ntotal {time.perf_counter() - t0:.0f}s")
