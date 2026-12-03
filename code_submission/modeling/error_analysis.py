"""
Error analysis: where do the models go wrong, and what do the
misclassified trips look like?

Run from the repo root:
    - interactive window: run the cells from top to bottom
    - terminal:           python modeling/error_analysis.py

Input
-----
outputs/tables/predictions/<model>__temporal+spatial+behavioural+contextual__fold<k>.parquet
    one file per model per fold, written by run_cv.py (full run)
    columns: row (row number in load_train()), y (true), p (probability), pred
the trip data itself, via prepare_data.load_train()

What it does
------------
Models: Random Forest (one of the strong models) and Logistic Regression
(the simple model), full feature set. The predictions of the nine validation
months (Apr-Dec) are pooled. Every trip is predicted exactly once, by the
model of its own fold, with that fold's threshold (the `pred` column).

Positive class = casual (1). So:
    TP  casual, predicted casual        TN  member, predicted member
    FP  member, predicted casual        "casual-looking members"
    FN  casual, predicted member        "member-looking casuals"

Rates per segment
    error rate = (FP + FN) / n          share of trips wrong
    FP rate    = FP / members           share of members called casual
    FN rate    = FN / casuals           share of casuals missed
FP and FN rates are divided by their OWN class, so they do not move just
because a segment has more or fewer casual riders. The error rate does:
always read it next to the casual share.

Output
------
outputs/tables/error_confusion.csv          pooled confusion matrix per model
outputs/tables/error_segments.csv           n, casual share, error/FP/FN rate per segment, both models
outputs/tables/error_profiles.csv           median trip profile of TP / TN / FP / FN per model
outputs/tables/error_overlap.csv            overlap of TRUE members vs TRUE casuals per variable
outputs/figures/error_rate_per_hour.png    error rate per hour, both models
outputs/figures/fp_fn_rate_per_hour.png    FP and FN rate per hour, Random Forest
outputs/figures/overlap_duration.png       duration per true class (shape and size)
outputs/figures/overlap_probability.png    predicted probability per true class, both models
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% imports
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import TARGET, TABLE_DIR, FIG_DIR
from prepare_data import load_train

# %% settings
MODELS = ["forest", "logreg"]
LABELS = {"forest": "Random Forest", "logreg": "Logistic Regression"}
FEATURE_SET = "temporal+spatial+behavioural+contextual"
N_FOLDS = 9
PRED_DIR = TABLE_DIR / "predictions"

COLUMNS = ["hour_of_day", "is_weekend", "duration_min", "distance_km", "speed_kmh",
           "rideable_type", "boroname", "B01003_001E", "temp_c"]

# bins (left-closed: [a, b) )
DURATION_BINS = [0, 5, 10, 20, 30, 60, np.inf]
DURATION_LABELS = ["<5 min", "5-10", "10-20", "20-30", "30-60", "60+ min"]
ROUND_TRIP_KM = 0.05            # start and end station (almost) the same
DISTANCE_BINS = [ROUND_TRIP_KM, 1, 2, 3, 5, np.inf]
DISTANCE_LABELS = ["0.05-1 km", "1-2", "2-3", "3-5", "5+ km"]

# figure style (validated palette, light mode)
COLORS = {"forest": "#1baf7a", "logreg": "#2a78d6"}
MARKERS = {"forest": "s", "logreg": "o"}
FP_COLOR, FN_COLOR = "#6250d6", "#eb6834"
SURFACE, INK, INK_2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e4e3df"   # white page background
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9})
FIG_WIDTH = 6.3            # inches, about 16 cm = page width


def save_fig(fig, name):
    """Save as PDF (for LaTeX) and PNG at 300 dpi."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    plt.close(fig)

FIG_DIR.mkdir(parents=True, exist_ok=True)


# %% load predictions (pooled over the nine folds)
def load_predictions(model: str) -> pd.DataFrame:
    """Concatenate the nine fold files of one model; each trip must appear once."""
    parts = []
    for k in range(1, N_FOLDS + 1):
        path = PRED_DIR / f"{model}__{FEATURE_SET}__fold{k}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"missing prediction file: {path}")
        parts.append(pd.read_parquet(path).assign(fold=k))
    out = pd.concat(parts, ignore_index=True)
    if out["row"].duplicated().any():
        raise ValueError(f"{model}: a trip appears in more than one fold")
    return out


preds = {m: load_predictions(m) for m in MODELS}
for m, d in preds.items():
    print(f"{LABELS[m]:<20} {len(d):>10,} validation trips")

# both models must predict exactly the same trips
assert np.array_equal(np.sort(preds["forest"]["row"].values),
                      np.sort(preds["logreg"]["row"].values)), "models cover different trips"


# %% load trips and check the join
trips = load_train(columns=COLUMNS)
print(f"trips loaded: {len(trips):,}")

for m, d in preds.items():
    y_data = trips[TARGET].values[d["row"].values]
    n_bad = int((y_data != d["y"].values).sum())
    if n_bad:
        raise ValueError(f"{m}: {n_bad:,} rows where the label in the prediction file "
                         f"does not match the trip data -> row numbers do not line up")
print("join check passed: every row number points to the right trip")


# %% one table: validation trips + their features + outcome (TP/TN/FP/FN) per model
base = preds["forest"][["row", "y", "fold"]].sort_values("row").reset_index(drop=True)
data = trips.iloc[base["row"].values].reset_index(drop=True)
data["fold"] = base["fold"].values
data["y"] = base["y"].values
for m, d in preds.items():
    d = d.set_index("row").loc[base["row"].values]
    y, pred = d["y"].values, d["pred"].values
    data[f"out_{m}"] = np.select([(y == 1) & (pred == 1), (y == 0) & (pred == 0),
                                  (y == 0) & (pred == 1), (y == 1) & (pred == 0)],
                                 ["TP", "TN", "FP", "FN"], default="??")


# %% segments
def with_missing(s: pd.Series) -> pd.Series:
    """Text labels, with NaN shown as its own level 'missing'."""
    return s.astype(object).where(s.notna(), "missing").astype(str)


seg = pd.DataFrame(index=data.index)
seg["hour of day"] = data["hour_of_day"].astype(int).astype(str).str.zfill(2)
seg["day type"] = np.where(data["is_weekend"] == 1, "weekend", "weekday")
seg["month"] = data["started_at"].dt.strftime("%m %b")

seg["duration"] = with_missing(pd.cut(data["duration_min"], DURATION_BINS,
                                      labels=DURATION_LABELS, right=False))
dist = with_missing(pd.cut(data["distance_km"], DISTANCE_BINS,
                           labels=DISTANCE_LABELS, right=False))
dist[data["distance_km"] < ROUND_TRIP_KM] = "~0 (round trip)"
seg["distance"] = dist
seg["bike type"] = with_missing(data["rideable_type"])

seg["borough"] = with_missing(data["boroname"])
seg["tract population"] = np.where(data["B01003_001E"].isna(), "missing",
                                   np.where(data["B01003_001E"] == 0, "zero population", "populated"))

# fixed display order for the binned segments (others: sorted, 'missing' last)
LEVEL_ORDER = {
    "duration": DURATION_LABELS + ["missing"],
    "distance": ["~0 (round trip)"] + DISTANCE_LABELS + ["missing"],
}

SEGMENTS = list(seg.columns)


# %% confusion matrix per model (pooled)
rows = []
for m in MODELS:
    c = data[f"out_{m}"].value_counts()
    tp, tn, fp, fn = (int(c.get(k, 0)) for k in ["TP", "TN", "FP", "FN"])
    n = tp + tn + fp + fn
    rows.append({"model": m, "n": n, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                 "error_rate": (fp + fn) / n,
                 "fp_rate": fp / (fp + tn), "fn_rate": fn / (fn + tp),
                 "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                 "f1_pooled": 2 * tp / (2 * tp + fp + fn)})
confusion = pd.DataFrame(rows)
confusion.to_csv(TABLE_DIR / "error_confusion.csv", index=False)
print("\npooled confusion matrix (casual = positive)")
print(confusion.round(3).to_string(index=False))


# %% error rates per segment
def rates(df: pd.DataFrame, m: str) -> pd.Series:
    """Error, FP and FN rate of model m within one segment level."""
    o = df[f"out_{m}"]
    fp, fn = (o == "FP").sum(), (o == "FN").sum()
    members, casuals = (df["y"] == 0).sum(), (df["y"] == 1).sum()
    return pd.Series({
        f"error_{m}": (fp + fn) / len(df),
        f"fp_rate_{m}": fp / members if members else np.nan,
        f"fn_rate_{m}": fn / casuals if casuals else np.nan,
    })


tables = []
for s in SEGMENTS:
    g = data.groupby(seg[s], observed=True)
    t = pd.DataFrame({"n": g.size(), "casual_share": g["y"].mean()})
    for m in MODELS:
        t = t.join(g.apply(rates, m=m, include_groups=False))
    t = t.reset_index().rename(columns={s: "level"})
    order_s = LEVEL_ORDER.get(s, sorted(l for l in t["level"] if l != "missing") + ["missing"])
    t["level"] = pd.Categorical(t["level"], categories=order_s, ordered=True)
    t = t.sort_values("level")
    t["level"] = t["level"].astype(str)
    t.insert(0, "segment", s)
    t["share_of_trips"] = t["n"] / len(data)
    tables.append(t)

segments = pd.concat(tables, ignore_index=True)
order = ["segment", "level", "n", "share_of_trips", "casual_share"] + \
        [f"{r}_{m}" for m in MODELS for r in ["error", "fp_rate", "fn_rate"]]
segments = segments[order]
segments.to_csv(TABLE_DIR / "error_segments.csv", index=False)

pd.set_option("display.width", 200)
for s in SEGMENTS:
    print(f"\n--- {s} ---")
    print(segments[segments["segment"] == s].drop(columns="segment").round(3).to_string(index=False))


# %% profile of the four outcome groups
def profile(df: pd.DataFrame) -> pd.Series:
    """Median trip characteristics of one outcome group."""
    return pd.Series({
        "n": len(df),
        "duration_min_median": df["duration_min"].median(),
        "distance_km_median": df["distance_km"].median(),
        "speed_kmh_median": df["speed_kmh"].median(),
        "round_trip_share": (df["distance_km"] < ROUND_TRIP_KM).mean(),
        "weekend_share": df["is_weekend"].mean(),
        "ebike_share": df["rideable_type"].astype(str).str.contains("electric", case=False).mean(),
        "temp_c_median": df["temp_c"].median(),
        "hour_median": df["hour_of_day"].median(),
    })


prof = []
for m in MODELS:
    p = data.groupby(f"out_{m}").apply(profile, include_groups=False)
    p = p.reindex(["TN", "FP", "FN", "TP"]).reset_index(names="outcome")
    p.insert(0, "model", m)
    prof.append(p)
profiles = pd.concat(prof, ignore_index=True)
profiles.to_csv(TABLE_DIR / "error_profiles.csv", index=False)

print("\nprofile per outcome group  (TN/FP = true members, FN/TP = true casuals)")
print(profiles.round(2).to_string(index=False))


# %% figures
def style(ax, title, ylabel):
    """Axis style for the per-hour figures (title not drawn: caption is in the thesis)."""
    ax.set_facecolor(SURFACE)
    ax.set_xlabel("Hour of day", color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)
    ax.set_xticks(range(0, 24, 2))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, labelcolor=INK)


hours = segments[segments["segment"] == "hour of day"].copy()
hours["hour"] = hours["level"].astype(int)
hours = hours.sort_values("hour")

# error rate per hour, both models
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5), facecolor=SURFACE)
for m in MODELS:
    ax.plot(hours["hour"], hours[f"error_{m}"], color=COLORS[m], marker=MARKERS[m],
            markersize=6, linewidth=2, label=LABELS[m])
style(ax, "Error rate per hour of day (validation months pooled)", "Share of trips misclassified")
save_fig(fig, "error_rate_per_hour")

# FP and FN rate per hour, Random Forest
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.5), facecolor=SURFACE)
ax.plot(hours["hour"], hours["fn_rate_forest"], color=FN_COLOR, marker="o", markersize=6,
        linewidth=2, label="FN rate: casual riders predicted as member")
ax.plot(hours["hour"], hours["fp_rate_forest"], color=FP_COLOR, marker="s", markersize=6,
        linewidth=2, label="FP rate: members predicted as casual")
style(ax, "Random Forest: which way are the errors? (per hour of day)", "Rate within own group")
save_fig(fig, "fp_fn_rate_per_hour")

# %% class overlap: how separable are the TRUE classes?
# The outcome profiles above are split by the model's own prediction, so they
# differ by construction. Here we compare the real classes (member vs casual).
#
# Overlap coefficient (OVL) = sum over bins of min(member share, casual share),
# with each class's histogram normalised to 1. OVL = 0: no overlap (perfectly
# separable on this variable alone); OVL = 1: identical distributions.
# Computed on common bins over the 0.5-99.5 percentile range of both classes.
MEMBER_COLOR, CASUAL_COLOR = "#2a78d6", "#eb6834"
OVERLAP_VARS = ["duration_min", "speed_kmh", "distance_km", "temp_c"]
OVL_BINS = 100

for m in MODELS:
    d = preds[m].set_index("row").loc[base["row"].values]
    data[f"p_{m}"] = d["p"].values


def overlap(x: pd.Series, y: np.ndarray, bins: int = OVL_BINS) -> float:
    """Overlap coefficient of x between members (y=0) and casuals (y=1)."""
    x = x.to_numpy(dtype=float)
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    lo, hi = np.percentile(x, [0.5, 99.5])
    edges = np.linspace(lo, hi, bins + 1)
    h_mem, _ = np.histogram(np.clip(x[y == 0], lo, hi), edges)
    h_cas, _ = np.histogram(np.clip(x[y == 1], lo, hi), edges)
    return float(np.minimum(h_mem / h_mem.sum(), h_cas / h_cas.sum()).sum())


ovl_rows = []
for v in OVERLAP_VARS + [f"p_{m}" for m in MODELS]:
    x = data[v]
    ovl_rows.append({
        "variable": v,
        "ovl": overlap(x, data["y"].values),
        "median_member": x[data["y"] == 0].median(),
        "median_casual": x[data["y"] == 1].median(),
    })
ovl = pd.DataFrame(ovl_rows)
ovl.to_csv(TABLE_DIR / "error_overlap.csv", index=False)
print("\noverlap between TRUE members and TRUE casuals (0 = separable, 1 = identical)")
print(ovl.round(3).to_string(index=False))


# %% figure: duration per true class (share within class AND number of trips)
def base_style(ax, title, xlabel, ylabel):
    """Axis style for the overlap figures, with a short panel label."""
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=10)   # short panel label (a)/(b)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, labelcolor=INK)


DUR_EDGES = np.arange(0, 61, 1)          # 1-minute bins, 0-60 min
dur = data["duration_min"].to_numpy(dtype=float)
centers = (DUR_EDGES[:-1] + DUR_EDGES[1:]) / 2
cls = {"member": (data["y"].values == 0, MEMBER_COLOR, "-"),
       "casual": (data["y"].values == 1, CASUAL_COLOR, "--")}

fig, axes = plt.subplots(2, 1, figsize=(FIG_WIDTH, 6.5), facecolor=SURFACE)
for name, (mask, color, ls) in cls.items():
    h, _ = np.histogram(dur[mask], DUR_EDGES)
    axes[0].plot(centers, h / mask.sum(), color=color, linestyle=ls, linewidth=2, label=name.capitalize())
    axes[1].plot(centers, h / 1e3, color=color, linestyle=ls, linewidth=2, label=name.capitalize())
ovl_dur = ovl.loc[ovl["variable"] == "duration_min", "ovl"].item()
base_style(axes[0], f"(a) Share of each group's trips per minute (overlap = {ovl_dur:.2f})",
           "Trip duration (minutes)", "Share of the group's trips")
base_style(axes[1], "(b) Number of trips per minute",
           "Trip duration (minutes)", "Trips (thousands)")
axes[1].get_legend().remove()   # one legend is enough
save_fig(fig, "overlap_duration")


# %% figure: predicted probability per true class, per model
P_EDGES = np.linspace(0, 1, 51)
p_centers = (P_EDGES[:-1] + P_EDGES[1:]) / 2

fig, axes = plt.subplots(len(MODELS), 1, figsize=(FIG_WIDTH, 6.5), facecolor=SURFACE, sharex=True)
for i, (ax, m) in enumerate(zip(axes, MODELS)):
    p = data[f"p_{m}"].to_numpy(dtype=float)
    for name, (mask, color, ls) in cls.items():
        h, _ = np.histogram(p[mask], P_EDGES)
        ax.plot(p_centers, h / mask.sum(), color=color, linestyle=ls, linewidth=2, label=name.capitalize())
    # thresholds differ per fold: approximate each by the lowest p predicted casual
    pred = preds[m]
    thr = pred[pred["pred"] == 1].groupby("fold")["p"].min()
    ax.axvline(thr.mean(), color=INK_2, linestyle=":", linewidth=1.5,
               label="Threshold (mean over folds)")
    ovl_p = ovl.loc[ovl["variable"] == f"p_{m}", "ovl"].item()
    base_style(ax, f"({'ab'[i]}) {LABELS[m]} (overlap = {ovl_p:.2f}, "
                   f"thresholds {thr.min():.2f}\u2013{thr.max():.2f})",
               "Predicted probability of casual" if i == len(MODELS) - 1 else "",
               "Share of the group's trips")
    if i > 0:
        ax.get_legend().remove()   # one legend is enough
save_fig(fig, "overlap_probability")

print(f"\ntables  -> {TABLE_DIR}")
print(f"figures -> {FIG_DIR}")
