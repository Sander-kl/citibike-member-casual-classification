"""
Model definitions + per-fold preprocessing.

Module: imported by tune.py, run_cv.py, final_test.py and interpretability.py.

Every model has the same interface:

    model = Model("logreg")
    model.fit(X_fit, y_fit, X_inner, y_inner)   # step 1 (+ early stopping)
    p_inner = model.predict_proba(X_inner)      # step 2: choose threshold
    model.refit(X_full, y_full)                 # step 3
    p_val = model.predict_proba(X_val)          # step 4

X is the output of prepare_data.build_xy(..., encoding="tree"):
numbers stay numbers, rideable_type / boroname stay pandas 'category',
NaN is still NaN. All filling, encoding and scaling happens HERE, fitted
on the training rows only (fit, or full at the refit) -> no leakage.

Settings: every model starts from DEFAULT_PARAMS below. If tune.py has
written outputs/tables/best_params.json, those tuned values replace the defaults
automatically (run_cv.py then uses them). tune.py passes its own values with
Model(name, params=..., use_tuned=False).

Models (default settings):
    majority : always predicts the most common class (member) -> floor
  traditional
    logreg   : Logistic Regression, class weights
    tree     : Decision Tree, class weights, min. 100 trips per leaf
    forest   : Random Forest, 200 trees, each on a 20% sample of the
               training rows (keeps 6.3M rows feasible), class weights
  modern
    xgboost  : XGBoost, class weights, early stopping on the inner slice
    lightgbm : LightGBM, class weights, early stopping on the inner slice
    nn       : feed-forward neural network (PyTorch), 2 hidden layers,
               class weights, early stopping per epoch on the inner slice

Early stopping: the best number of trees / epochs is found on the inner
slice in step 1 and reused at the refit in step 3 (stored in best_iteration).
"""

# %% setup: make modeling/ importable (run from the repo root)
import sys
if "modeling" not in sys.path:
    sys.path.insert(0, "modeling")

# %% imports
import json
import os

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from config import SEED, DEVICE, TABLE_DIR

# CPU threads per model: the cores SLURM assigned (SLURM_CPUS_PER_TASK) on
# GPU4EDU, otherwise all cores. n_jobs=-1 on the cluster would start one
# thread per core of the whole node on 4 assigned cores (over-subscription).
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))

MODEL_NAMES = ["majority", "logreg", "tree", "forest", "xgboost", "lightgbm", "nn"]

# Columns one-hot encoded for Logistic Regression and the NN, so each hour /
# day gets its own effect instead of a linear trend. Trees split the ordinal
# codes directly.
ONEHOT_FOR_LINEAR = ["hour_of_day", "day_of_week", "month",
                     "rideable_type", "boroname"]

# Default settings per model: the values used until tuning has run. Only the
# settings tune.py searches over are listed; everything else is fixed below.
DEFAULT_PARAMS = {
    "majority": {},
    "logreg":   {"C": 1.0},
    "tree":     {"max_depth": None, "min_samples_leaf": 100},
    "forest":   {"min_samples_leaf": 50, "max_features": "sqrt"},
    "xgboost":  {"max_depth": 8, "min_child_weight": 1},
    "lightgbm": {"num_leaves": 63, "min_child_samples": 100},
    "nn":       {"hidden": [256, 128], "lr": 1e-3, "dropout": 0.2},
}

# Written by tune.py (python modeling/tune.py summary)
TUNED_PARAMS_PATH = TABLE_DIR / "best_params.json"


def load_tuned() -> dict:
    """Tuned settings per model, or {} when tuning has not run yet."""
    if TUNED_PARAMS_PATH.exists():
        return json.loads(TUNED_PARAMS_PATH.read_text())
    return {}


# Early stopping patience: stop after this many trees without improvement
# (GBMs), or this many epochs without improvement (NN).
PATIENCE_TREES = 100
PATIENCE_EPOCHS = 3


def resolve_device() -> str:
    """'cuda' when DEVICE is 'auto' and a GPU is available, otherwise 'cpu'."""
    if DEVICE != "auto":
        return DEVICE
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# %% preprocessing
class Preprocessor:
    """
    Fill gaps, then optionally one-hot encode, scale, or turn categories into
    integer codes. Everything is learned on the training rows only.

    onehot : dummies for ONEHOT_FOR_LINEAR          (logreg, nn)
    scale  : mean 0 / std 1 for real numbers        (logreg, nn)
    codes  : categories -> integer codes            (scikit-learn trees)
    none   : categories stay pandas 'category'      (xgboost, lightgbm)
    """

    def __init__(self, onehot=False, scale=False, codes=False):
        self.onehot, self.scale, self.codes = onehot, scale, codes

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        """Learn fill values, dummy levels and scaling on the training rows."""
        self.cat_cols = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        self.num_cols = [c for c in X.columns if c not in self.cat_cols]

        # values used to fill gaps (training rows only)
        self.fill = {c: X[c].median() for c in self.num_cols}
        self.fill.update({c: X[c].mode().iloc[0] for c in self.cat_cols})

        # one-hot: the categories seen in training; unseen values -> all zeros
        self.dummy_cols = [c for c in ONEHOT_FOR_LINEAR if c in X.columns] if self.onehot else []
        Xf = self._fill(X)
        self.levels = {c: sorted(Xf[c].dropna().unique().tolist()) for c in self.dummy_cols}

        # scaling: only real numbers, not 0/1 indicators or dummies
        if self.scale:
            self.scale_cols = [c for c in self.num_cols
                               if c not in self.dummy_cols and not c.endswith("_missing")
                               and c != "is_weekend"]
            self.mean = Xf[self.scale_cols].mean()
            self.std = Xf[self.scale_cols].std().replace(0, 1)
        return self

    def _fill(self, X: pd.DataFrame) -> pd.DataFrame:
        """Median (numeric) / mode (categorical) imputation with the fitted values."""
        X = X.copy()
        for c, v in self.fill.items():
            if X[c].isna().any():
                X[c] = X[c].fillna(v)
        return X

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fill, scaling, one-hot and/or category codes as fitted."""
        X = self._fill(X)
        if self.scale:
            X[self.scale_cols] = ((X[self.scale_cols] - self.mean) / self.std).astype("float32")
        if self.dummy_cols:
            parts = [X.drop(columns=self.dummy_cols)]
            for c in self.dummy_cols:
                vals = X[c].astype(object).to_numpy()
                parts.append(pd.DataFrame(
                    {f"{c}={lv}": (vals == lv).astype("int8") for lv in self.levels[c]},
                    index=X.index))
            X = pd.concat(parts, axis=1)
        if self.codes:
            for c in self.cat_cols:
                if c in X.columns:
                    X[c] = X[c].cat.codes.astype("int16")
        return X


# %% neural network (PyTorch)
class TorchMLP:
    """
    Feed-forward network: inputs -> hidden layers -> 1, ReLU, dropout
    (default 256 -> 128, dropout 0.2, learning rate 0.001).
    Same fit / predict_proba interface as the scikit-learn models.

    With early stopping (fit with X_val): after every epoch the log loss on
    the inner slice is computed; training stops after PATIENCE_EPOCHS epochs
    without improvement and the best epoch is kept.
    Without early stopping (refit): trains for exactly max_epochs epochs.
    """

    def __init__(self, max_epochs=50, batch_size=4096, lr=1e-3,
                 hidden=(256, 128), dropout=0.2, device="cpu"):
        self.max_epochs, self.batch_size, self.lr = max_epochs, batch_size, lr
        self.hidden, self.dropout = list(hidden), dropout
        self.device = device
        self.classes_ = np.array([0, 1])
        self.best_epoch_ = None

    def _tensor(self, X):
        import torch
        return torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)

    def _logloss(self, X, y) -> float:
        """Binary log loss, used for early stopping."""
        p = np.clip(self.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def fit(self, X, y, X_val=None, y_val=None):
        import torch
        from torch import nn
        torch.manual_seed(SEED)
        torch.set_num_threads(N_JOBS)

        Xt, yt = self._tensor(X), self._tensor(y)
        layers, width = [], Xt.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(self.dropout)]
            width = h
        self.net = nn.Sequential(*layers, nn.Linear(width, 1)).to(self.device)

        # class weights: casual trips count (members / casual) times as much
        pos_weight = torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1)], device=self.device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        gen = torch.Generator(device="cpu").manual_seed(SEED)

        best_loss, best_state, waited = np.inf, None, 0
        for epoch in range(1, self.max_epochs + 1):
            self.net.train()
            order = torch.randperm(len(Xt), generator=gen).to(self.device)
            for i in range(0, len(Xt), self.batch_size):
                idx = order[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx]).squeeze(1), yt[idx])
                loss.backward()
                opt.step()

            if X_val is None:
                continue
            val_loss = self._logloss(X_val, np.asarray(y_val))
            if val_loss < best_loss - 1e-5:
                best_loss, waited, self.best_epoch_ = val_loss, 0, epoch
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                waited += 1
                if waited >= PATIENCE_EPOCHS:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, X) -> np.ndarray:
        import torch
        self.net.eval()
        Xt = self._tensor(X)
        out = []
        with torch.no_grad():
            for i in range(0, len(Xt), 65536):
                out.append(torch.sigmoid(self.net(Xt[i:i + 65536]).squeeze(1)).cpu().numpy())
        p = np.concatenate(out)
        return np.column_stack([1 - p, p])


# %% models
class Model:
    """One interface for every model; see the module description for the order."""

    def __init__(self, name: str, params: dict | None = None, use_tuned: bool = True):
        """
        params    : settings to use instead of the defaults (tune.py)
        use_tuned : take best_params.json into account when it exists
        Order: DEFAULT_PARAMS, then tuned values, then params.
        """
        if name not in MODEL_NAMES:
            raise ValueError(f"unknown model '{name}', choose from {MODEL_NAMES}")
        self.name = name
        self.params = dict(DEFAULT_PARAMS[name])
        if use_tuned:
            self.params.update(load_tuned().get(name, {}))
        if params:
            unknown = set(params) - set(DEFAULT_PARAMS[name])
            if unknown:
                raise ValueError(f"{name}: unknown settings {unknown}")
            self.params.update(params)
        self.best_iteration = None      # trees (xgboost, lightgbm) or epochs (nn)
        self.device = resolve_device()

    # --- building blocks -------------------------------------------------
    def _new_preprocessor(self) -> Preprocessor:
        """Preprocessing per model family (see the Preprocessor docstring)."""
        if self.name in ("logreg", "nn"):
            return Preprocessor(onehot=True, scale=True)
        if self.name in ("tree", "forest"):
            return Preprocessor(codes=True)
        return Preprocessor()            # majority, xgboost, lightgbm

    def _new_estimator(self, y=None, n_iter=None):
        """n_iter: fixed number of trees / epochs for the refit (from early stopping)."""
        p = self.params
        if self.name == "majority":
            return DummyClassifier(strategy="most_frequent")

        if self.name == "logreg":
            return LogisticRegression(class_weight="balanced", C=p["C"],
                                      max_iter=1000, random_state=SEED)

        if self.name == "tree":
            return DecisionTreeClassifier(class_weight="balanced",
                                          max_depth=p["max_depth"],
                                          min_samples_leaf=p["min_samples_leaf"],
                                          random_state=SEED)

        if self.name == "forest":
            return RandomForestClassifier(n_estimators=200, max_samples=0.2,
                                          min_samples_leaf=p["min_samples_leaf"],
                                          max_features=p["max_features"],
                                          class_weight="balanced_subsample",
                                          n_jobs=N_JOBS, random_state=SEED)

        if self.name == "xgboost":
            import xgboost as xgb
            return xgb.XGBClassifier(
                n_estimators=n_iter or 5000,
                early_stopping_rounds=None if n_iter else PATIENCE_TREES,
                learning_rate=0.1, max_depth=p["max_depth"],
                min_child_weight=p["min_child_weight"],
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=(len(y) - y.sum()) / max(y.sum(), 1),   # class weights
                tree_method="hist", enable_categorical=True,
                eval_metric="logloss", device=self.device,
                random_state=SEED, n_jobs=N_JOBS,
            )

        if self.name == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(
                n_estimators=n_iter or 5000,     # upper limit; early stopping decides
                learning_rate=0.1,
                num_leaves=p["num_leaves"],
                min_child_samples=p["min_child_samples"],
                subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=N_JOBS,
                verbose=-1,
            )

        if self.name == "nn":
            return TorchMLP(max_epochs=n_iter or 50, lr=p["lr"], hidden=p["hidden"],
                            dropout=p["dropout"], device=self.device)

    # --- the four steps --------------------------------------------------
    def fit(self, X, y, X_inner=None, y_inner=None) -> "Model":
        """Step 1: fit on the fit rows. GBMs and the NN also stop early on the inner slice."""
        self.prep = self._new_preprocessor().fit(X)
        Xp = self.prep.transform(X)
        self.est = self._new_estimator(y=y)
        has_inner = X_inner is not None

        if self.name == "lightgbm" and has_inner:
            import lightgbm as lgb
            self.est.fit(Xp, y, eval_set=[(self.prep.transform(X_inner), y_inner)],
                         eval_metric="binary_logloss",
                         callbacks=[lgb.early_stopping(PATIENCE_TREES, verbose=False)])
            self.best_iteration = int(self.est.best_iteration_)

        elif self.name == "xgboost" and has_inner:
            self.est.fit(Xp, y, eval_set=[(self.prep.transform(X_inner), y_inner)],
                         verbose=False)
            self.best_iteration = int(self.est.best_iteration) + 1   # 0-based -> count

        elif self.name == "nn" and has_inner:
            self.est.fit(Xp, y, self.prep.transform(X_inner), y_inner)
            self.best_iteration = self.est.best_epoch_

        else:
            self.est.fit(Xp, y)
        return self

    def refit(self, X, y) -> "Model":
        """Step 3: fit again on fit + inner, same settings (and same number of trees / epochs)."""
        self.prep = self._new_preprocessor().fit(X)
        self.est = self._new_estimator(y=y, n_iter=self.best_iteration)
        self.est.fit(self.prep.transform(X), y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Probability of 'casual' (class 1) for every row."""
        proba = self.est.predict_proba(self.prep.transform(X))
        classes = list(self.est.classes_)
        return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X))
