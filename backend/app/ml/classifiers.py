"""The five classifier families + model-specific reliability weighting."""
from __future__ import annotations

import logging
import time
from typing import Any

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..core.config import MODELS_DIR, RANDOM_STATE

log = logging.getLogger(__name__)

try:
    import lightgbm as lgb
except Exception:                                   # pragma: no cover
    lgb = None
try:
    import xgboost as xgb
except Exception:                                   # pragma: no cover
    xgb = None

MODEL_DISPLAY = {
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "lgbm": "LightGBM",
    "xgb": "XGBoost",
    "mlp": "MLP (64→32)",
}
MODEL_KEYS = list(MODEL_DISPLAY)


def available_models() -> dict[str, bool]:
    return {"logreg": True, "rf": True, "lgbm": lgb is not None, "xgb": xgb is not None, "mlp": True}


def default_params(name: str) -> dict[str, Any]:
    return {
        "logreg": {"max_iter": 2000, "C": 1.0},
        "rf": {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
        "lgbm": {"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 31},
        "xgb": {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6},
        "mlp": {"hidden_layer_sizes": (64, 32), "max_iter": 300, "alpha": 1e-4},
    }[name]


# ----------------------------------------------------------------------------
# Random forest with reliability-proportional feature inclusion
# ----------------------------------------------------------------------------
class ReliabilityWeightedForest(BaseEstimator, ClassifierMixin):
    """Random subspace forest: tree *t* may use feature *f* with probability ``w_f``.

    This is a technically valid way of reducing the influence of unreliable
    features inside a bagged-tree ensemble (scaling columns would do nothing).
    """

    def __init__(self, weights=None, n_estimators=300, max_depth=None, min_samples_leaf=1,
                 class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1):
        self.weights = weights
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n, p = X.shape
        w = np.ones(p) if self.weights is None else np.asarray(self.weights, dtype=float)
        rng = np.random.default_rng(self.random_state)
        masks = rng.random((self.n_estimators, p)) < w[None, :]
        for m in masks:                                   # never leave a tree without features
            if not m.any():
                m[int(np.argmax(w))] = True
        seeds = rng.integers(0, 2**31 - 1, size=(self.n_estimators, 2))

        def _fit_one(mask, s_boot, s_tree):
            r = np.random.default_rng(int(s_boot))
            idx = r.integers(0, n, n)
            t = DecisionTreeClassifier(max_features="sqrt", max_depth=self.max_depth,
                                       min_samples_leaf=self.min_samples_leaf,
                                       class_weight=self.class_weight, random_state=int(s_tree))
            t.fit(X[idx][:, mask], y[idx])
            return t

        self.estimators_ = joblib.Parallel(n_jobs=self.n_jobs)(
            joblib.delayed(_fit_one)(masks[i], seeds[i, 0], seeds[i, 1]) for i in range(self.n_estimators))
        self.masks_ = masks
        imp = np.zeros(p)
        for t, m in zip(self.estimators_, masks):
            imp[m] += t.feature_importances_
        self.feature_importances_ = imp / max(imp.sum(), 1e-12)
        self.n_features_in_ = p
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        proba = np.zeros((X.shape[0], len(self.classes_)))
        for t, m in zip(self.estimators_, self.masks_):
            proba += t.predict_proba(X[:, m])
        return proba / len(self.estimators_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ColumnScaler(BaseEstimator, TransformerMixin):
    """Multiply every (already standardised) column by its reliability weight. Picklable."""

    def __init__(self, weights=None):
        self.weights = weights

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float64) * np.asarray(self.weights, dtype=np.float64)


def _scale_by(w):
    return ColumnScaler(weights=np.asarray(w, dtype=np.float64))


# ----------------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------------
def build_model(name: str, params: dict | None = None, weights: np.ndarray | None = None,
                y_train: np.ndarray | None = None, seed: int = RANDOM_STATE):
    """Create an *unfitted* estimator.  ``weights`` (aligned with the input columns)
    activates reliability-based down-weighting in the model-specific way."""
    p = {**default_params(name), **(params or {})}
    if name == "logreg":
        steps = [("scale", StandardScaler())]
        if weights is not None:
            steps.append(("reliability", _scale_by(weights)))
        steps.append(("clf", LogisticRegression(max_iter=p["max_iter"], C=p["C"], class_weight="balanced",
                                                 random_state=seed)))
        return Pipeline(steps)
    if name == "mlp":
        steps = [("scale", StandardScaler())]
        if weights is not None:
            steps.append(("reliability", _scale_by(weights)))
        steps.append(("clf", MLPClassifier(hidden_layer_sizes=tuple(p["hidden_layer_sizes"]), max_iter=p["max_iter"],
                                           alpha=p["alpha"], early_stopping=True, n_iter_no_change=10,
                                           random_state=seed)))
        return Pipeline(steps)
    if name == "rf":
        if weights is not None:
            return ReliabilityWeightedForest(weights=weights, n_estimators=p["n_estimators"],
                                             max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                             random_state=seed)
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                      min_samples_leaf=p["min_samples_leaf"], class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=seed)
    if name == "lgbm":
        if lgb is None:
            raise RuntimeError("LightGBM is not installed")
        kw = {}
        if weights is not None:
            kw["feature_contri"] = [float(x) for x in weights]
        return lgb.LGBMClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                  num_leaves=p["num_leaves"], class_weight="balanced", random_state=seed,
                                  n_jobs=-1, verbose=-1, **kw)
    if name == "xgb":
        if xgb is None:
            raise RuntimeError("XGBoost is not installed")
        spw = 1.0
        if y_train is not None:
            pos = max(int((np.asarray(y_train) == 1).sum()), 1)
            spw = max((len(y_train) - pos) / pos, 1e-3)
        kw = {"colsample_bynode": 0.6} if weights is not None else {}
        return xgb.XGBClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                 max_depth=p["max_depth"], objective="binary:logistic", eval_metric="logloss",
                                 tree_method="hist", scale_pos_weight=spw, random_state=seed, n_jobs=-1, **kw)
    raise ValueError(f"unknown model '{name}'")


def fit_model(model, X: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Fit and return the training time in seconds."""
    t0 = time.perf_counter()
    if xgb is not None and isinstance(model, xgb.XGBClassifier) and weights is not None:
        model.fit(X, y, feature_weights=np.asarray(weights, dtype=np.float32))
    else:
        model.fit(X, y)
    return time.perf_counter() - t0


def predict_proba1(model, X: np.ndarray) -> np.ndarray:
    """Probability of the positive (phishing = 1) class."""
    return model.predict_proba(X)[:, 1]


def feature_importance(model, features: list[str]) -> dict[str, float]:
    """Model-native importance (|coef| for linear, impurity/gain for trees, NaN for MLP)."""
    est = model.named_steps["clf"] if isinstance(model, Pipeline) else model
    if hasattr(est, "feature_importances_"):
        v = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        v = np.abs(np.asarray(est.coef_)).ravel()
        if isinstance(model, Pipeline) and "reliability" in model.named_steps:
            pass
    else:
        return {}
    s = v.sum()
    v = v / s if s > 0 else v
    return dict(zip(features, map(float, v)))


def save_model(model, path_name: str, meta: dict) -> str:
    path = MODELS_DIR / f"{path_name}.joblib"
    joblib.dump({"model": model, "meta": meta}, path)
    return str(path)


def load_model(path_name: str):
    return joblib.load(MODELS_DIR / f"{path_name}.joblib")
