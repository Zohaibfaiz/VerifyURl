"""SHAP explainability (graceful fallback when SHAP is not installed).

SHAP importance describes what a *model* relies on.  It is NOT a measure of
cross-dataset feature stability (that is FSS) and is supporting evidence only.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

try:
    import shap
except Exception:                                   # pragma: no cover
    shap = None


def shap_available() -> bool:
    return shap is not None


def _positive_class_values(sv) -> np.ndarray:
    """Normalise the many SHAP return shapes to (n_samples, n_features) for class 1."""
    if isinstance(sv, list):
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:
        return sv[:, :, 1]
    return sv


def tree_shap_values(model, X: pd.DataFrame) -> np.ndarray:
    explainer = shap.TreeExplainer(model)
    return _positive_class_values(explainer.shap_values(X.to_numpy(np.float32)))


def global_shap(model, X: pd.DataFrame, plot_dir: Path, tag: str, title: str,
                make_plots: bool = True) -> dict:
    """Mean |SHAP|, beeswarm summary plot and bar plot for a tree model. Returns serialisable dict."""
    if shap is None:
        return {"available": False, "reason": "SHAP is not installed"}
    sv = tree_shap_values(model, X)
    mean_abs = np.abs(sv).mean(axis=0)
    imp = dict(zip(X.columns, map(float, mean_abs)))
    out = {"available": True, "mean_abs_shap": imp, "n_samples": int(len(X)), "plots": {}}
    if make_plots:
        plot_dir.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(9, 7))
        shap.summary_plot(sv, X.to_numpy(np.float32), feature_names=list(X.columns), show=False, max_display=20)
        plt.title(title)
        plt.tight_layout()
        p = plot_dir / f"shap_summary{tag}.png"
        plt.savefig(p, dpi=130)
        plt.close()
        out["plots"]["beeswarm"] = p.name
        plt.figure(figsize=(8, 6))
        shap.summary_plot(sv, X.to_numpy(np.float32), feature_names=list(X.columns), plot_type="bar",
                          show=False, max_display=20)
        plt.title(title + " - mean |SHAP|")
        plt.tight_layout()
        p = plot_dir / f"shap_bar{tag}.png"
        plt.savefig(p, dpi=130)
        plt.close()
        out["plots"]["bar"] = p.name
    # dependence data for the top-3 features (points for UI scatter)
    top = sorted(imp, key=imp.get, reverse=True)[:3]
    dep = {}
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), min(len(X), 300), replace=False)
    for f in top:
        j = list(X.columns).index(f)
        dep[f] = [[float(X.iloc[i, j]), float(sv[i, j])] for i in idx]
    out["dependence"] = dep
    return out


def occlusion_contributions(model, x: np.ndarray, medians: np.ndarray, features: list[str]) -> list[dict]:
    """Fallback local explanation: change in P(phishing) when a feature is replaced by its median."""
    base = float(model.predict_proba(x.reshape(1, -1))[0, 1])
    rows = []
    for j, f in enumerate(features):
        x2 = x.copy()
        x2[j] = medians[j]
        rows.append({"feature": f, "value": float(x[j]),
                     "contribution": base - float(model.predict_proba(x2.reshape(1, -1))[0, 1])})
    return rows


def local_contributions(model, x: np.ndarray, features: list[str], medians: np.ndarray,
                        explainer=None) -> tuple[list[dict], str]:
    """Per-feature contribution to P(phishing) for ONE sample.  Returns (rows, method)."""
    if shap is not None:
        try:
            ex = explainer or shap.TreeExplainer(model)
            sv = _positive_class_values(ex.shap_values(x.reshape(1, -1)))[0]
            return [{"feature": f, "value": float(v), "contribution": float(c)}
                    for f, v, c in zip(features, x, sv)], "TreeSHAP"
        except Exception as exc:                                    # pragma: no cover
            log.warning("SHAP local explanation failed (%s); using occlusion", exc)
    return occlusion_contributions(model, x, medians, features), "occlusion (median replacement)"
