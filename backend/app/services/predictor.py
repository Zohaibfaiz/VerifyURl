"""Prediction service for ``POST /api/predict`` and local SHAP explanations.

Uses the final pooled models produced by the latest pipeline run (RF de-biased = primary,
RF baseline = comparison).  The submitted URL is only parsed as a string - never requested.
"""
from __future__ import annotations

import threading

import numpy as np

from ..ml import classifiers as clf
from ..ml.explainability import local_contributions, shap_available
from ..ml.feature_extraction import FEATURE_DOCS, extract_url_features
from .results import NotReady, read_json

_cache: dict[str, dict] = {}
_lock = threading.Lock()


def _load(tag: str, model_key: str = "rf") -> dict:
    final = read_json("final_models.json")
    entry = next((m for m in final["models"] if m["model"] == model_key and m["tag"] == tag), None)
    if entry is None:
        raise NotReady(f"No final '{model_key}' ({tag}) model - run the pipeline first.")
    with _lock:
        if entry["name"] not in _cache:
            blob = clf.load_model(entry["name"])
            model, meta = blob["model"], blob["meta"]
            explainer = None
            if shap_available() and model_key in ("rf", "lgbm", "xgb"):
                try:
                    import shap
                    explainer = shap.TreeExplainer(model)
                except Exception:                                     # pragma: no cover
                    explainer = None
            _cache[entry["name"]] = {"model": model, "meta": meta, "explainer": explainer, "entry": entry}
        return _cache[entry["name"]]


def predict_url(url: str, model_key: str = "rf", top_n: int = 5) -> dict:
    feats = extract_url_features(url)
    if feats.get("ValidURL", 0) < 1:
        raise ValueError("The text could not be parsed as a URL (no hostname found).")
    out: dict = {"url": url}
    for tag in ("debiased", "baseline"):
        bundle = _load(tag, model_key)
        meta = bundle["meta"]
        cols = meta["features"]
        x = np.array([feats[c] for c in cols], dtype=np.float32)
        proba = float(bundle["model"].predict_proba(x.reshape(1, -1))[0, 1])
        med = np.array([meta["medians"][c] for c in cols], dtype=np.float32)
        contrib, method = local_contributions(bundle["model"], x, cols, med, bundle["explainer"])
        contrib.sort(key=lambda r: -abs(r["contribution"]))
        res = {
            "prediction": "phishing" if proba >= 0.5 else "benign",
            "phishing_probability": proba,
            "confidence": proba if proba >= 0.5 else 1 - proba,
            "explanation_method": method,
            "top_contributions": [{**r, "direction": "phishing" if r["contribution"] > 0 else "benign",
                                   "description": FEATURE_DOCS.get(r["feature"], ("", ""))[1]}
                                  for r in contrib[:top_n]],
            "n_features_used": len(cols),
            "model": bundle["entry"]["model_name"],
            "run_id": meta.get("run_id"),
        }
        out["prediction" if tag == "debiased" else "baseline_model"] = res if tag == "debiased" else res
    # flatten: the de-biased result is the primary answer
    primary = out.pop("prediction")
    out.update(primary)
    used = set(_load("debiased", model_key)["meta"]["features"])
    out["features"] = [{"feature": k, "value": float(v), "used_by_debiased_model": k in used}
                       for k, v in feats.items() if k != "ValidURL"]
    out["note"] = ("Prediction comes from a model trained on pooled public datasets using only STABLE URL features. "
                   "Lexical URL features alone cannot be fully reliable; treat the result as a research signal.")
    return out
