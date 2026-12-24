"""De-biasing engine.

Method A - **Feature masking**: keep only features that pass the stability criterion
            (verdict == STABLE, or FSS >= a user threshold).
Method B - **Reliability-based down-weighting**: every feature gets a reliability weight
            ``w_f = (FSS_f / 100) ** power`` clipped to ``[min_weight, 1]``.  How the weight is
            used depends on the model family (see ``classifiers.build_model``):

* Logistic regression / MLP : standardised inputs are multiplied by ``w_f``
  (with L2 regularisation a smaller input scale means a costlier coefficient, so the
  model is pushed away from the feature - a *soft prior*, not a hard guarantee).
* Random forest             : ``ReliabilityWeightedForest`` - each tree sees feature *f*
  only with probability ``w_f`` (random-subspace with reliability-proportional inclusion).
* LightGBM                  : native per-feature gain multiplier ``feature_contri``.
* XGBoost                   : native ``feature_weights`` (column sampling probabilities).

NOTE: multiplying raw columns by a constant has no effect on tree models, so it is
deliberately *not* used for them.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


@dataclass
class DebiasConfig:
    method: str = "mask"                # "none" | "mask" | "weight"
    fss_threshold: float | None = None  # None => use the STABLE/SHORTCUT verdict; else keep FSS >= threshold
    min_features: int = 5               # safety net: never keep fewer features than this
    weight_power: float = 1.0
    min_weight: float = 0.05


def select_features(fss: pd.DataFrame, cfg: DebiasConfig | None = None) -> dict:
    """Return a serialisable plan: original / selected / removed feature lists and weights."""
    cfg = cfg or DebiasConfig()
    all_feats = fss["feature"].tolist()
    weights = {f: 1.0 for f in all_feats}
    if cfg.method == "none":
        selected = list(all_feats)
    elif cfg.method == "mask":
        if cfg.fss_threshold is None:
            keep = fss["verdict"] == "STABLE"
        else:
            keep = fss["fss"] >= cfg.fss_threshold
        selected = fss.loc[keep, "feature"].tolist()
        if len(selected) < cfg.min_features:           # fall back to the best-N by FSS
            selected = fss.nlargest(cfg.min_features, "fss")["feature"].tolist()
    elif cfg.method == "weight":
        selected = list(all_feats)
        w = (fss["fss"] / 100.0).clip(0, 1) ** cfg.weight_power
        w = w.clip(lower=cfg.min_weight, upper=1.0)
        weights = dict(zip(fss["feature"], w.round(6)))
    else:
        raise ValueError(f"unknown de-biasing method '{cfg.method}'")
    removed = [f for f in all_feats if f not in selected]
    return {
        "config": asdict(cfg),
        "original_features": all_feats,
        "selected_features": selected,
        "removed_features": removed,
        "weights": {f: float(weights[f]) for f in selected},
    }
