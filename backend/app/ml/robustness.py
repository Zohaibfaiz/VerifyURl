"""Shortcut-flip robustness test (offline, feature-space).

THREAT MODEL (documented, deliberately limited)
-----------------------------------------------
* The attacker can craft the *lexical form* of the phishing URL (path/query/sub-domains,
  scheme, obfuscation, digits ...).  Features bound to domain registration
  (domain length, TLD, ...) are treated as NOT freely controllable in the "fixed" attack.
* The attacker knows the classifier is URL-lexical, but not its weights (the *fixed* attack
  flips a pre-selected feature set; the *adaptive* attack picks, per model, the most
  influential controllable features - a stronger, white-box-style stress test).
* Each chosen feature is replaced by the **median of benign samples in the TRAINING set**
  (no test statistics are used).
* Dependent ratio features are recomputed from their (modified) counts so that a sample
  stays internally consistent (ratios clipped to [0, 1]).
* This is a *feature-space* test.  It does NOT prove that every flipped combination is
  realisable as a working phishing URL, and it never fetches any URL.

Evasion rate = (# manipulated phishing samples predicted benign) / (# manipulated samples) x 100.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import ATTACK_PREFERRED

# Not freely controllable by an attacker who must register a domain
REGISTRATION_BOUND = {"DomainLength", "TLDLength", "IsCommonTLD", "HostnameLength", "HostEntropy",
                      "HasPunycode", "IsDomainIP", "DigitsInHost", "HyphensInHost"}

# ratio feature -> numerator count features (all divided by URLLength)
RATIO_FORMULAS: dict[str, list[str]] = {
    "DegitRatioInURL": ["NoOfDegitsInURL"],
    "LetterRatioInURL": ["NoOfLettersInURL"],
    "ObfuscationRatio": ["NoOfObfuscatedChar"],
    "SpacialCharRatioInURL": ["NoOfOtherSpecialCharsInURL", "NoOfQMarkInURL", "NoOfEqualsInURL",
                              "NoOfAmpersandInURL"],
}


def benign_medians(X_train: pd.DataFrame, y_train: np.ndarray) -> dict[str, float]:
    """Median of every feature over BENIGN training rows (the only statistic the attacker uses)."""
    return X_train.loc[np.asarray(y_train) == 0].median().to_dict()


def flip_features(X: pd.DataFrame, flip: list[str], medians: dict[str, float]) -> pd.DataFrame:
    """Return a copy of X with ``flip`` columns set to benign medians and dependent ratios recomputed."""
    Xf = X.copy()
    for f in flip:
        Xf[f] = np.float32(medians[f])
    length = Xf["URLLength"].clip(lower=1) if "URLLength" in Xf else None
    for ratio, nums in RATIO_FORMULAS.items():
        if ratio in Xf and length is not None and (ratio in flip or "URLLength" in flip or any(n in flip for n in nums)):
            if ratio in flip:                      # ratio itself was flipped explicitly -> keep that value
                continue
            Xf[ratio] = (Xf[nums].sum(axis=1) / length).clip(0, 1).astype("float32")
    return Xf


def controllable_candidates(features: list[str], include_all_lexical: bool) -> list[str]:
    if include_all_lexical:
        return [f for f in features if f not in REGISTRATION_BOUND]
    return [f for f in ATTACK_PREFERRED if f in features]


def pick_attack_features(importance: dict[str, float], candidates: list[str], k: int) -> list[str]:
    """Top-k candidates by model importance (ties / missing importance -> preference order)."""
    order = {f: i for i, f in enumerate(ATTACK_PREFERRED)}
    ranked = sorted(candidates, key=lambda f: (-importance.get(f, 0.0), order.get(f, 99)))
    return ranked[:k]


def attack_model(model, cols: list[str], X_phish: pd.DataFrame, X_flipped: pd.DataFrame,
                 threshold: float = 0.5) -> dict[str, float]:
    """Compare detection before / after manipulation for one model."""
    p0 = model.predict_proba(X_phish[cols].to_numpy(np.float32))[:, 1]
    p1 = model.predict_proba(X_flipped[cols].to_numpy(np.float32))[:, 1]
    d0, d1 = p0 >= threshold, p1 >= threshold
    n = len(d0)
    return {
        "n_phishing": int(n),
        "original_detection_rate": float(d0.mean()) if n else float("nan"),
        "manipulated_detection_rate": float(d1.mean()) if n else float("nan"),
        "evasion_rate": float(1 - d1.mean()) if n else float("nan"),
        "induced_evasion_rate": float((d0 & ~d1).sum() / max(d0.sum(), 1)),
    }
