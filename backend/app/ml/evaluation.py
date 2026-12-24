"""Evaluation engine: metrics, bootstrap CIs, McNemar's test, ROC/PR curves.

Positive class = PHISHING (label 1).
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

from ..core.config import RANDOM_STATE


def metrics_from_counts(tn: float, fp: float, fn: float, tp: float) -> dict[str, float]:
    n = tn + fp + fn + tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    tpr, tnr = rec, (tn / (tn + fp) if (tn + fp) else 0.0)
    return {
        "accuracy": (tn + tp) / n if n else 0.0,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
        "balanced_accuracy": (tpr + tnr) / 2,
    }


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    """Full metric set for binary predictions (positive = phishing)."""
    y_true = np.asarray(y_true).astype(int)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    m = metrics_from_counts(tn, fp, fn, tp)
    both = len(np.unique(y_true)) == 2
    m["roc_auc"] = float(roc_auc_score(y_true, proba)) if both else float("nan")
    m["pr_auc"] = float(average_precision_score(y_true, proba)) if both else float("nan")
    m.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "n": int(len(y_true)),
              "n_phishing": int((y_true == 1).sum()), "n_benign": int((y_true == 0).sum())})
    return m


def bootstrap_ci(y_true: np.ndarray, proba: np.ndarray, n_boot: int = 200, alpha: float = 0.05,
                 seed: int = RANDOM_STATE, auc_subsample: int = 20000) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CIs.

    Accuracy / precision / recall / F1 depend only on the 4 confusion-matrix cells, and
    resampling rows with replacement yields cell counts ~ Multinomial(n, cell_probs), so we
    draw those directly (exactly equivalent, and O(1) per replicate).  ROC-AUC needs scores,
    so it uses real row resampling on (at most) ``auc_subsample`` rows.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    n = tn + fp + fn + tp
    draws = rng.multinomial(n, np.array([tn, fp, fn, tp]) / n, size=n_boot)
    res = {k: [] for k in ("accuracy", "precision", "recall", "f1", "balanced_accuracy")}
    for t_n, f_p, f_n, t_p in draws:
        m = metrics_from_counts(t_n, f_p, f_n, t_p)
        for k in res:
            res[k].append(m[k])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out = {k: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) for k, v in res.items()}

    if len(np.unique(y_true)) == 2:
        idx_all = np.arange(len(y_true))
        if len(idx_all) > auc_subsample:
            idx_all = rng.choice(idx_all, auc_subsample, replace=False)
        yt, pp = y_true[idx_all], proba[idx_all]
        aucs = []
        for _ in range(min(n_boot, 100)):
            i = rng.integers(0, len(yt), len(yt))
            if len(np.unique(yt[i])) == 2:
                aucs.append(roc_auc_score(yt[i], pp[i]))
        if aucs:
            out["roc_auc"] = (float(np.percentile(aucs, lo)), float(np.percentile(aucs, hi)))
    return out


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """McNemar's test on paired predictions of models A (baseline) and B (de-biased).

    b = #(A correct, B wrong), c = #(A wrong, B correct).
    Exact two-sided binomial test when b + c < 25, otherwise chi-square with continuity correction.
    """
    y = np.asarray(y_true).astype(int)
    a_ok = np.asarray(pred_a).astype(int) == y
    b_ok = np.asarray(pred_b).astype(int) == y
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    n_disc = b + c
    if n_disc == 0:
        return {"b_a_only_correct": b, "c_b_only_correct": c, "statistic": 0.0, "p_value": 1.0,
                "test": "none (no discordant pairs)", "better": "tie"}
    if n_disc < 25:
        p = float(stats.binomtest(min(b, c), n_disc, 0.5, alternative="two-sided").pvalue)
        stat, test = float(min(b, c)), "exact binomial"
    else:
        stat = (abs(b - c) - 1) ** 2 / n_disc
        p = float(stats.chi2.sf(stat, 1))
        test = "chi-square (continuity corrected)"
    better = "de-biased" if c > b else ("baseline" if b > c else "tie")
    return {"b_a_only_correct": b, "c_b_only_correct": c, "statistic": float(stat), "p_value": p,
            "test": test, "better": better}


def curve_points(y_true: np.ndarray, proba: np.ndarray, max_points: int = 80) -> dict:
    """Down-sampled ROC and precision-recall curves for the UI."""
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return {"roc": [], "pr": []}
    fpr, tpr, _ = roc_curve(y_true, proba)
    prec, rec, _ = precision_recall_curve(y_true, proba)

    def thin(a, b):
        if len(a) <= max_points:
            return [[round(float(x), 5), round(float(y), 5)] for x, y in zip(a, b)]
        idx = np.unique(np.linspace(0, len(a) - 1, max_points).astype(int))
        return [[round(float(a[i]), 5), round(float(b[i]), 5)] for i in idx]

    return {"roc": thin(fpr, tpr), "pr": thin(rec, prec)}
