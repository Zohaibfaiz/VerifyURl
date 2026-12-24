"""Feature Stability Score (FSS).

Mathematical definition
=======================
For every feature *f* and every dataset *d* (``y = 1`` is PHISHING):

* ``AUC_fd``      univariate ROC-AUC of the raw feature value vs. the label
                  (rank based, equal to the normalised Mann-Whitney U statistic).
* ``effect_fd``   = |AUC_fd - 0.5| x 2           in [0, 1]   (0 = no signal, 1 = perfect)
* ``dir_fd``      = +1 if AUC_fd >= 0.5 else -1  (association direction)
                  = 0 (undefined) if the feature is constant in *d* or
                    ``effect_fd < negligible_effect``.
* ``r_pb,fd``     point-biserial correlation (reported for transparency).

Components
----------
A. **Direction score**  ``D_f``   = fraction of *informative* datasets whose direction
   equals the majority direction.  Defined as 0 when fewer than two datasets are
   informative (a feature that has no usable signal in >= 2 datasets cannot be
   called direction-consistent).

B. **Effect-size stability** ``E_f`` = mean_d(effect_fd) x ( min_d effect_fd / max_d effect_fd ).
   Strength discounted by cross-dataset heterogeneity: a feature that is strong
   everywhere scores high; one that is strong in one dataset only scores low.
   ``E_f`` is rescaled across features by its maximum, giving ``E~_f`` in [0, 1].

C. **Temporal stability** ``T_f``  (only if a trustworthy timestamp column exists)
   The records of a dataset are sorted chronologically and cut into *K* equal bins;
   ``T_fd`` = fraction of informative bins whose direction equals the overall
   direction.  Averaged over datasets with timestamps.  If **no** dataset has
   timestamps, ``T_f`` is reported as *unavailable* (NaN) - never invented.

Final score
-----------
::

    FSS_f = 100 x ( w_d D_f + w_e E~_f + w_t T_f ) / ( sum of weights of AVAILABLE components )

i.e. a missing component is *removed from the normalisation*, it is not treated as
a perfect (or zero) score.  Weights, the negligible-effect cut-off, category
thresholds and the shortcut percentile are all configurable (``FSSConfig``); the
defaults are **experimental choices, not established scientific standards**.

``core_score`` = D_f x mean_d(effect_fd) (the simple product form from the
project brief) is also stored for transparency.

Verdict (project-brief rule)
----------------------------
``SHORTCUT`` if ``D_f < 1`` or ``FSS_f <= percentile(FSS, shortcut_percentile)``;
otherwise ``STABLE``.  "SHORTCUT" means *potential* shortcut that deserves
investigation - not proof of a meaningless feature.
"""
from __future__ import annotations

import logging
from dataclasses import asdict

import numpy as np
import pandas as pd

from ..core.config import FSSConfig

log = logging.getLogger(__name__)

N_TIME_BINS = 4


# ----------------------------------------------------------------------------
# Univariate statistics
# ----------------------------------------------------------------------------
def univariate_auc(X: pd.DataFrame, y: np.ndarray) -> pd.Series:
    """Vectorised rank-based AUC of every column vs. binary ``y`` (NaN if constant)."""
    y = np.asarray(y).astype(int)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return pd.Series(np.nan, index=X.columns)
    ranks = X.rank(method="average")
    r1 = ranks[y == 1].sum()
    auc = (r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    const = X.nunique(dropna=True) <= 1
    auc[const] = np.nan
    return auc.astype(float)


def point_biserial(X: pd.DataFrame, y: np.ndarray) -> pd.Series:
    """Pearson correlation of each column with the binary label (= point-biserial r)."""
    yy = np.asarray(y, dtype=float)
    yc = yy - yy.mean()
    Xc = X.to_numpy(dtype=float) - X.to_numpy(dtype=float).mean(axis=0)
    num = (Xc * yc[:, None]).sum(axis=0)
    den = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    r[~np.isfinite(r)] = np.nan
    return pd.Series(r, index=X.columns)


def _direction(auc: pd.Series, eff: pd.Series, negligible: float) -> pd.Series:
    d = pd.Series(np.where(auc >= 0.5, 1, -1), index=auc.index, dtype=float)
    d[auc.isna() | (eff < negligible)] = 0.0
    return d


def domain_capped_indices(domains: pd.Series, cap: int, seed: int) -> np.ndarray:
    """Positional indices keeping at most ``cap`` rows per registrable domain."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(domains))
    shuffled = domains.iloc[order].reset_index(drop=True)
    keep = shuffled.groupby(shuffled, sort=False).cumcount() < cap
    return np.sort(order[keep.to_numpy()])


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def compute_fss(
    data: dict[str, tuple[pd.DataFrame, np.ndarray]],
    cfg: FSSConfig | None = None,
    timestamps: dict[str, pd.Series | None] | None = None,
    domains: dict[str, pd.Series] | None = None,
    domain_cap: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute FSS for each feature.

    Parameters
    ----------
    data        ``{dataset_key: (X, y)}`` with y: 1 = phishing.  X columns must be identical.
    timestamps  optional ``{dataset_key: datetime Series aligned with X.index}``.
    domains     optional ``{dataset_key: registrable-domain Series}``; if given, a
                domain-capped re-computation of the effect is stored as
                ``domain_sensitivity`` (ratio of capped / original effect).
    """
    cfg = cfg or FSSConfig()
    keys = list(data.keys())
    if len(keys) < 2:
        raise ValueError("FSS needs at least two datasets.")
    features = list(data[keys[0]][0].columns)
    timestamps = timestamps or {}
    domains = domains or {}

    auc_tab, eff_tab, dir_tab, pb_tab, cap_ratio = {}, {}, {}, {}, {}
    benign_mode_tab, phish_mode_tab = {}, {}
    for k in keys:
        X, y = data[k]
        y_arr = np.asarray(y).astype(int)
        auc = univariate_auc(X[features], y_arr)
        eff = (auc - 0.5).abs() * 2
        auc_tab[k], eff_tab[k] = auc, eff
        dir_tab[k] = _direction(auc, eff, cfg.negligible_effect)
        pb_tab[k] = point_biserial(X[features], y_arr)
        # Detect single-class degeneracy (e.g. 100% of benign URLs having HasWWW=1 or PathLength=0)
        Xb, Xp = X.loc[y_arr == 0, features], X.loc[y_arr == 1, features]
        if len(Xb) > 50 and len(Xp) > 50:
            benign_mode_tab[k] = pd.Series(
                {f: float(Xb[f].value_counts(normalize=True, dropna=False).iloc[0]) for f in features}
            )
            phish_mode_tab[k] = pd.Series(
                {f: float(Xp[f].value_counts(normalize=True, dropna=False).iloc[0]) for f in features}
            )
        if k in domains:
            idx = domain_capped_indices(domains[k].reset_index(drop=True), domain_cap, seed)
            Xc, yc = X.iloc[idx], y_arr[idx]
            if len(np.unique(yc)) == 2 and len(idx) > 200:
                eff_c = (univariate_auc(Xc[features], yc) - 0.5).abs() * 2
                with np.errstate(invalid="ignore", divide="ignore"):
                    cap_ratio[k] = (eff_c / eff).where(eff >= cfg.negligible_effect)

    AUC, EFF = pd.DataFrame(auc_tab), pd.DataFrame(eff_tab)
    DIR, PB = pd.DataFrame(dir_tab), pd.DataFrame(pb_tab)
    if benign_mode_tab:
        BMODE = pd.DataFrame(benign_mode_tab)
        PMODE = pd.DataFrame(phish_mode_tab)
        n_b_degen = (BMODE >= 0.99).sum(axis=1)
        min_p_mode = PMODE.min(axis=1)
        shared_artifact = (n_b_degen >= min(2, len(keys))) & (min_p_mode < 0.90)
    else:
        shared_artifact = pd.Series(False, index=features)

    # --- A. direction consistency -------------------------------------------------
    n_valid = (DIR != 0).sum(axis=1)
    pos = (DIR == 1).sum(axis=1)
    neg = (DIR == -1).sum(axis=1)
    majority = np.where(pos >= neg, 1, -1)
    agree = np.where(majority == 1, pos, neg)
    with np.errstate(invalid="ignore", divide="ignore"):
        dc = pd.Series(agree / n_valid.replace(0, np.nan), index=features)
    direction_score = dc.where(n_valid >= 2, 0.0).fillna(0.0)

    # --- B. effect-size stability --------------------------------------------------
    mean_eff = EFF.mean(axis=1, skipna=True).fillna(0.0)
    min_eff = EFF.min(axis=1, skipna=True).fillna(0.0)
    max_eff = EFF.max(axis=1, skipna=True).fillna(0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = (min_eff / max_eff).where(max_eff > 0, 0.0).fillna(0.0)
    e_raw = mean_eff * ratio
    e_scaled = e_raw / e_raw.max() if e_raw.max() > 0 else e_raw

    # --- C. temporal stability -----------------------------------------------------
    temporal = _temporal_stability(data, timestamps, features, cfg)

    # --- weighted, availability-normalised combination ------------------------------
    t_avail = temporal.notna()
    num = cfg.w_direction * direction_score + cfg.w_effect * e_scaled
    num = num + cfg.w_temporal * temporal.fillna(0.0).where(t_avail, 0.0)
    den = pd.Series(cfg.w_direction + cfg.w_effect, index=features, dtype=float)
    den = den + cfg.w_temporal * t_avail.astype(float)
    fss = 100.0 * num / den

    core = direction_score * mean_eff

    out = pd.DataFrame({
        "feature": features,
        "fss": fss.values,
        "core_score": core.values,
        "direction_consistency": direction_score.values,
        "n_informative_datasets": n_valid.values,
        "majority_direction": np.where(n_valid.values > 0, majority, 0),
        "mean_effect": mean_eff.values,
        "min_effect": min_eff.values,
        "max_effect": max_eff.values,
        "effect_ratio": ratio.values,
        "effect_stability": e_scaled.values,
        "temporal_stability": temporal.values,
        "temporal_available": t_avail.values,
        "shared_collection_artifact": shared_artifact.values,
    })
    for k in keys:
        out[f"auc_{k}"] = AUC[k].values
        out[f"effect_{k}"] = EFF[k].values
        out[f"direction_{k}"] = DIR[k].astype(int).values
        out[f"pbcorr_{k}"] = PB[k].values
    if cap_ratio:
        out["domain_sensitivity"] = pd.DataFrame(cap_ratio).mean(axis=1, skipna=True).values
    else:
        out["domain_sensitivity"] = np.nan

    # --- verdict -------------------------------------------------------------------
    thr = float(np.nanpercentile(out["fss"], cfg.shortcut_percentile))
    out["fss_percentile_threshold"] = thr
    out["category"] = np.where(out["fss"] >= cfg.high_threshold, "High",
                        np.where(out["fss"] >= cfg.medium_threshold, "Medium", "Low"))
    out["verdict"] = np.where(
        (out["direction_consistency"] < 1.0) | (out["fss"] <= thr) | out["shared_collection_artifact"],
        "SHORTCUT",
        "STABLE",
    )
    out = out.sort_values("fss", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def _temporal_stability(data, timestamps, features, cfg: FSSConfig) -> pd.Series:
    """Per-feature temporal stability in [0,1]; NaN when no dataset has timestamps."""
    per_ds = []
    for k, (X, y) in data.items():
        ts = timestamps.get(k)
        if ts is None:
            continue
        ts = pd.to_datetime(ts, errors="coerce")
        ok = ts.notna().to_numpy()
        if ok.sum() < 1000 or ts[ok].nunique() < N_TIME_BINS * 2:
            log.info("Timestamps for %s unusable -> temporal stability skipped", k)
            continue
        Xo, yo, to = X[ok.nonzero()[0] if False else ok], np.asarray(y)[ok], ts[ok]
        order = np.argsort(to.to_numpy(), kind="stable")
        Xo, yo = Xo.iloc[order], yo[order]
        bins = np.array_split(np.arange(len(yo)), N_TIME_BINS)
        dirs, overall = [], None
        overall_auc = univariate_auc(Xo[features], yo)
        overall = _direction(overall_auc, (overall_auc - .5).abs() * 2, cfg.negligible_effect)
        for b in bins:
            if len(np.unique(yo[b])) < 2:
                continue
            a = univariate_auc(Xo.iloc[b][features], yo[b])
            dirs.append(_direction(a, (a - .5).abs() * 2, cfg.negligible_effect))
        if len(dirs) < 2:
            continue
        D = pd.concat(dirs, axis=1)
        match = (D.mul(overall, axis=0) > 0).sum(axis=1)
        valid = (D != 0).sum(axis=1)
        t = (match / valid.replace(0, np.nan)).where(overall != 0)
        per_ds.append(t)
    if not per_ds:
        return pd.Series(np.nan, index=features)
    return pd.concat(per_ds, axis=1).mean(axis=1, skipna=True).reindex(features)


def config_dict(cfg: FSSConfig) -> dict:
    return asdict(cfg)
