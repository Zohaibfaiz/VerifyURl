"""Shortcut detection: turns the FSS table into *explained* flags.

A flag means "this feature behaves differently across datasets and therefore *may*
be a dataset-specific shortcut".  It is a hypothesis that needs investigation, not
proof that the feature is meaningless or malicious.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import FSSConfig

# A-priori suspects: pure formatting / collection artefacts.  Used ONLY to add an
# extra hint to the explanation of a feature that is already flagged by the data.
FORMAT_ARTIFACT_PRIORS = {"HasExplicitScheme", "IsHTTPS", "HasWWW", "URLLength", "NoOfSlashesInURL", "PathDepth"}

FLAG_TEXT = {
    "direction_reversal": "predictive direction reverses between datasets",
    "strength_shift": "predictive strength differs strongly between datasets",
    "single_dataset_signal": "informative in only one dataset",
    "no_signal": "no usable signal in any dataset",
    "domain_sensitive": "effect shrinks when domains are capped (domain over-representation)",
    "shared_collection_artifact": "degenerate/constant in benign class across datasets (synthetic 'https://www.' homepage collection template)",
    "format_artifact_candidate": "known formatting/collection-artefact candidate",
    "low_fss": "FSS below the shortcut percentile threshold",
}


def _fmt_ds(row, keys, names) -> str:
    parts = []
    for k in keys:
        d = int(row[f"direction_{k}"])
        sym = {1: "+", -1: "−", 0: "∅"}[d]
        parts.append(f"{names.get(k, k)}: {sym} (AUC {row[f'auc_{k}']:.3f})" if pd.notna(row[f"auc_{k}"])
                     else f"{names.get(k, k)}: n/a")
    return "; ".join(parts)


def detect_shortcuts(fss: pd.DataFrame, keys: list[str], names: dict[str, str] | None = None,
                     cfg: FSSConfig | None = None) -> pd.DataFrame:
    """Add ``flags`` (list), ``flag_text`` and a human-readable ``explanation`` to the FSS table."""
    cfg = cfg or FSSConfig()
    names = names or {}
    out = fss.copy()
    flags_all, expl_all = [], []
    for _, r in out.iterrows():
        flags = []
        n_inf = int(r["n_informative_datasets"])
        if n_inf == 0:
            flags.append("no_signal")
        if n_inf == 1:
            flags.append("single_dataset_signal")
        if n_inf >= 2 and r["direction_consistency"] < 1.0:
            flags.append("direction_reversal")
        if r["max_effect"] >= 2 * cfg.negligible_effect and r["effect_ratio"] < cfg.effect_ratio_flag and n_inf >= 1:
            flags.append("strength_shift")
        ds = r.get("domain_sensitivity")
        if pd.notna(ds) and ds < 0.6:
            flags.append("domain_sensitive")
        if bool(r.get("shared_collection_artifact", False)):
            flags.append("shared_collection_artifact")
        if r["fss"] <= r["fss_percentile_threshold"]:
            flags.append("low_fss")
        if flags and r["feature"] in FORMAT_ARTIFACT_PRIORS:
            flags.append("format_artifact_candidate")
        flags_all.append(flags)

        if r["verdict"] == "STABLE" and not flags:
            expl = (f"Direction is consistent across all datasets ({_fmt_ds(r, keys, names)}) and the effect "
                    f"size is comparable (mean {r['mean_effect']:.3f}, min {r['min_effect']:.3f}).")
        else:
            why = "; ".join(FLAG_TEXT[f] for f in flags) or "borderline FSS"
            expl = (f"Potential shortcut requiring investigation - {why}. Per-dataset: {_fmt_ds(r, keys, names)}. "
                    f"Effect sizes (|2·AUC−1|): min {r['min_effect']:.3f}, mean {r['mean_effect']:.3f}, "
                    f"max {r['max_effect']:.3f}.")
            if not r["temporal_available"]:
                expl += " Temporal stability unavailable (no reliable timestamps)."
        expl_all.append(expl)
    out["flags"] = flags_all
    out["flag_text"] = [", ".join(FLAG_TEXT[f] for f in fl) for fl in flags_all]
    out["explanation"] = expl_all
    return out


def summarise(df: pd.DataFrame) -> dict:
    """Counts used by the dashboard."""
    shortcut = df[df["verdict"] == "SHORTCUT"]
    counts: dict[str, int] = {}
    for fl in df["flags"]:
        for f in fl:
            counts[f] = counts.get(f, 0) + 1
    return {
        "n_features": int(len(df)),
        "n_stable": int((df["verdict"] == "STABLE").sum()),
        "n_shortcut": int(len(shortcut)),
        "flag_counts": counts,
        "stable_features": df.loc[df["verdict"] == "STABLE", "feature"].tolist(),
        "shortcut_features": shortcut["feature"].tolist(),
    }
