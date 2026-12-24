"""Dataset cleaning, quality reporting, overlap (leakage) control and feature-table caching."""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, asdict
from typing import Callable

import numpy as np
import pandas as pd

from ..core.config import FEATURES_DIR, PROCESSED_DIR, RAW_DIR
from . import data_loader as dl
from .feature_extraction import (ALL_COLUMNS, FEATURE_NAMES, extract_domain, extract_features_df,
                                 extract_tld, normalize_url_for_overlap)

log = logging.getLogger(__name__)
EXTRACTOR_VERSION = "v2-canonical"   # v2: lexical stats computed on scheme/www/trailing-slash-stripped URL
ProgressCB = Callable[[float, str], None]


@dataclass
class CleanOptions:
    drop_missing: bool = True          # rows with missing / empty URL or label
    drop_invalid_urls: bool = True     # URLs that cannot be parsed
    drop_duplicates: bool = True       # exact duplicates after URL normalisation
    drop_conflicting: bool = True      # same URL with contradicting labels -> drop all copies


# ----------------------------------------------------------------------------
# Quality report
# ----------------------------------------------------------------------------
def quality_report(df: pd.DataFrame, label: str = "raw") -> dict:
    """Quality statistics for a frame with columns url/label (+ optional domain/tld)."""
    n = len(df)
    phish = int((df["label"] == 1).sum())
    benign = n - phish
    norm = df["url"].map(normalize_url_for_overlap) if "norm_url" not in df else df["norm_url"]
    dom = df["domain"] if "domain" in df else df["url"].map(extract_domain)
    dom_counts = dom[dom != ""].value_counts()
    top = dom_counts.head(10)
    over = dom_counts[dom_counts / max(n, 1) > 0.01]
    return {
        "stage": label,
        "rows": n,
        "phishing": phish,
        "benign": benign,
        "phishing_pct": round(100 * phish / n, 2) if n else 0.0,
        "imbalance_ratio": round(max(phish, benign) / max(min(phish, benign), 1), 2),
        "is_imbalanced": bool(n and min(phish, benign) / n < 0.3),
        "missing_url": int(df["url"].isna().sum() + (df["url"].fillna("").astype(str).str.strip() == "").sum()),
        "duplicate_urls": int(norm.duplicated().sum()),
        "unique_urls": int(norm.nunique()),
        "unique_domains": int(dom.nunique()),
        "top_domains": [{"domain": d, "count": int(c), "share_pct": round(100 * c / n, 3)} for d, c in top.items()],
        "overrepresented_domains": [{"domain": d, "count": int(c), "share_pct": round(100 * c / n, 3)}
                                    for d, c in over.items()],
        "top10_domain_share_pct": round(100 * top.sum() / n, 3) if n else 0.0,
    }


# ----------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------
def clean_frame(df: pd.DataFrame, opts: CleanOptions | None = None) -> tuple[pd.DataFrame, dict]:
    """Apply the cleaning options; returns (clean_df, step-by-step counts)."""
    opts = opts or CleanOptions()
    steps = {"input_rows": len(df)}
    out = df.copy()
    if opts.drop_missing:
        bad = out["url"].isna() | (out["url"].fillna("").astype(str).str.strip() == "")
        steps["dropped_missing"] = int(bad.sum())
        out = out[~bad]
    out["url"] = out["url"].astype(str).str.strip()
    out["norm_url"] = out["url"].map(normalize_url_for_overlap)
    if opts.drop_conflicting:
        nlab = out.groupby("norm_url")["label"].transform("nunique")
        conflict = nlab > 1
        steps["dropped_conflicting_labels"] = int(conflict.sum())
        out = out[~conflict]
    if opts.drop_duplicates:
        dup = out["norm_url"].duplicated(keep="first")
        steps["dropped_duplicates"] = int(dup.sum())
        out = out[~dup]
    steps["output_rows"] = len(out)
    return out.reset_index(drop=True), steps


# ----------------------------------------------------------------------------
# Prepared dataset (cleaned + features), cached on disk
# ----------------------------------------------------------------------------
def _signature(key: str, opts: CleanOptions, mapping: dict | None, nrows: int | None) -> str:
    p = dl.raw_csv_path(key)
    st = p.stat()
    blob = json.dumps([key, st.st_size, int(st.st_mtime), asdict(opts), mapping or {}, nrows,
                       EXTRACTOR_VERSION], sort_keys=True, default=str)
    return hashlib.md5(blob.encode()).hexdigest()


def _write_table(df: pd.DataFrame, path) -> None:
    try:
        df.to_parquet(path.with_suffix(".parquet"))
    except Exception:                                   # pyarrow missing -> pickle fallback
        df.to_pickle(path.with_suffix(".pkl"))


def _read_table(path) -> pd.DataFrame | None:
    if path.with_suffix(".parquet").exists():
        try:
            return pd.read_parquet(path.with_suffix(".parquet"))
        except Exception:
            return None
    if path.with_suffix(".pkl").exists():
        return pd.read_pickle(path.with_suffix(".pkl"))
    return None


def prepare_dataset(key: str, opts: CleanOptions | None = None, mapping: dict | None = None,
                    nrows: int | None = None, cb: ProgressCB | None = None) -> dict:
    """Load -> clean -> extract features (cached). Returns dict with frame ``df`` and report.

    ``df`` columns: url, label, norm_url, domain, tld, [timestamp], <all FEATURE_NAMES>.
    The raw file is never touched; a cleaned copy (url+label only) is saved in
    ``datasets/processed``; the feature matrix is cached in ``datasets/features``.
    """
    opts = opts or CleanOptions()
    sig = _signature(key, opts, mapping, nrows)
    cache = FEATURES_DIR / f"{key}_{sig[:10]}"
    rep_path = cache.with_suffix(".report.json")
    cached = _read_table(cache)
    if cached is not None and rep_path.exists():
        if cb:
            cb(1.0, f"{dl.display_name(key)}: features loaded from cache")
        return {"key": key, "df": cached, "report": json.loads(rep_path.read_text(encoding="utf-8"))}

    raw = dl.load_dataset(key, mapping=mapping, nrows=nrows)
    attrs = dict(raw.attrs)
    raw_quality = quality_report(raw.assign(domain=raw["url"].map(extract_domain)), "raw")
    clean, steps = clean_frame(raw, opts)

    n = len(clean)
    chunks = []
    step = 20000
    for i in range(0, n, step):
        chunks.append(extract_features_df(clean["url"].iloc[i:i + step]))
        if cb:
            cb(min((i + step) / n, 1.0), f"{dl.display_name(key)}: extracting features {min(i + step, n):,}/{n:,}")
    feats = pd.concat(chunks) if chunks else pd.DataFrame(columns=ALL_COLUMNS)
    clean = pd.concat([clean, feats], axis=1)
    if opts.drop_invalid_urls:
        bad = clean["ValidURL"] < 1
        steps["dropped_invalid_urls"] = int(bad.sum())
        clean = clean[~bad]
    clean = clean.reset_index(drop=True)
    clean["domain"] = clean["url"].map(extract_domain)
    clean["tld"] = clean["url"].map(extract_tld)
    steps["final_rows"] = len(clean)

    # unchanged raw -> separate cleaned copy
    cols = ["url", "label"] + (["timestamp"] if "timestamp" in clean else [])
    clean[cols].to_csv(PROCESSED_DIR / f"{key}_clean.csv", index=False)
    _write_table(clean, cache)

    report = {
        "key": key,
        "display": dl.display_name(key),
        "mapping": attrs.get("mapping"),
        "raw_columns": attrs.get("raw_columns"),
        "native_numeric_columns": attrs.get("native_numeric"),
        "raw_quality": raw_quality,
        "cleaning_steps": steps,
        "clean_quality": quality_report(clean, "clean"),
        "has_timestamp": "timestamp" in clean.columns,
        "label_note": ("raw label inverted (raw 0 = phishing)" if attrs.get("mapping", {}).get("phishing_value") == 0
                       else "raw label used as-is (1 = phishing)"),
        "options": asdict(opts),
    }
    rep_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return {"key": key, "df": clean, "report": report}


# ----------------------------------------------------------------------------
# Cross-dataset overlap / leakage control
# ----------------------------------------------------------------------------
def overlap_matrix(frames: dict[str, pd.DataFrame]) -> list[dict]:
    """Pairwise exact-URL overlaps (after normalisation) + label agreement on shared URLs."""
    out = []
    keys = list(frames)
    maps = {k: dict(zip(f["norm_url"], f["label"])) for k, f in frames.items()}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            shared = set(maps[a]) & set(maps[b])
            agree = sum(maps[a][u] == maps[b][u] for u in shared)
            out.append({"a": a, "b": b, "shared_urls": len(shared),
                        "label_agree": int(agree), "label_conflict": len(shared) - int(agree),
                        "pct_of_a": round(100 * len(shared) / max(len(maps[a]), 1), 2),
                        "pct_of_b": round(100 * len(shared) / max(len(maps[b]), 1), 2)})
    return out


def remove_overlap(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop from *test* every row whose normalised URL occurs in *train* (leakage control)."""
    mask = test["norm_url"].isin(set(train["norm_url"]))
    return test[~mask].reset_index(drop=True), int(mask.sum())


def stratified_cap(df: pd.DataFrame, cap: int | None, seed: int) -> pd.DataFrame:
    """Stratified (by label) random subsample of at most ``cap`` rows; deterministic."""
    if cap is None or len(df) <= cap:
        return df
    frac = cap / len(df)
    parts = [g.sample(frac=frac, random_state=seed) if len(g) * frac >= 1 else g
             for _, g in df.groupby("label")]
    return pd.concat(parts).sort_index()


def common_native_features(frames: dict[str, list[str]], min_common: int = 5) -> list[str]:
    """Intersection of native numeric columns (case-insensitive). Raises if < ``min_common``."""
    sets = [set(map(str.lower, cols)) for cols in frames.values()]
    common = sorted(set.intersection(*sets)) if sets else []
    if len(common) < min_common:
        raise ValueError(f"Only {len(common)} numeric columns are shared by all datasets "
                         f"(need >= {min_common}): {common}")
    return common
