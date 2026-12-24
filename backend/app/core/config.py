"""Central configuration for DBPD.

Every path, URL and tunable constant lives here so that the rest of the code
base never hard-codes them.  Values can be overridden through environment
variables (see ``.env.example``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[3]          # .../DBPD
DATASETS_DIR = ROOT_DIR / "datasets"
RAW_DIR = DATASETS_DIR / "raw"                          # original downloads (never modified)
PROCESSED_DIR = DATASETS_DIR / "processed"              # cleaned copies
FEATURES_DIR = DATASETS_DIR / "features"                # cached feature matrices
OUTPUT_DIR = ROOT_DIR / "outputs"                       # CSV / JSON results
PLOTS_DIR = OUTPUT_DIR / "plots"                        # PNG figures
MODELS_DIR = ROOT_DIR / "trained_models"
REPORTS_DIR = ROOT_DIR / "reports"
DB_PATH = ROOT_DIR / "experiments" / "dbpd.sqlite3"

for _p in (RAW_DIR, PROCESSED_DIR, FEATURES_DIR, OUTPUT_DIR, PLOTS_DIR,
           MODELS_DIR, REPORTS_DIR, DB_PATH.parent):
    _p.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
RANDOM_STATE = int(os.getenv("DBPD_RANDOM_STATE", "42"))

# ----------------------------------------------------------------------------
# Upload limits
# ----------------------------------------------------------------------------
MAX_UPLOAD_MB = int(os.getenv("DBPD_MAX_UPLOAD_MB", "300"))
ALLOWED_UPLOAD_EXT = {".csv", ".tsv", ".txt", ".parquet", ".xlsx", ".zip"}


# ----------------------------------------------------------------------------
# Datasets (direct URLs provided in the project brief)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetSpec:
    key: str                     # short id used everywhere
    display: str
    url: str
    kind: str                    # "zip" or "csv"
    expected_rows: int
    # Label semantics: value that means PHISHING *in the raw file*.
    # None => auto-detect (and the detection is reported to the user).
    phishing_value: int | str | None = None
    notes: str = ""
    optional: bool = False
    fallback_urls: tuple[str, ...] = ()   # tried in order if ``url`` fails (e.g. HTTP 404)


DATASETS: dict[str, DatasetSpec] = {
    "phiusiil": DatasetSpec(
        key="phiusiil",
        display="PhiUSIIL",
        url="https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
        kind="zip",
        expected_rows=235_795,
        phishing_value=0,   # PhiUSIIL: 1 = legitimate, 0 = phishing  -> must be inverted
        notes="UCI. Raw label: 1 = legitimate, 0 = phishing (inverted by DBPD).",
    ),
    "urlphish": DatasetSpec(
        key="urlphish",
        display="URL-Phish",
        url="https://data.mendeley.com/public-api/zip/65z9twcx3r/download/2",
        kind="zip",
        expected_rows=116_600,
        phishing_value=1,   # verified: URLs shared with PhiUSIIL agree with label 1 = phishing
        notes="Mendeley Data. Label 1 = phishing (verified via cross-dataset URL overlap).",
    ),
    "phishofe": DatasetSpec(
        key="phishofe",
        display="PhishOFE",
        url=("https://raw.githubusercontent.com/arikustiawan/PhishOFE/"
             "5b6d63776e0c647d564b9b2a87b8fc3c27f9505b/dataset/PhishOFE_ds.csv"),
        kind="csv",
        expected_rows=101_063,
        phishing_value=1,   # verified via cross-dataset URL overlap
        notes="GitHub. Optional 3rd dataset. The pinned-commit URL returns HTTP 404 "
              "(verified), so the default-branch URL is used as a fallback.",
        optional=True,
        fallback_urls=("https://raw.githubusercontent.com/arikustiawan/PhishOFE/HEAD/dataset/PhishOFE_ds.csv",),
    ),
}

# ----------------------------------------------------------------------------
# FSS defaults (all are *experimental choices*, not scientific standards)
# ----------------------------------------------------------------------------
@dataclass
class FSSConfig:
    w_direction: float = 0.4          # weight of Direction Consistency
    w_effect: float = 0.4             # weight of Effect-size stability
    w_temporal: float = 0.2           # weight of Temporal stability (only if available)
    negligible_effect: float = 0.02   # effect = |2*AUC-1| below this => direction undefined
    shortcut_percentile: float = 30.0 # FSS <= this percentile => SHORTCUT
    high_threshold: float = 60.0      # category thresholds on the 0-100 score
    medium_threshold: float = 35.0
    effect_ratio_flag: float = 0.5    # min_effect/max_effect below this => "strength changes"


# ----------------------------------------------------------------------------
# Attacker-controllable features for the shortcut-flip attack (preference order)
# ----------------------------------------------------------------------------
ATTACK_PREFERRED = [
    "URLLength", "NoOfSubDomain", "IsHTTPS", "NoOfObfuscatedChar",
    "NoOfDegitsInURL", "NoOfQMarkInURL", "NoOfEqualsInURL",
    "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL",
]

# Columns that are never numeric model features
NON_FEATURE_COLUMNS = {
    "url", "domain", "tld", "title", "filename", "label", "labels", "class",
    "status", "result", "type", "target", "source", "id", "index",
}

CORS_ORIGINS = os.getenv("DBPD_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
