"""Dataset acquisition and loading.

* Auto-download (with progress callback) + extraction + caching.
* Raw files are **never modified**; cleaned copies are written to ``datasets/processed``.
* Column detection is heuristic and always overridable through a *mapping*
  (``{"url": "<col>", "label": "<col>", "phishing_value": ..., "timestamp": "<col>"}``).
* Output of :func:`load_dataset` has the unified schema ``url, label, row_id[, timestamp]``
  with ``label`` 1 = PHISHING, 0 = BENIGN.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import zipfile
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from ..core.config import ALLOWED_UPLOAD_EXT, DATASETS, DATASETS_DIR, MAX_UPLOAD_MB, RAW_DIR

log = logging.getLogger(__name__)
ProgressCB = Callable[[float, str], None]          # (fraction 0..1, message)

REGISTRY_PATH = DATASETS_DIR / "registry.json"      # metadata of uploaded datasets
UPLOAD_DIR = RAW_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

URL_CANDIDATES = ("url", "urls", "link", "website", "address", "uri", "domain_url")
LABEL_CANDIDATES = ("label", "labels", "class", "target", "result", "status", "type", "phishing", "is_phishing")
TIME_CANDIDATES = ("timestamp", "date", "datetime", "time", "collected", "first_seen", "submission_time",
                   "verification_time", "created", "created_at")

PHISH_WORDS = {"phishing", "phish", "malicious", "bad", "malware", "defacement", "1", "-1", "true", "yes"}
BENIGN_WORDS = {"legitimate", "legit", "benign", "good", "safe", "0", "false", "no"}


class DownloadError(RuntimeError):
    """Raised with a user-readable message when a dataset cannot be fetched."""


# ----------------------------------------------------------------------------
# Download / extract
# ----------------------------------------------------------------------------
def raw_csv_path(key: str) -> Path:
    if key in DATASETS:
        return RAW_DIR / key / "data.csv"
    return UPLOAD_DIR / f"{key}.csv"


def is_downloaded(key: str) -> bool:
    return raw_csv_path(key).exists()


def _download(urls: list[str], dest: Path, cb: ProgressCB | None, label: str) -> None:
    last_err = "unknown error"
    for url in urls:
        try:
            with requests.get(url, stream=True, timeout=(15, 120),
                              headers={"User-Agent": "DBPD-research/1.0"}) as r:
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code} from {url}"
                    log.warning("%s: %s", label, last_err)
                    continue
                total = int(r.headers.get("content-length") or 0)
                done = 0
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
                        done += len(chunk)
                        if cb:
                            frac = done / total if total else 0.0
                            cb(min(frac, 0.99), f"Downloading {label}: {done / 1e6:.1f} MB")
                tmp.replace(dest)
                return
        except requests.RequestException as exc:           # network/SSL/timeout
            last_err = f"{type(exc).__name__}: {exc}"
            log.warning("%s: %s", label, last_err)
    raise DownloadError(
        f"Could not download {label} ({last_err}). Check your internet connection or place the "
        f"CSV manually at datasets/raw/<key>/data.csv.")


def ensure_dataset(key: str, cb: ProgressCB | None = None) -> Path:
    """Download + extract the dataset if it is not cached yet; returns the CSV path."""
    if key not in DATASETS:
        p = raw_csv_path(key)
        if not p.exists():
            raise FileNotFoundError(f"Unknown dataset '{key}'")
        return p
    spec = DATASETS[key]
    out = raw_csv_path(key)
    if out.exists():
        if cb:
            cb(1.0, f"{spec.display}: cached")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    archive = out.parent / ("download.zip" if spec.kind == "zip" else "download.csv")
    _download([spec.url, *spec.fallback_urls], archive, cb, spec.display)
    if spec.kind == "zip":
        try:
            with zipfile.ZipFile(archive) as zf:
                csvs = [i for i in zf.infolist() if i.filename.lower().endswith(".csv") and not i.is_dir()]
                if not csvs:
                    raise DownloadError(f"{spec.display}: archive contains no CSV file")
                biggest = max(csvs, key=lambda i: i.file_size)
                with zf.open(biggest) as src, open(out, "wb") as dst:   # no path traversal: we choose dst
                    shutil.copyfileobj(src, dst)
        except zipfile.BadZipFile as exc:
            archive.unlink(missing_ok=True)
            raise DownloadError(f"{spec.display}: downloaded file is not a valid ZIP ({exc})") from exc
    else:
        shutil.copyfile(archive, out)
    if cb:
        cb(1.0, f"{spec.display}: ready")
    return out


# ----------------------------------------------------------------------------
# Column detection & label normalisation
# ----------------------------------------------------------------------------
def detect_columns(df: pd.DataFrame) -> dict:
    """Heuristically detect URL / label / timestamp columns (always user-overridable)."""
    lower = {c: str(c).strip().lower() for c in df.columns}
    url_col = next((c for c, l in lower.items() if l in URL_CANDIDATES), None)
    if url_col is None:  # fall back: object column where most values look like URLs/hosts
        best, best_score = None, 0.0
        for c in df.columns:
            if df[c].dtype == object:
                samp = df[c].dropna().astype(str).head(500)
                if len(samp):
                    score = samp.str.contains(r"^(?:https?://)?[\w.-]+\.[a-z]{2,}", case=False, regex=True).mean()
                    if score > best_score:
                        best, best_score = c, score
        url_col = best if best_score > 0.6 else None
    label_col = next((c for c, l in lower.items() if l in LABEL_CANDIDATES), None)
    time_col = next((c for c, l in lower.items() if l in TIME_CANDIDATES), None)
    return {"url": url_col, "label": label_col, "timestamp": time_col}


def guess_phishing_value(series: pd.Series):
    """Guess which raw label value means *phishing* (returned together with a confidence note)."""
    vals = series.dropna().unique().tolist()
    sv = {str(v).strip().lower(): v for v in vals}
    for w in PHISH_WORDS - {"1", "0"}:
        if w in sv:
            return sv[w], f"text label '{w}'"
    if len(vals) == 2 and set(map(str, vals)) <= {"0", "1"}:
        return 1, "numeric 0/1 assumed 1 = phishing (UNVERIFIED - confirm in the mapping dialog)"
    return None, "cannot infer"


def normalise_labels(raw: pd.Series, phishing_value) -> pd.Series:
    """Map raw label column to 1 = phishing, 0 = benign using the given phishing value."""
    pv = str(phishing_value).strip().lower()
    return (raw.astype(str).str.strip().str.lower() == pv).astype("int8")


def load_dataset(key: str, mapping: dict | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load a dataset into the unified schema (``url``, ``label``, ``row_id`` [, ``timestamp``])."""
    spec = DATASETS.get(key)
    path = raw_csv_path(key)
    if not path.exists():
        raise FileNotFoundError(f"Dataset '{key}' is not downloaded yet.")
    mapping = dict(mapping or get_registry().get(key, {}).get("mapping", {}) or {})
    sep = "\t" if path.suffix == ".tsv" else ","
    df = pd.read_csv(path, sep=sep, low_memory=False, nrows=nrows, encoding_errors="replace")
    det = detect_columns(df)
    url_col = mapping.get("url") or det["url"]
    label_col = mapping.get("label") or det["label"]
    time_col = mapping.get("timestamp") or det["timestamp"]
    if url_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Dataset '{key}': could not determine URL/label columns "
                         f"(detected url={det['url']}, label={det['label']}). Provide a manual mapping.")
    pv = mapping.get("phishing_value", spec.phishing_value if spec else None)
    if pv is None:
        pv, why = guess_phishing_value(df[label_col])
        if pv is None:
            raise ValueError(f"Dataset '{key}': cannot infer which label value means phishing; map it manually.")
        log.warning("%s: phishing label value guessed = %r (%s)", key, pv, why)
    out = pd.DataFrame({
        "url": df[url_col].astype("string"),
        "label": normalise_labels(df[label_col], pv),
        "row_id": range(len(df)),
    })
    if time_col and time_col in df.columns:
        ts = pd.to_datetime(df[time_col], errors="coerce")
        if ts.notna().mean() > 0.9:
            out["timestamp"] = ts
    out.attrs["mapping"] = {"url": url_col, "label": label_col, "timestamp": time_col, "phishing_value": pv}
    out.attrs["raw_columns"] = list(df.columns)
    out.attrs["native_numeric"] = [c for c in df.select_dtypes("number").columns
                                   if str(c).lower() not in {label_col.lower()}]
    return out


# ----------------------------------------------------------------------------
# Uploads (registry of user datasets)
# ----------------------------------------------------------------------------
def get_registry() -> dict:
    if REGISTRY_PATH.exists():
        try:
            return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_registry(reg: dict) -> None:
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2, default=str), encoding="utf-8")


def safe_key(name: str) -> str:
    stem = re.sub(r"[^a-z0-9_]+", "_", Path(name).stem.lower()).strip("_")[:40] or "dataset"
    return f"up_{stem}"


def save_upload(filename: str, content: bytes) -> dict:
    """Validate + store an uploaded dataset (CSV/TSV/Parquet/XLSX/ZIP-with-CSV).

    The file content is only ever parsed as tabular data - never executed - and the
    URLs inside it are never requested.
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXT:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXT)}")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File larger than {MAX_UPLOAD_MB} MB limit.")
    key = safe_key(filename)
    dest = UPLOAD_DIR / f"{key}.csv"
    import io
    try:
        if ext == ".zip":
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                csvs = [i for i in zf.infolist() if i.filename.lower().endswith(".csv")]
                if not csvs:
                    raise ValueError("ZIP contains no CSV file")
                df = pd.read_csv(zf.open(max(csvs, key=lambda i: i.file_size)), low_memory=False)
        elif ext == ".parquet":
            df = pd.read_parquet(io.BytesIO(content))
        elif ext == ".xlsx":
            df = pd.read_excel(io.BytesIO(content))
        else:
            df = pd.read_csv(io.BytesIO(content), sep="\t" if ext == ".tsv" else None,
                             engine="python" if ext != ".tsv" else "c", encoding_errors="replace")
    except (zipfile.BadZipFile, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not parse file as a table: {exc}") from exc
    if df.shape[0] == 0 or df.shape[1] < 2:
        raise ValueError("File must contain at least 2 columns and 1 row.")
    df.to_csv(dest, index=False)                       # normalised copy; the upload itself is untouched
    det = detect_columns(df)
    reg = get_registry()
    reg[key] = {"display": Path(filename).stem, "filename": filename, "rows": int(len(df)),
                "columns": list(map(str, df.columns)), "detected": det, "mapping": {}}
    if det["label"]:
        pv, why = guess_phishing_value(df[det["label"]])
        reg[key]["detected"]["phishing_value"] = pv
        reg[key]["detected"]["phishing_value_note"] = why
    save_registry(reg)
    return {"key": key, **reg[key]}


def delete_upload(key: str) -> bool:
    reg = get_registry()
    if key not in reg:
        return False
    raw_csv_path(key).unlink(missing_ok=True)
    reg.pop(key)
    save_registry(reg)
    return True


def list_dataset_keys(include_uploads: bool = True) -> list[str]:
    keys = list(DATASETS)
    if include_uploads:
        keys += list(get_registry())
    return keys


def display_name(key: str) -> str:
    if key in DATASETS:
        return DATASETS[key].display
    return get_registry().get(key, {}).get("display", key)
