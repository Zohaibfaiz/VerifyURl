"""Dataset management endpoints."""
from __future__ import annotations

import logging

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ..core.auth import require_admin
from ..core.config import DATASETS, MAX_UPLOAD_MB
from ..ml import data_loader as dl
from ..ml.preprocessing import CleanOptions, overlap_matrix, prepare_dataset
from ..schemas.api import ColumnMapping
from ..services.jobs import jobs
from ..services.results import NotReady, read_json

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["datasets"])


def _quality() -> dict:
    try:
        return read_json("dataset_quality.json")
    except NotReady:
        return {}


def _describe(key: str, quality: dict) -> dict:
    spec = DATASETS.get(key)
    reg = dl.get_registry().get(key, {})
    rep = quality.get("datasets", {}).get(key)
    info = {
        "key": key,
        "display": dl.display_name(key),
        "builtin": spec is not None,
        "downloaded": dl.is_downloaded(key),
        "source_url": spec.url if spec else None,
        "expected_rows": spec.expected_rows if spec else reg.get("rows"),
        "optional": bool(spec and spec.optional),
        "notes": spec.notes if spec else "User-uploaded dataset",
        "processed": rep is not None,
        "mapping": (rep or {}).get("mapping") or reg.get("mapping") or None,
        "detected": reg.get("detected"),
    }
    if rep:
        cq, rq = rep["clean_quality"], rep["raw_quality"]
        info.update(raw_rows=rq["rows"], rows=cq["rows"], phishing=cq["phishing"], benign=cq["benign"],
                    phishing_pct=cq["phishing_pct"], missing_url=rq["missing_url"],
                    duplicate_urls=rq["duplicate_urls"], imbalance_ratio=cq["imbalance_ratio"],
                    is_imbalanced=cq["is_imbalanced"], unique_domains=cq["unique_domains"],
                    has_timestamp=rep["has_timestamp"])
    return info


@router.get("/datasets")
def list_datasets():
    """List builtin + uploaded datasets with their real computed statistics (if processed)."""
    q = _quality()
    return {"datasets": [_describe(k, q) for k in dl.list_dataset_keys()]}


@router.get("/datasets/{key}")
def dataset_detail(key: str):
    if key not in dl.list_dataset_keys():
        raise HTTPException(404, f"Unknown dataset '{key}'")
    q = _quality()
    out = _describe(key, q)
    out["report"] = q.get("datasets", {}).get(key)
    out["overlaps"] = [o for o in q.get("overlaps", []) if key in (o["a"], o["b"])]
    return out


@router.get("/datasets/{key}/preview")
def dataset_preview(key: str, rows: int = 15):
    if key not in dl.list_dataset_keys():
        raise HTTPException(404, f"Unknown dataset '{key}'")
    if not dl.is_downloaded(key):
        raise HTTPException(409, "Dataset is not downloaded yet.")
    rows = max(1, min(rows, 100))
    raw = pd.read_csv(dl.raw_csv_path(key), nrows=rows, low_memory=False, encoding_errors="replace")
    mapped = dl.load_dataset(key, nrows=rows)
    return {"columns": list(map(str, raw.columns)),
            "raw_rows": raw.astype(object).where(raw.notna(), None).head(rows).to_dict(orient="records"),
            "mapped_rows": mapped[["url", "label"]].astype(object).to_dict(orient="records"),
            "mapping": mapped.attrs.get("mapping")}


class DownloadRequest(BaseModel):
    datasets: list[str] = Field(default_factory=lambda: list(DATASETS))


@router.post("/datasets/download", dependencies=[Depends(require_admin)])
def download_datasets(req: DownloadRequest):
    """Download + cache datasets in the background (progress via /api/status/{job_id})."""
    for k in req.datasets:
        if k not in DATASETS:
            raise HTTPException(422, f"'{k}' is not a downloadable dataset")

    def work(update, job_id):
        for i, k in enumerate(req.datasets):
            try:
                dl.ensure_dataset(k, lambda f, m, i=i: update(
                    {"step": "download", "step_label": "Downloading datasets",
                     "percent": round(100 * (i + f) / len(req.datasets), 1), "message": m}))
            except dl.DownloadError as exc:
                raise RuntimeError(str(exc)) from exc
        return {"downloaded": req.datasets}

    return {"job_id": jobs.submit("download", {"datasets": req.datasets}, work, "Download datasets")}


@router.post("/datasets/upload", dependencies=[Depends(require_admin)])
async def upload_dataset(file: UploadFile = File(...)):
    """Upload a tabular dataset (CSV/TSV/Parquet/XLSX/ZIP). Parsed as data only - never executed."""
    content = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    try:
        info = dl.save_upload(file.filename or "dataset.csv", content)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return info


@router.put("/datasets/{key}/mapping", dependencies=[Depends(require_admin)])
def set_mapping(key: str, mapping: ColumnMapping):
    reg = dl.get_registry()
    if key in DATASETS:
        raise HTTPException(409, "Built-in dataset mappings are fixed (label orientation was verified).")
    if key not in reg:
        raise HTTPException(404, f"Unknown dataset '{key}'")
    for col in (mapping.url, mapping.label):
        if col not in reg[key]["columns"]:
            raise HTTPException(422, f"Column '{col}' does not exist in the dataset")
    reg[key]["mapping"] = mapping.model_dump(exclude_none=True)
    dl.save_registry(reg)
    return {"key": key, "mapping": reg[key]["mapping"]}


@router.delete("/datasets/{key}", dependencies=[Depends(require_admin)])
def delete_dataset(key: str):
    if key in DATASETS:
        raise HTTPException(409, "Built-in datasets cannot be deleted (they are re-downloadable originals).")
    if not dl.delete_upload(key):
        raise HTTPException(404, f"Unknown dataset '{key}'")
    return {"deleted": key}


# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
class CleanRequest(BaseModel):
    datasets: list[str] = Field(default_factory=lambda: list(DATASETS), min_length=1)
    drop_missing: bool = True
    drop_invalid_urls: bool = True
    drop_duplicates: bool = True
    drop_conflicting: bool = True


@router.post("/preprocessing/clean", dependencies=[Depends(require_admin)])
def clean(req: CleanRequest):
    """Clean datasets and extract features (cached). Raw files stay untouched; cleaned copies go to datasets/processed."""
    opts = CleanOptions(req.drop_missing, req.drop_invalid_urls, req.drop_duplicates, req.drop_conflicting)
    keys = [k for k in req.datasets if k in dl.list_dataset_keys()]
    if not keys:
        raise HTTPException(422, "No valid dataset selected")

    def work(update, job_id):
        reports, frames = {}, {}
        for i, k in enumerate(keys):
            dl.ensure_dataset(k)
            r = prepare_dataset(k, opts, cb=lambda f, m, i=i: update(
                {"step": "preprocess", "step_label": "Cleaning & extracting features",
                 "percent": round(100 * (i + f) / len(keys), 1), "message": m}))
            reports[k], frames[k] = r["report"], r["df"]
        quality = {"datasets": reports, "overlaps": overlap_matrix(frames) if len(frames) > 1 else [],
                   "feature_source": "url_extracted"}
        import json
        from ..core.config import OUTPUT_DIR
        (OUTPUT_DIR / "dataset_quality.json").write_text(json.dumps(quality, indent=2, default=str), encoding="utf-8")
        return {"datasets": keys}

    return {"job_id": jobs.submit("preprocess", req.model_dump(), work, "Clean datasets")}


@router.get("/preprocessing/report")
def preprocessing_report():
    return read_json("dataset_quality.json")
