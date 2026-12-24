"""Experiment history, comparison, and deletion endpoints."""
from __future__ import annotations

import shutil

from fastapi import APIRouter, Depends, HTTPException

from ..core.auth import require_admin
from ..core.config import ROOT_DIR
from ..database.db import Experiment, ModelRecord, SessionLocal
from ..schemas.api import CompareRequest

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


def _serialize(e: Experiment) -> dict:
    return {
        "id": e.id,
        "kind": e.kind,
        "name": e.name,
        "status": e.status,
        "created_at": e.created_at.isoformat() if e.created_at else None,
        "finished_at": e.finished_at.isoformat() if e.finished_at else None,
        "duration_seconds": round(e.duration_seconds, 1) if e.duration_seconds is not None else None,
        "random_seed": e.random_seed,
        "config": e.config,
        "summary": e.summary,
        "error": e.error,
    }


@router.get("")
def list_experiments():
    with SessionLocal() as s:
        rows = s.query(Experiment).order_by(Experiment.created_at.desc()).limit(100).all()
        return {"experiments": [_serialize(e) for e in rows]}


@router.get("/{exp_id}")
def get_experiment(exp_id: str):
    with SessionLocal() as s:
        e = s.get(Experiment, exp_id)
        if not e:
            raise HTTPException(404, f"Experiment '{exp_id}' not found")
        models = s.query(ModelRecord).filter(ModelRecord.run_id == exp_id).all()
        out = _serialize(e)
        out["models"] = [
            {"id": m.id, "name": m.name, "model_key": m.model_key, "tag": m.tag,
             "n_features": m.n_features, "metrics": m.metrics}
            for m in models
        ]
        return out


@router.post("/compare")
def compare_experiments(req: CompareRequest):
    with SessionLocal() as s:
        rows = s.query(Experiment).filter(Experiment.id.in_(req.ids)).all()
        if len(rows) < 2:
            raise HTTPException(404, "Could not find at least two matching experiments.")
        return {"experiments": [_serialize(e) for e in rows]}


@router.delete("/{exp_id}", dependencies=[Depends(require_admin)])
def delete_experiment(exp_id: str):
    with SessionLocal() as s:
        e = s.get(Experiment, exp_id)
        if not e:
            raise HTTPException(404, f"Experiment '{exp_id}' not found")
        s.query(ModelRecord).filter(ModelRecord.run_id == exp_id).delete()
        s.delete(e)
        s.commit()
    snap = ROOT_DIR / "experiments" / exp_id
    if snap.exists() and snap.is_dir():
        shutil.rmtree(snap, ignore_errors=True)
    return {"deleted": exp_id}
