"""Read-only access to the result files produced by the pipeline (always real, never fabricated)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from ..core.config import OUTPUT_DIR


class NotReady(Exception):
    """Raised when a result file does not exist yet (pipeline not run)."""


def _clean(o):
    """Make NaN/inf JSON-safe."""
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


def read_json(name: str):
    p = OUTPUT_DIR / name
    if not p.exists():
        raise NotReady(f"'{name}' not found - run the pipeline first.")
    return _clean(json.loads(p.read_text(encoding="utf-8")))


def read_csv_records(name: str, **filters) -> list[dict]:
    p = OUTPUT_DIR / name
    if not p.exists():
        raise NotReady(f"'{name}' not found - run the pipeline first.")
    df = pd.read_csv(p)
    for k, v in filters.items():
        if v is not None and k in df.columns:
            df = df[df[k].astype(str) == str(v)]
    return _clean(json.loads(df.to_json(orient="records")))


def exists(name: str) -> bool:
    return (OUTPUT_DIR / name).exists()


def latest_summary() -> dict | None:
    p = OUTPUT_DIR / "summary.json"
    return _clean(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None
