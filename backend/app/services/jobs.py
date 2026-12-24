"""Background job manager.

Long-running work (downloads, the ML pipeline, quick training, attacks) executes in a
single worker thread so FastAPI keeps answering requests while models train.
Progress / logs of each job are kept in memory and polled via ``GET /api/status/{id}``.
"""
from __future__ import annotations

import logging
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable

from ..database.db import Experiment, SessionLocal, utcnow

log = logging.getLogger(__name__)


class JobManager:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dbpd-job")
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def is_busy(self) -> bool:
        with self._lock:
            return any(j["status"] in ("queued", "running") for j in self._jobs.values())

    def submit(self, kind: str, config: dict, fn: Callable[[Callable[[dict], None], str], Any],
               name: str = "") -> str:
        job_id = uuid.uuid4().hex[:10]
        job = {"job_id": job_id, "kind": kind, "status": "queued", "step": "queued", "step_label": "Queued",
               "percent": 0.0, "message": "Waiting for worker", "logs": [], "error": None, "result": None,
               "created_at": datetime.now(timezone.utc).isoformat()}
        with self._lock:
            self._jobs[job_id] = job
        with SessionLocal() as s:
            s.add(Experiment(id=job_id, kind=kind, name=name or f"{kind} {job_id}", status="queued",
                             config=config, random_seed=int(config.get("seed", 42))))
            s.commit()
        self._pool.submit(self._run, job_id, fn, kind)
        return job_id

    def _update(self, job_id: str, state: dict) -> None:
        with self._lock:
            self._jobs[job_id].update(state)

    def _run(self, job_id: str, fn, kind: str) -> None:
        self._update(job_id, {"status": "running", "message": "Started"})
        self._set_db(job_id, status="running")
        try:
            result = fn(lambda st: self._update(job_id, st), job_id)
            self._update(job_id, {"status": "completed", "percent": 100.0, "result": _small(result),
                                  "message": "Completed"})
            self._set_db(job_id, status="completed", summary=result if isinstance(result, dict) else {},
                         done=True)
        except Exception as exc:                                    # noqa: BLE001 - report every failure
            log.error("Job %s failed: %s\n%s", job_id, exc, traceback.format_exc())
            self._update(job_id, {"status": "failed", "error": str(exc), "message": f"Failed: {exc}"})
            self._set_db(job_id, status="failed", error=f"{type(exc).__name__}: {exc}", done=True)

    def _set_db(self, job_id: str, status: str, summary: dict | None = None, error: str | None = None,
                done: bool = False) -> None:
        with SessionLocal() as s:
            e = s.get(Experiment, job_id)
            if not e:
                return
            e.status = status
            if summary is not None:
                e.summary = summary
            if error:
                e.error = error
            if done:
                e.finished_at = utcnow()
                created = e.created_at if e.created_at.tzinfo else e.created_at.replace(tzinfo=timezone.utc)
                e.duration_seconds = (e.finished_at - created).total_seconds()
            s.commit()

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def latest(self) -> dict | None:
        with self._lock:
            if not self._jobs:
                return None
            return dict(sorted(self._jobs.values(), key=lambda j: j["created_at"])[-1])

    def mark_stale_failed(self) -> None:
        """After a server restart no job can still be running - fix their DB state."""
        with SessionLocal() as s:
            for e in s.query(Experiment).filter(Experiment.status.in_(["queued", "running"])).all():
                e.status = "failed"
                e.error = "Server restarted while the job was running."
            s.commit()


def _small(result):
    """Keep only a light version of results in the in-memory job record."""
    if isinstance(result, dict):
        return {k: v for k, v in result.items() if k in ("run_id", "headline", "attack_headline", "warnings",
                                                          "duration_seconds", "metrics")}
    return None


jobs = JobManager()
