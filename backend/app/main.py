"""FastAPI application entry point for De-Biased Phishing Detection (DBPD)."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .core.config import CORS_ORIGINS, ROOT_DIR
from .database.db import init_db
from .routes import auth, datasets, experiments, pipeline, reports
from .services.jobs import jobs
from .services.results import NotReady

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    jobs.mark_stale_failed()
    yield


app = FastAPI(
    title="VerifyURL — De-Biased Phishing URL Checker API",
    description="Feature-Stability-Aware Cross-Dataset Evaluation of URL-Based Phishing Classifiers",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS + ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(NotReady)
async def not_ready_handler(request: Request, exc: NotReady):
    return JSONResponse(status_code=404, content={"detail": str(exc), "ready": False})


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "VerifyURL"}


app.include_router(auth.router)
app.include_router(datasets.router)
app.include_router(pipeline.router)
app.include_router(experiments.router)
app.include_router(reports.router)

# Serve built React SPA if frontend/dist exists (convenient single-server deployment on :8000)
_DIST_DIR = ROOT_DIR / "frontend" / "dist"


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa(full_path: str):
    if full_path.startswith("api/") or full_path in ("docs", "redoc", "openapi.json"):
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    if _DIST_DIR.exists():
        candidate = (_DIST_DIR / full_path).resolve()
        if full_path and candidate.is_file() and _DIST_DIR.resolve() in candidate.parents:
            return FileResponse(candidate)
        index = _DIST_DIR / "index.html"
        if index.exists():
            return FileResponse(index)
    return JSONResponse(
        status_code=200,
        content={"service": "DBPD API", "docs": "/docs", "frontend": "Run `npm run build` in frontend/"},
    )
