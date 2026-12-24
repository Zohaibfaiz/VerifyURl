"""Downloadable report & figure endpoints (CSV, ZIP, Excel, PDF, PNG)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response

from ..core.config import OUTPUT_DIR, PLOTS_DIR
from ..ml.reporting import CSV_FILES, build_csv_zip, build_excel, build_pdf

router = APIRouter(prefix="/api", tags=["reports"])


@router.get("/reports/list")
def list_reports():
    csvs = [{"name": n, "exists": (OUTPUT_DIR / n).exists(),
             "size_bytes": (OUTPUT_DIR / n).stat().st_size if (OUTPUT_DIR / n).exists() else 0}
            for n in CSV_FILES]
    plots = sorted(p.name for p in PLOTS_DIR.glob("*.png"))
    return {"csvs": csvs, "plots": plots, "ready": any(c["exists"] for c in csvs)}


@router.get("/reports/csv/{filename}")
def download_csv(filename: str):
    if filename not in CSV_FILES:
        raise HTTPException(404, f"Unknown CSV '{filename}'. Allowed: {CSV_FILES}")
    p = OUTPUT_DIR / filename
    if not p.exists():
        raise HTTPException(404, f"'{filename}' not generated yet - run the pipeline first.")
    return FileResponse(p, media_type="text/csv", filename=filename)


@router.get("/reports/bundle.zip")
def download_zip():
    return Response(build_csv_zip(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="dbpd_results.zip"'})


@router.get("/reports/excel")
def download_excel():
    if not (OUTPUT_DIR / "feature_stability_scores.csv").exists():
        raise HTTPException(404, "Run the pipeline first to generate report data.")
    return Response(build_excel(),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": 'attachment; filename="dbpd_report.xlsx"'})


@router.get("/reports/pdf")
def download_pdf():
    if not (OUTPUT_DIR / "summary.json").exists():
        raise HTTPException(404, "Run the pipeline first to generate report data.")
    return Response(build_pdf(), media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="dbpd_report.pdf"'})


@router.get("/plots/{filename}")
def get_plot(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".png"):
        raise HTTPException(400, "Invalid plot filename")
    p = PLOTS_DIR / filename
    if not p.exists():
        p2 = OUTPUT_DIR / filename
        if p2.exists():
            p = p2
        else:
            raise HTTPException(404, f"Plot '{filename}' not found")
    return FileResponse(p, media_type="image/png")
