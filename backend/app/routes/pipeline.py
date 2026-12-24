"""Core ML pipeline, analysis, training, evaluation, robustness, SHAP and prediction routes."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sklearn.model_selection import train_test_split

from ..core.auth import require_admin
from ..core.config import ATTACK_PREFERRED, DATASETS, FSSConfig, OUTPUT_DIR, RANDOM_STATE
from ..database.db import ModelRecord, SessionLocal
from ..ml import classifiers as clf
from ..ml import data_loader as dl
from ..ml.debiasing import DebiasConfig, select_features
from ..ml.evaluation import evaluate
from ..ml.explainability import shap_available
from ..ml.feature_extraction import FEATURE_DOCS, FEATURE_NAMES, extract_url_features
from ..ml.feature_stability import compute_fss
from ..ml.pipeline import PipelineConfig, Progress, run_pipeline
from ..ml.preprocessing import prepare_dataset, remove_overlap, stratified_cap
from ..ml.robustness import attack_model, benign_medians, flip_features
from ..ml.shortcut_detection import detect_shortcuts, summarise
from ..schemas.api import (CustomAttackRequest, DebiasAnalyzeRequest, PredictRequest,
                           QuickTrainRequest, RunPipelineRequest)
from ..services.jobs import jobs
from ..services.predictor import predict_url
from ..services.results import NotReady, latest_summary, read_csv_records, read_json

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["pipeline"])


# ----------------------------------------------------------------------------
# Overview / Defaults / Status
# ----------------------------------------------------------------------------
@router.get("/config/defaults")
def config_defaults():
    """Return default configurations, available models, and dataset metadata."""
    return {
        "random_state": RANDOM_STATE,
        "available_models": clf.available_models(),
        "model_display": clf.MODEL_DISPLAY,
        "model_params": {k: clf.default_params(k) for k in clf.MODEL_KEYS},
        "shap_available": shap_available(),
        "fss_defaults": FSSConfig().__dict__,
        "debias_defaults": DebiasConfig().__dict__,
        "attack_preferred_features": ATTACK_PREFERRED,
        "datasets": [
            {"key": k, "display": s.display, "url": s.url, "expected_rows": s.expected_rows,
             "optional": s.optional, "notes": s.notes}
            for k, s in DATASETS.items()
        ],
    }


@router.get("/summary")
def get_summary():
    """Real computed KPIs for the Overview Dashboard (returns ready=false if not yet run)."""
    summ = latest_summary()
    quality = None
    try:
        quality = read_json("dataset_quality.json")
    except NotReady:
        pass
    latest_job = jobs.latest()
    if summ is None:
        return {
            "ready": False,
            "datasets_downloaded": sum(1 for k in dl.list_dataset_keys() if dl.is_downloaded(k)),
            "datasets_total": len(dl.list_dataset_keys()),
            "latest_job": latest_job,
            "quality": quality,
        }
    total_urls = 0
    total_phish = 0
    total_benign = 0
    if quality and "datasets" in quality:
        for rep in quality["datasets"].values():
            cq = rep.get("clean_quality", {})
            total_urls += int(cq.get("rows", 0))
            total_phish += int(cq.get("phishing", 0))
            total_benign += int(cq.get("benign", 0))
    return {
        "ready": True,
        **summ,
        "totals": {
            "datasets": len(summ.get("datasets", {})),
            "urls_processed": total_urls,
            "phishing_samples": total_phish,
            "benign_samples": total_benign,
        },
        "latest_job": latest_job,
    }


@router.post("/run-pipeline", dependencies=[Depends(require_admin)])
def start_pipeline(req: RunPipelineRequest | None = None):
    """Launch the full end-to-end DBPD pipeline as a background job."""
    if jobs.is_busy():
        raise HTTPException(409, "Another background job is currently running. Please wait for it to finish.")
    req = req or RunPipelineRequest()
    for k in req.datasets:
        if k not in dl.list_dataset_keys():
            raise HTTPException(422, f"Unknown dataset '{k}'")

    cfg = PipelineConfig(
        datasets=req.datasets,
        models=list(req.models),
        sample_size=req.sample_size,
        test_cap=req.test_cap,
        n_bootstrap=req.n_bootstrap,
        attack_ks=req.attack_ks,
        include_weighting=req.include_weighting,
        fss_mode=req.fss_mode,
        run_shap=req.run_shap,
        seed=req.seed,
        fss=req.fss.as_dict(),
        debias=req.debias.as_dict(),
        model_params=req.model_params,
    )

    def work(update, job_id):
        prog = Progress(on_update=update)
        summary = run_pipeline(cfg, prog, run_id=job_id)
        # Register final models in SQLAlchemy
        try:
            fm = read_json("final_models.json")
            with SessionLocal() as s:
                for m in fm.get("models", []):
                    s.add(ModelRecord(
                        run_id=job_id, name=m["name"], model_key=m["model"], tag=m["tag"],
                        n_features=m["n_features"], path=m["path"],
                        metrics={"pooled_holdout_accuracy": m["pooled_holdout_accuracy"],
                                 "pooled_holdout_f1": m["pooled_holdout_f1"],
                                 "pooled_holdout_roc_auc": m["pooled_holdout_roc_auc"],
                                 "train_seconds": m["train_seconds"]},
                    ))
                s.commit()
        except Exception as exc:
            log.warning("Could not persist model records: %s", exc)
        return summary

    job_id = jobs.submit("pipeline", req.model_dump(), work, req.name or "Full DBPD Pipeline")
    return {"job_id": job_id, "status": "queued"}


@router.get("/status/{job_id}")
def job_status(job_id: str):
    st = jobs.get(job_id)
    if st is None:
        raise HTTPException(404, f"Job '{job_id}' not found")
    return st


@router.get("/status")
def latest_status():
    st = jobs.latest()
    return st or {"status": "idle", "percent": 0, "message": "No jobs started yet"}


# ----------------------------------------------------------------------------
# EDA & Features
# ----------------------------------------------------------------------------
@router.get("/eda")
def get_eda():
    return read_json("eda.json")


@router.get("/features")
def list_features():
    return {
        "n_features": len(FEATURE_NAMES),
        "features": [
            {"feature": f, "group": FEATURE_DOCS[f][0], "description": FEATURE_DOCS[f][1]}
            for f in FEATURE_NAMES
        ],
    }


@router.post("/features/extract")
def extract_single_url(req: PredictRequest):
    feats = extract_url_features(req.url)
    valid = feats.pop("ValidURL", 0.0) >= 1.0
    if not valid:
        raise HTTPException(422, "Could not parse URL (missing hostname).")
    return {
        "url": req.url,
        "valid": valid,
        "features": [
            {"feature": k, "value": float(v), "group": FEATURE_DOCS.get(k, ("", ""))[0],
             "description": FEATURE_DOCS.get(k, ("", ""))[1]}
            for k, v in feats.items()
        ],
    }


# ----------------------------------------------------------------------------
# FSS, Shortcuts & De-Biasing
# ----------------------------------------------------------------------------
def _fss_payload():
    rows = read_csv_records("feature_stability_scores.csv")
    for r in rows:
        raw_flags = r.get("flags")
        r["flags"] = [x for x in str(raw_flags).split("|") if x] if raw_flags else []
    stable = [r for r in rows if r.get("verdict") == "STABLE"]
    shortcut = [r for r in rows if r.get("verdict") == "SHORTCUT"]
    plans = None
    try:
        plans = read_json("debias_plans.json")
    except NotReady:
        pass
    summary = latest_summary() or {}
    return {
        "datasets": summary.get("datasets", {}),
        "n_features": len(rows),
        "n_stable": len(stable),
        "n_shortcut": len(shortcut),
        "temporal_available": bool(rows and any(r.get("temporal_available") for r in rows)),
        "fss_percentile_threshold": rows[0].get("fss_percentile_threshold") if rows else None,
        "plans": plans,
        "features": rows,
        "stable_features": [r["feature"] for r in stable],
        "shortcut_features": [r["feature"] for r in shortcut],
    }


@router.get("/fss")
def get_fss():
    return _fss_payload()


@router.get("/features/stability")
def get_features_stability():
    return _fss_payload()


@router.post("/debiasing/analyze")
def analyze_debiasing(req: DebiasAnalyzeRequest):
    """Interactive what-if de-biasing preview using custom FSS / threshold / weighting settings."""
    # Recompute from cached prepared datasets if available; otherwise apply DebiasConfig to saved FSS.
    keys = req.datasets or [k for k in dl.list_dataset_keys() if dl.is_downloaded(k)]
    fss_overrides = req.fss.as_dict()
    if fss_overrides:
        if len(keys) < 2:
            raise HTTPException(422, "At least two datasets are required to recompute FSS.")
        frames, names = {}, {}
        for k in keys:
            r = prepare_dataset(k)
            frames[k] = r["df"]
            names[k] = dl.display_name(k)
        constant = [f for f in FEATURE_NAMES if all(frames[k][f].nunique() <= 1 for k in keys)]
        feats = [f for f in FEATURE_NAMES if f not in constant]
        Xy = {k: (frames[k][feats], frames[k]["label"].to_numpy()) for k in keys}
        doms = {k: frames[k]["domain"] for k in keys}
        ts = {k: (frames[k]["timestamp"] if "timestamp" in frames[k] else None) for k in keys}
        fss_cfg = FSSConfig(**fss_overrides)
        fss_df = detect_shortcuts(compute_fss(Xy, fss_cfg, ts, doms), keys, names, fss_cfg)
    else:
        p = OUTPUT_DIR / "feature_stability_scores.csv"
        if not p.exists():
            raise NotReady("Run the pipeline first before analyzing de-biasing.")
        fss_df = pd.read_csv(p)
        fss_df["flags"] = fss_df["flags"].fillna("").map(lambda s: [x for x in str(s).split("|") if x])

    dcfg = DebiasConfig(method=req.method, **req.debias.as_dict())
    plan = select_features(fss_df, dcfg)
    return {
        "plan": plan,
        "summary": summarise(fss_df),
        "n_selected": len(plan["selected_features"]),
        "n_removed": len(plan["removed_features"]),
    }


# ----------------------------------------------------------------------------
# Cross-Dataset & Temporal Evaluation
# ----------------------------------------------------------------------------
def _cross_payload(tag: str | None = None, model: str | None = None, scenario: str | None = None):
    rows = read_csv_records("cross_dataset_results.csv", tag=tag, model=model, scenario=scenario)
    mcnemar = read_csv_records("mcnemar_results.csv") if (OUTPUT_DIR / "mcnemar_results.csv").exists() else []
    leakage = read_json("leakage_control.json") if (OUTPUT_DIR / "leakage_control.json").exists() else []
    by_tag: dict[str, list[dict]] = {}
    for r in rows:
        by_tag.setdefault(r["tag"], []).append(r)
    summary = latest_summary() or {}
    return {
        "datasets": summary.get("datasets", {}),
        "headline": summary.get("headline"),
        "rows": rows,
        "by_tag": by_tag,
        "mcnemar": mcnemar,
        "leakage_control": leakage,
    }


@router.get("/cross-dataset")
def get_cross_dataset(
    tag: str | None = Query(None),
    model: str | None = Query(None),
    scenario: str | None = Query(None),
):
    return _cross_payload(tag, model, scenario)


@router.get("/evaluation/results")
def get_evaluation_results(tag: str | None = None, model: str | None = None, scenario: str | None = None):
    return _cross_payload(tag, model, scenario)


@router.get("/evaluation/curves")
def get_curves(model: str = "rf", train: str | None = None, test: str | None = None):
    curves = read_json("curves.json")
    if train and test:
        return {
            tag: curves.get(f"{model}|{train}|{test}|{tag}")
            for tag in ("baseline", "debiased", "weighted")
            if f"{model}|{train}|{test}|{tag}" in curves
        }
    return {"keys": list(curves.keys()), "curves": curves}


@router.get("/evaluation/temporal")
def get_temporal():
    return read_json("temporal.json")


# ----------------------------------------------------------------------------
# Shortcut-Flip Robustness Attack
# ----------------------------------------------------------------------------
def _attack_payload(mode: str | None = None, model: str | None = None, k: int | None = None):
    rows = read_csv_records("shortcut_flip_attack.csv", attack_mode=mode, model=model, k=k)
    summary = latest_summary() or {}
    return {
        "datasets": summary.get("datasets", {}),
        "attack_headline": summary.get("attack_headline", {}),
        "threat_model": (
            "Offline feature-space robustness test. Attacker-controllable lexical features are replaced "
            "with the benign median computed strictly from the TRAINING dataset (no test leakage), and "
            "dependent ratios are recomputed for internal consistency. This tests shortcut reliance, not "
            "guaranteed real-world URL realizability."
        ),
        "rows": rows,
    }


@router.get("/shortcut-attack")
def get_shortcut_attack(mode: str | None = None, model: str | None = None, k: int | None = None):
    return _attack_payload(mode, model, k)


@router.get("/robustness/results")
def get_robustness_results(mode: str | None = None, model: str | None = None, k: int | None = None):
    return _attack_payload(mode, model, k)


@router.post("/robustness/run", dependencies=[Depends(require_admin)])
def run_custom_attack(req: CustomAttackRequest):
    """Run a custom shortcut-flip test on user-chosen features (background job)."""
    if jobs.is_busy():
        raise HTTPException(409, "Another background job is running.")
    for f in req.features:
        if f not in FEATURE_NAMES:
            raise HTTPException(422, f"Unknown feature '{f}'")

    def work(update, job_id):
        update({"step": "attack", "step_label": "Running custom shortcut-flip test",
                "percent": 15.0, "message": "Loading datasets"})
        tr_full = prepare_dataset(req.train_dataset)["df"]
        te_full = prepare_dataset(req.test_dataset)["df"]
        te_clean, removed = remove_overlap(tr_full, te_full)
        tr = stratified_cap(tr_full, req.sample_size, req.seed).reset_index(drop=True)
        ph = te_clean[te_clean["label"] == 1].head(20000).reset_index(drop=True)
        if len(ph) == 0:
            raise RuntimeError("No phishing rows in target test set after overlap removal.")
        fss_rows = read_csv_records("feature_stability_scores.csv")
        all_cols = [r["feature"] for r in fss_rows]
        stable_cols = [r["feature"] for r in fss_rows if r["verdict"] == "STABLE"]
        y_tr = tr["label"].to_numpy()
        med = benign_medians(tr[all_cols], y_tr)
        ph_flipped = flip_features(ph[all_cols], req.features, med)

        update({"percent": 50.0, "message": "Training baseline & de-biased Random Forest"})
        m_base = clf.build_model("rf", y_train=y_tr, seed=req.seed)
        clf.fit_model(m_base, tr[all_cols].to_numpy(np.float32), y_tr)
        m_deb = clf.build_model("rf", y_train=y_tr, seed=req.seed)
        clf.fit_model(m_deb, tr[stable_cols].to_numpy(np.float32), y_tr)

        update({"percent": 85.0, "message": "Evaluating evasion rates"})
        rb = attack_model(m_base, all_cols, ph[all_cols], ph_flipped)
        rd = attack_model(m_deb, stable_cols, ph[all_cols], ph_flipped)
        return {
            "train": req.train_dataset, "test": req.test_dataset, "overlap_removed": removed,
            "flipped_features": req.features,
            "debiased_uses_n_flipped": int(sum(f in stable_cols for f in req.features)),
            "metrics": {
                "n_phishing": rb["n_phishing"],
                "baseline_original_detection": rb["original_detection_rate"],
                "baseline_manipulated_detection": rb["manipulated_detection_rate"],
                "baseline_evasion": rb["evasion_rate"],
                "debiased_original_detection": rd["original_detection_rate"],
                "debiased_manipulated_detection": rd["manipulated_detection_rate"],
                "debiased_evasion": rd["evasion_rate"],
                "evasion_drop": rb["evasion_rate"] - rd["evasion_rate"],
            },
        }

    job_id = jobs.submit("attack", req.model_dump(), work,
                         f"Custom attack {req.train_dataset}→{req.test_dataset}")
    return {"job_id": job_id, "status": "queued"}


# ----------------------------------------------------------------------------
# SHAP & Prediction
# ----------------------------------------------------------------------------
@router.get("/shap")
def get_shap():
    return read_json("shap.json")


@router.post("/predict")
def predict(req: PredictRequest, model: str = Query("rf")):
    if model not in clf.MODEL_KEYS:
        raise HTTPException(422, f"Unknown model '{model}'")
    try:
        return predict_url(req.url, model_key=model)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/shap/local")
def shap_local(req: PredictRequest, model: str = Query("rf")):
    return predict(req, model=model)


# ----------------------------------------------------------------------------
# Models & Quick Training
# ----------------------------------------------------------------------------
@router.get("/models")
def list_models():
    final = read_json("final_models.json")
    return final


@router.post("/models/train", dependencies=[Depends(require_admin)])
def quick_train(req: QuickTrainRequest):
    """Train a single model with custom hyperparameters and evaluate it across all datasets."""
    if jobs.is_busy():
        raise HTTPException(409, "Another background job is running.")
    if not clf.available_models().get(req.model, False):
        raise HTTPException(422, f"Model '{req.model}' is not installed.")
    if req.train_dataset not in dl.list_dataset_keys():
        raise HTTPException(422, f"Unknown dataset '{req.train_dataset}'")

    def work(update, job_id):
        update({"step": "train", "step_label": f"Training {clf.MODEL_DISPLAY[req.model]}",
                "percent": 15.0, "message": "Preparing training data"})
        tr_full = prepare_dataset(req.train_dataset)["df"]
        fss_rows = read_csv_records("feature_stability_scores.csv")
        cols = [r["feature"] for r in fss_rows] if req.mode == "baseline" else [
            r["feature"] for r in fss_rows if r["verdict"] == "STABLE"
        ]
        tr_split, in_te = train_test_split(tr_full, test_size=0.2, stratify=tr_full["label"], random_state=req.seed)
        tr = stratified_cap(tr_split.reset_index(drop=True), req.sample_size, req.seed)
        y_tr = tr["label"].to_numpy()
        update({"percent": 45.0, "message": f"Fitting {clf.MODEL_DISPLAY[req.model]} ({req.mode}, {len(cols)} features)"})
        model = clf.build_model(req.model, req.hyperparameters, y_train=y_tr, seed=req.seed)
        secs = clf.fit_model(model, tr[cols].to_numpy(np.float32), y_tr)
        in_m = evaluate(in_te["label"].to_numpy(), model.predict_proba(in_te[cols].to_numpy(np.float32))[:, 1])

        update({"percent": 75.0, "message": "Evaluating on other downloaded datasets"})
        cross = []
        for k in dl.list_dataset_keys():
            if k == req.train_dataset or not dl.is_downloaded(k):
                continue
            te_full = prepare_dataset(k)["df"]
            te_clean, removed = remove_overlap(tr_full, te_full)
            m = evaluate(te_clean["label"].to_numpy(), model.predict_proba(te_clean[cols].to_numpy(np.float32))[:, 1])
            cross.append({"test": k, "display": dl.display_name(k), "overlap_removed": removed, **m})

        save_name = f"custom_{req.model}_{req.mode}_{job_id}"
        path = clf.save_model(model, save_name, {"features": cols, "model_key": req.model, "tag": req.mode,
                                                 "train_dataset": req.train_dataset, "params": req.hyperparameters})
        with SessionLocal() as s:
            s.add(ModelRecord(run_id=job_id, name=save_name, model_key=req.model, tag=req.mode,
                              n_features=len(cols), path=path,
                              metrics={"in_distribution": in_m, "cross_dataset": cross, "train_seconds": secs}))
            s.commit()
        return {"model_name": save_name, "train_seconds": round(secs, 3), "n_features": len(cols),
                "metrics": {"in_distribution": in_m, "cross_dataset": cross}}

    job_id = jobs.submit("train", req.model_dump(), work,
                         f"{clf.MODEL_DISPLAY[req.model]} ({req.mode}) on {dl.display_name(req.train_dataset)}")
    return {"job_id": job_id, "status": "queued"}
