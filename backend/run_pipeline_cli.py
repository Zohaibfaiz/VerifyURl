"""CLI entry point to execute the full DBPD pipeline and record it in the experiment DB."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.database.db import Experiment, ModelRecord, SessionLocal, init_db, utcnow
from app.ml.pipeline import PipelineConfig, Progress, run_pipeline
from app.services.results import read_json


def main():
    parser = argparse.ArgumentParser(description="Run the DBPD ML pipeline end-to-end.")
    parser.add_argument("--sample-size", type=int, default=20000,
                        help="Stratified training row cap per dataset (0 = use all rows)")
    parser.add_argument("--test-cap", type=int, default=60000,
                        help="Stratified test row cap per dataset (0 = use all rows)")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--include-weighting", action="store_true")
    parser.add_argument("--no-shap", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    init_db()
    cfg = PipelineConfig(
        datasets=["phiusiil", "urlphish", "phishofe"],
        models=["logreg", "rf", "lgbm", "xgb", "mlp"],
        sample_size=args.sample_size or None,
        test_cap=args.test_cap or None,
        n_bootstrap=args.bootstrap,
        include_weighting=args.include_weighting,
        run_shap=not args.no_shap,
        seed=args.seed,
    )

    last_key = [None]

    def on_update(st: dict):
        k = (st["step"], int(st["percent"]))
        if k != last_key[0]:
            last_key[0] = k
            print(f"[{st['percent']:5.1f}%] ({st['step']}) {st['message']}", flush=True)

    t0 = time.perf_counter()
    summary = run_pipeline(cfg, Progress(on_update))
    dur = time.perf_counter() - t0
    run_id = summary["run_id"]

    with SessionLocal() as s:
        s.add(Experiment(
            id=run_id, kind="pipeline", name="Full DBPD Pipeline (3 Datasets × 5 Models)",
            status="completed", finished_at=utcnow(), duration_seconds=dur,
            random_seed=cfg.seed, config=summary["config"], summary=summary,
        ))
        fm = read_json("final_models.json")
        for m in fm.get("models", []):
            s.add(ModelRecord(
                run_id=run_id, name=m["name"], model_key=m["model"], tag=m["tag"],
                n_features=m["n_features"], path=m["path"],
                metrics={"pooled_holdout_accuracy": m["pooled_holdout_accuracy"],
                         "pooled_holdout_f1": m["pooled_holdout_f1"],
                         "pooled_holdout_roc_auc": m["pooled_holdout_roc_auc"],
                         "train_seconds": m["train_seconds"]},
            ))
        s.commit()

    print("\n=== PIPELINE COMPLETED ===", flush=True)
    print(json.dumps({
        "run_id": run_id,
        "duration_seconds": round(dur, 1),
        "datasets": summary["datasets"],
        "fss_counts": {k: summary["fss"][k] for k in ("n_features", "n_stable", "n_shortcut")},
        "headline": summary.get("headline"),
        "attack_headline": summary.get("attack_headline"),
        "warnings": summary.get("warnings"),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
