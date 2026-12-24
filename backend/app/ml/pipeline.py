"""End-to-end DBPD pipeline orchestrator.

Steps (progress is reported per step):
  1 download -> 2 clean + feature extraction -> 3 EDA -> 4 FSS + shortcut detection ->
  5 cross-dataset evaluation (baseline / de-biased [/ weighted], in-distribution reference,
    bootstrap CIs, McNemar, shortcut-flip attack) -> 6 temporal evaluation (if timestamps) ->
  7 SHAP -> 8 final pooled models (for /api/predict) -> 9 save.

Leakage control
---------------
* exact (normalised) URL overlaps between the training dataset and each test dataset are
  removed from the TEST side, and verified (assert) before evaluation;
* scalers live inside sklearn pipelines and are fitted on training data only;
* the shortcut-flip attack uses benign medians of the TRAINING set;
* ``fss_mode='leave_target_out'`` (default) computes the FSS used to de-bias a D->T experiment
  from the datasets *other than T*, so the target's labels never influence feature selection.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
import traceback
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..core.config import (ATTACK_PREFERRED, DATASETS, DB_PATH, FSSConfig, MODELS_DIR, OUTPUT_DIR, PLOTS_DIR,
                           RANDOM_STATE, ROOT_DIR)
from . import classifiers as clf
from . import data_loader as dl
from .debiasing import DebiasConfig, select_features
from .eda import run_eda
from .evaluation import bootstrap_ci, curve_points, evaluate, mcnemar_test
from .explainability import global_shap, shap_available
from .feature_extraction import FEATURE_DOCS, FEATURE_NAMES
from .feature_stability import compute_fss
from .preprocessing import (CleanOptions, overlap_matrix, prepare_dataset, remove_overlap, stratified_cap)
from .robustness import (attack_model, benign_medians, controllable_candidates, flip_features,
                         pick_attack_features)
from .shortcut_detection import detect_shortcuts, summarise

log = logging.getLogger(__name__)

STEP_WEIGHTS = [("download", 6), ("preprocess", 22), ("eda", 5), ("fss", 4), ("cross_dataset", 45),
                ("temporal", 2), ("shap", 6), ("final_models", 8), ("save", 2)]
STEP_LABELS = {
    "download": "Downloading datasets", "preprocess": "Cleaning & extracting URL features",
    "eda": "Exploratory data analysis", "fss": "Computing Feature Stability Scores",
    "cross_dataset": "Training & evaluating (baseline vs de-biased, shortcut-flip attack)",
    "temporal": "Temporal evaluation", "shap": "SHAP explainability", "final_models": "Training final models",
    "save": "Saving results",
}


@dataclass
class PipelineConfig:
    datasets: list[str] = field(default_factory=lambda: ["phiusiil", "urlphish", "phishofe"])
    models: list[str] = field(default_factory=lambda: list(clf.MODEL_KEYS))
    sample_size: int | None = 20000        # stratified cap on TRAIN rows per dataset (None = all)
    test_cap: int | None = 60000           # stratified cap on TEST rows
    n_bootstrap: int = 200
    attack_ks: list[int] = field(default_factory=lambda: [3, 4, 5])
    attack_cap: int = 20000                # max phishing rows attacked per pair
    include_weighting: bool = False        # also run Method B (reliability-based down-weighting)
    fss_mode: str = "leave_target_out"     # or "global"
    run_shap: bool = True
    seed: int = RANDOM_STATE
    fss: dict = field(default_factory=dict)             # overrides for FSSConfig
    debias: dict = field(default_factory=dict)          # overrides for DebiasConfig
    clean: dict = field(default_factory=dict)           # overrides for CleanOptions
    model_params: dict = field(default_factory=dict)    # {model_key: {param: value}}
    use_cached_downloads: bool = True


class Progress:
    """Maps (step, fraction-in-step) to an overall percentage and keeps a log."""

    def __init__(self, on_update: Callable[[dict], None] | None = None):
        self.on_update = on_update
        self.total = sum(w for _, w in STEP_WEIGHTS)
        self.state = {"step": "queued", "step_label": "Queued", "percent": 0.0, "message": "", "logs": []}

    def set(self, step: str, frac: float = 0.0, msg: str = ""):
        done = 0.0
        for s, w in STEP_WEIGHTS:
            if s == step:
                done += w * max(0.0, min(frac, 1.0))
                break
            done += w
        self.state.update(step=step, step_label=STEP_LABELS.get(step, step),
                          percent=round(100 * done / self.total, 1), message=msg)
        if self.on_update:
            self.on_update(dict(self.state))

    def log(self, msg: str):
        log.info(msg)
        self.state["logs"] = (self.state["logs"] + [f"{datetime.now().strftime('%H:%M:%S')}  {msg}"])[-300:]
        if self.on_update:
            self.on_update(dict(self.state))


def _write_json(name: str, obj) -> None:
    (OUTPUT_DIR / name).write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _mat(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return df[cols].to_numpy(np.float32)


def _stable_plan(fss: pd.DataFrame, cfg: PipelineConfig, method: str) -> dict:
    d = {**cfg.debias, "method": method}
    return select_features(fss, DebiasConfig(**d))


# ============================================================================
# Main entry
# ============================================================================
def run_pipeline(cfg: PipelineConfig, prog: Progress, run_id: str | None = None) -> dict:
    t0 = time.perf_counter()
    run_id = run_id or uuid.uuid4().hex[:10]
    warnings: list[str] = []
    seed = cfg.seed
    rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------- 1. download
    keys = list(dict.fromkeys(cfg.datasets))
    usable = []
    for i, k in enumerate(keys):
        try:
            dl.ensure_dataset(k, lambda f, m, i=i: prog.set("download", (i + f) / len(keys), m))
            usable.append(k)
        except dl.DownloadError as exc:
            spec = DATASETS.get(k)
            if spec and spec.optional and len(keys) > 2:
                warnings.append(f"Optional dataset '{k}' skipped: {exc}")
                prog.log(f"WARNING: {exc}")
            else:
                raise
    keys = usable
    if len(keys) < 2:
        raise ValueError("At least two datasets are required for cross-dataset evaluation.")
    names = {k: dl.display_name(k) for k in keys}
    prog.log(f"Datasets ready: {', '.join(names.values())}")

    # ---------------------------------------------------------------- 2. preprocess
    prepared = {}
    for i, k in enumerate(keys):
        prepared[k] = prepare_dataset(k, CleanOptions(**cfg.clean),
                                      cb=lambda f, m, i=i: prog.set("preprocess", (i + f) / len(keys), m))
        r = prepared[k]["report"]
        prog.log(f"{names[k]}: {r['raw_quality']['rows']:,} raw -> {len(prepared[k]['df']):,} clean URLs "
                 f"({r['clean_quality']['phishing_pct']}% phishing)")
    frames = {k: prepared[k]["df"] for k in keys}
    overlaps = overlap_matrix(frames)
    quality = {"datasets": {k: prepared[k]["report"] | {"expected_rows": DATASETS[k].expected_rows if k in DATASETS else None}
                            for k in keys},
               "overlaps": overlaps, "feature_source": "url_extracted (identical extractor for every dataset)",
               "n_features": len(FEATURE_NAMES)}
    # diagnostic only: how many *native* numeric columns do the raw files share?
    native = {k: prepared[k]["report"].get("native_numeric_columns") or [] for k in keys}
    shared = sorted(set.intersection(*[set(c.lower() for c in v) for v in native.values()])) if native else []
    quality["native_common_numeric_columns"] = shared
    quality["native_note"] = (f"Only {len(shared)} numeric columns share a name across the raw files, so features are "
                              "re-extracted from the URL strings with one extractor." if len(shared) < 5 else
                              "Native numeric columns also overlap, but URL-derived features are used for consistency.")
    _write_json("dataset_quality.json", quality)
    for o in overlaps:
        prog.log(f"Overlap {names[o['a']]} ∩ {names[o['b']]}: {o['shared_urls']:,} shared URLs "
                 f"({o['label_conflict']} label conflicts) -> removed from test side")
    constant = [f for f in FEATURE_NAMES if all(frames[k][f].nunique() <= 1 for k in keys)]
    features = [f for f in FEATURE_NAMES if f not in constant]
    if constant:
        warnings.append(f"Features constant in every dataset were excluded from modelling: {constant}")
        prog.log(f"Constant features excluded: {constant}")
    quality["constant_features_excluded"] = constant
    _write_json("dataset_quality.json", quality)
    ts_avail = {k: ("timestamp" in frames[k]) for k in keys}

    # ---------------------------------------------------------------- 3. EDA
    prog.set("eda", 0.1, "Computing statistics and figures")
    eda_stats = run_eda(frames, names, PLOTS_DIR, seed)
    _write_json("eda.json", eda_stats)
    prog.set("eda", 1.0, "EDA complete")

    # ---------------------------------------------------------------- 4. FSS
    prog.set("fss", 0.1, "Computing per-dataset AUC / direction / effect size")
    fss_cfg = FSSConfig(**cfg.fss)
    Xy = {k: (frames[k][features], frames[k]["label"].to_numpy()) for k in keys}
    ts = {k: (frames[k]["timestamp"] if ts_avail[k] else None) for k in keys}
    doms = {k: frames[k]["domain"] for k in keys}
    fss_global = compute_fss(Xy, fss_cfg, ts, doms, seed=seed)
    fss_global = detect_shortcuts(fss_global, keys, names, fss_cfg)
    fss_global["group"] = fss_global["feature"].map(lambda f: FEATURE_DOCS.get(f, ("", ""))[0])
    fss_global["description"] = fss_global["feature"].map(lambda f: FEATURE_DOCS.get(f, ("", ""))[1])
    out = fss_global.copy()
    out["flags"] = out["flags"].map(lambda x: "|".join(x))
    out.to_csv(OUTPUT_DIR / "feature_stability_scores.csv", index=False)
    sc = summarise(fss_global)
    prog.log(f"FSS: {sc['n_stable']} stable / {sc['n_shortcut']} shortcut features "
             f"(temporal stability {'available' if any(ts_avail.values()) else 'unavailable - no timestamps'})")
    if not any(ts_avail.values()):
        warnings.append("No reliable timestamps in any dataset: temporal stability and temporal evaluation are "
                        "reported as unavailable (never simulated).")

    # pair-specific FSS (leave-target-out) --------------------------------------------------
    pair_fss: dict[tuple[str, str], pd.DataFrame] = {}
    for T in keys:
        others = [k for k in keys if k != T]
        if cfg.fss_mode == "leave_target_out" and len(others) >= 2:
            sub = {k: Xy[k] for k in others}
            f = compute_fss(sub, fss_cfg, {k: ts[k] for k in others}, {k: doms[k] for k in others}, seed=seed)
        else:
            f = fss_global
        for D in others:
            pair_fss[(D, T)] = f
    if cfg.fss_mode == "leave_target_out" and len(keys) < 3:
        warnings.append("Only two datasets: leave-target-out FSS is impossible, global FSS (which uses the target's "
                        "statistics) is used for de-biasing - interpret cross-dataset gains with caution.")
    plans_global = {"mask": _stable_plan(fss_global, cfg, "mask")}
    plans_pair_meta = {f"{D}->{T}": _stable_plan(f, cfg, "mask") for (D, T), f in pair_fss.items()}
    _write_json("debias_plans.json", {"global": plans_global, "pairs": plans_pair_meta,
                                       "fss_mode": cfg.fss_mode, "fss_config": asdict(fss_cfg)})
    prog.set("fss", 1.0, "FSS complete")

    # ---------------------------------------------------------------- 5. cross-dataset
    cross = _cross_dataset(cfg, prog, keys, names, frames, features, fss_global, pair_fss, overlaps, warnings, rng)
    cdf = pd.DataFrame(cross["rows"])
    cdf.to_csv(OUTPUT_DIR / "cross_dataset_results.csv", index=False)
    adf = pd.DataFrame(cross["attack_rows"])
    adf.to_csv(OUTPUT_DIR / "shortcut_flip_attack.csv", index=False)
    pd.DataFrame(cross["mcnemar"]).to_csv(OUTPUT_DIR / "mcnemar_results.csv", index=False)
    _write_json("curves.json", cross["curves"])
    _write_json("leakage_control.json", cross["leakage"])

    # ---------------------------------------------------------------- 6. temporal
    temporal = _temporal(cfg, prog, keys, names, frames, features, fss_global, ts_avail)
    _write_json("temporal.json", temporal)

    # ---------------------------------------------------------------- 7. SHAP
    shap_res = _shap(cfg, prog, keys, names, frames, features, fss_global, warnings)
    _write_json("shap.json", shap_res)

    # ---------------------------------------------------------------- 8. final pooled models
    final = _final_models(cfg, prog, keys, names, frames, features, fss_global, run_id, warnings)
    _write_json("final_models.json", final)

    # ---------------------------------------------------------------- 9. save
    prog.set("save", 0.3, "Rendering result figures and summary")
    from .reporting import make_result_figures
    make_result_figures(cdf, adf, fss_global, PLOTS_DIR)
    summary = _summary(cfg, run_id, keys, names, fss_global, cdf, adf, quality, temporal, warnings,
                       time.perf_counter() - t0)
    _write_json("summary.json", summary)
    snap = ROOT_DIR / "experiments" / run_id
    snap.mkdir(parents=True, exist_ok=True)
    for p in OUTPUT_DIR.glob("*"):
        if p.is_file():
            shutil.copy2(p, snap / p.name)
    prog.set("save", 1.0, "Done")
    prog.log(f"Pipeline finished in {time.perf_counter() - t0:.0f}s")
    return summary


# ============================================================================
# Step 5 - cross-dataset evaluation + shortcut-flip attack
# ============================================================================
def _cross_dataset(cfg, prog, keys, names, frames, features, fss_global, pair_fss, overlaps, warnings, rng):
    rows, attack_res, mcn, curves, leakage = [], {}, [], {}, []
    pair_test: dict[tuple[str, str], pd.DataFrame] = {}
    pair_preds: dict[tuple, dict] = {}
    total_units = len(keys) * len(cfg.models)
    unit = 0
    models = [m for m in ["rf", "lgbm", "xgb", "logreg", "mlp"] if m in cfg.models]   # rf first (attack feature choice)
    avail = clf.available_models()
    for m in list(models):
        if not avail.get(m, False):
            warnings.append(f"{clf.MODEL_DISPLAY[m]} is not installed - skipped.")
            models.remove(m)
    if not models:
        raise RuntimeError("No classifiers available.")

    # test sets (overlap removed, capped) --------------------------------------------------
    for D in keys:
        for T in keys:
            if D == T:
                continue
            te, removed = remove_overlap(frames[D], frames[T])
            assert not set(te["norm_url"]) & set(frames[D]["norm_url"]), "LEAKAGE: overlapping URL in test set"
            te = stratified_cap(te, cfg.test_cap, cfg.seed)
            pair_test[(D, T)] = te
            leakage.append({"train": D, "test": T, "test_rows_before_removal": int(len(frames[T])),
                            "overlapping_urls_removed": removed, "test_rows_after": int(len(te)),
                            "verified_disjoint": True})

    for D in keys:
        full = frames[D]
        tr_df, in_te = train_test_split(full, test_size=0.2, stratify=full["label"], random_state=cfg.seed)
        tr_df = stratified_cap(tr_df.reset_index(drop=True), cfg.sample_size, cfg.seed)
        in_te = stratified_cap(in_te.reset_index(drop=True), cfg.test_cap, cfg.seed)
        assert not set(tr_df["norm_url"]) & set(in_te["norm_url"]), "LEAKAGE in in-distribution split"
        y_tr = tr_df["label"].to_numpy()
        med = benign_medians(tr_df[features], y_tr)
        targets = [T for T in keys if T != D]
        fixed_feats: dict[int, list[str]] = {}
        rf_imp_base: dict[str, float] = {}
        phish_cache = {T: pair_test[(D, T)][pair_test[(D, T)]["label"] == 1].head(cfg.attack_cap) for T in targets}
        flipped_cache: dict = {}

        for mk in models:
            unit += 1
            prog.set("cross_dataset", (unit - 1) / total_units,
                     f"{names[D]} · {clf.MODEL_DISPLAY[mk]}: training baseline")
            params = cfg.model_params.get(mk)
            fitted_cache: dict = {}

            def get_variant(tag: str, T: str | None):
                """Return (model, cols, weights, train_seconds, plan) for variant tag on D->T (T None = in-dist)."""
                if tag == "baseline":
                    plan = {"selected_features": features, "removed_features": [], "weights": {}}
                    w = None
                else:
                    fdf = fss_global if T is None else pair_fss[(D, T)]
                    plan = _stable_plan(fdf, cfg, "mask" if tag == "debiased" else "weight")
                    w = (np.array([plan["weights"][f] for f in plan["selected_features"]])
                         if tag == "weighted" else None)
                cols = plan["selected_features"]
                ck = (tag, tuple(cols), None if w is None else tuple(np.round(w, 4)))
                if ck not in fitted_cache:
                    model = clf.build_model(mk, params, weights=w, y_train=y_tr, seed=cfg.seed)
                    secs = clf.fit_model(model, _mat(tr_df, cols), y_tr, weights=w)
                    fitted_cache[ck] = (model, secs)
                    if len(fitted_cache) > 3:                       # bound memory
                        fitted_cache.pop(next(iter(fitted_cache)))
                model, secs = fitted_cache[ck]
                return model, cols, w, secs, plan

            variants = ["baseline", "debiased"] + (["weighted"] if cfg.include_weighting else [])
            for tag in variants:
                if tag != "baseline":
                    prog.set("cross_dataset", (unit - 1 + 0.5) / total_units,
                             f"{names[D]} · {clf.MODEL_DISPLAY[mk]}: training {tag}")
                # ---------- in-distribution reference
                try:
                    model, cols, w, secs, plan = get_variant(tag, None)
                except Exception as exc:
                    warnings.append(f"{clf.MODEL_DISPLAY[mk]} ({tag}) failed on {names[D]}: {exc}")
                    prog.log(f"ERROR {mk}/{tag}/{D}: {exc}")
                    continue
                if tag == "baseline" and mk == models[0]:
                    imp0 = clf.feature_importance(model, cols)
                    rf_imp_base = imp0 or rf_imp_base
                    cand = controllable_candidates(features, include_all_lexical=False)
                    for k in cfg.attack_ks:
                        fixed_feats[k] = pick_attack_features(rf_imp_base, cand, k)
                    prog.log(f"{names[D]}: attacker-controllable features chosen by baseline "
                             f"{clf.MODEL_DISPLAY[mk]} importance: {fixed_feats[max(cfg.attack_ks)]}")
                rows.append(_row(model, cols, tag, mk, D, D, "in_distribution", in_te, secs, cfg, run_id_hint=None,
                                 curves=curves, n_train=len(tr_df), removed=0))
                # ---------- cross-dataset targets
                for T in targets:
                    try:
                        model, cols, w, secs, plan = get_variant(tag, T)
                    except Exception as exc:
                        warnings.append(f"{clf.MODEL_DISPLAY[mk]} ({tag}) failed on {names[D]}->{names[T]}: {exc}")
                        continue
                    te = pair_test[(D, T)]
                    removed = next(l["overlapping_urls_removed"] for l in leakage if l["train"] == D and l["test"] == T)
                    r = _row(model, cols, tag, mk, D, T, "cross_dataset", te, secs, cfg, None, curves,
                             n_train=len(tr_df), removed=removed, keep_pred=True)
                    pair_preds.setdefault((D, T, mk), {})[tag] = r.pop("_pred")
                    rows.append(r)
                    # ---------- shortcut-flip attack (fixed + adaptive)
                    own_imp = clf.feature_importance(model, cols) or {c: rf_imp_base.get(c, 0.0) for c in cols}
                    ph = phish_cache[T]
                    if len(ph) == 0:
                        continue
                    for mode in ("fixed", "adaptive"):
                        for k in cfg.attack_ks:
                            if mode == "fixed":
                                flip = fixed_feats.get(k, [])
                            else:
                                cand = [c for c in controllable_candidates(features, True) if c in cols]
                                flip = pick_attack_features(own_imp, cand, k)
                            ck = (T, tuple(flip))
                            if ck not in flipped_cache:
                                flipped_cache[ck] = flip_features(ph[features], flip, med)
                                if len(flipped_cache) > 40:
                                    flipped_cache.pop(next(iter(flipped_cache)))
                            res = attack_model(model, cols, ph[features], flipped_cache[ck])
                            res["flipped_features"] = flip
                            res["n_flipped_used_by_model"] = int(sum(f in cols for f in flip))
                            attack_res.setdefault((mode, mk, D, T, k), {})[tag] = res
                    del model
            fitted_cache.clear()
            prog.set("cross_dataset", unit / total_units, f"{names[D]} · {clf.MODEL_DISPLAY[mk]} done")

    # McNemar baseline vs de-biased on identical test rows ------------------------------------
    for (D, T, mk), d in pair_preds.items():
        if "baseline" in d and "debiased" in d:
            y = pair_test[(D, T)]["label"].to_numpy()
            r = mcnemar_test(y, d["baseline"], d["debiased"])
            mcn.append({"model": mk, "model_name": clf.MODEL_DISPLAY[mk], "train": D, "test": T, **r})

    attack_rows = []
    for (mode, mk, D, T, k), d in attack_res.items():
        b, db = d.get("baseline"), d.get("debiased")
        if not b or not db:
            continue
        attack_rows.append({
            "attack_mode": mode, "model": mk, "model_name": clf.MODEL_DISPLAY[mk], "train": D, "test": T, "k": k,
            "n_phishing": b["n_phishing"],
            "flipped_features_baseline": "|".join(b["flipped_features"]),
            "flipped_features_debiased": "|".join(db["flipped_features"]),
            "debiased_uses_n_flipped": db["n_flipped_used_by_model"],
            "baseline_original_detection": b["original_detection_rate"],
            "baseline_manipulated_detection": b["manipulated_detection_rate"],
            "baseline_evasion": b["evasion_rate"], "baseline_induced_evasion": b["induced_evasion_rate"],
            "debiased_original_detection": db["original_detection_rate"],
            "debiased_manipulated_detection": db["manipulated_detection_rate"],
            "debiased_evasion": db["evasion_rate"], "debiased_induced_evasion": db["induced_evasion_rate"],
            "evasion_drop": b["evasion_rate"] - db["evasion_rate"],
            "induced_evasion_drop": b["induced_evasion_rate"] - db["induced_evasion_rate"],
        })
    return {"rows": rows, "attack_rows": attack_rows, "mcnemar": mcn, "curves": curves, "leakage": leakage}


def _row(model, cols, tag, mk, D, T, scenario, test_df, secs, cfg, run_id_hint, curves, n_train, removed,
         keep_pred: bool = False) -> dict:
    X = _mat(test_df, cols)
    y = test_df["label"].to_numpy()
    proba = model.predict_proba(X)[:, 1]
    m = evaluate(y, proba)
    ci = bootstrap_ci(y, proba, cfg.n_bootstrap, seed=cfg.seed)
    row = {"model": mk, "model_name": clf.MODEL_DISPLAY[mk], "train": D, "test": T, "scenario": scenario, "tag": tag,
           "n_features": len(cols), "n_train": n_train, "overlap_removed": removed,
           "train_seconds": round(secs, 3), **m}
    for k in ("accuracy", "f1", "roc_auc", "balanced_accuracy"):
        lo, hi = ci.get(k, (float("nan"), float("nan")))
        row[f"{k}_ci_low"], row[f"{k}_ci_high"] = lo, hi
    if scenario == "cross_dataset":
        curves[f"{mk}|{D}|{T}|{tag}"] = curve_points(y, proba)
    if keep_pred:
        row["_pred"] = (proba >= 0.5).astype(np.int8)
    return row


# ============================================================================
# Step 6 - temporal evaluation (only with real timestamps)
# ============================================================================
def _temporal(cfg, prog, keys, names, frames, features, fss_global, ts_avail) -> dict:
    prog.set("temporal", 0.2, "Checking timestamps")
    usable = [k for k in keys if ts_avail[k]]
    if not usable:
        prog.set("temporal", 1.0, "Skipped: no timestamps")
        return {"available": False,
                "reason": "None of the datasets contains a reliable collection timestamp column. Temporal "
                          "stability and temporal evaluation are therefore NOT computed (no dates are invented).",
                "datasets_checked": {k: names[k] for k in keys}, "rows": []}
    out = []
    plan = _stable_plan(fss_global, cfg, "mask")
    for k in usable:
        df = frames[k].dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        cut = int(len(df) * 0.7)
        tr, te = df.iloc[:cut], df.iloc[cut:]
        tr = stratified_cap(tr, cfg.sample_size, cfg.seed)
        te = stratified_cap(te, cfg.test_cap, cfg.seed)
        if te["label"].nunique() < 2 or tr["label"].nunique() < 2:
            continue
        for mk in cfg.models:
            if not clf.available_models().get(mk):
                continue
            for tag, cols in (("baseline", features), ("debiased", plan["selected_features"])):
                m = clf.build_model(mk, cfg.model_params.get(mk), y_train=tr["label"].to_numpy(), seed=cfg.seed)
                secs = clf.fit_model(m, _mat(tr, cols), tr["label"].to_numpy())
                res = evaluate(te["label"].to_numpy(), m.predict_proba(_mat(te, cols))[:, 1])
                out.append({"dataset": k, "model": mk, "tag": tag, "train_until": str(tr["timestamp"].max()),
                            "test_from": str(te["timestamp"].min()), "train_seconds": secs, **res})
    prog.set("temporal", 1.0, "Temporal evaluation complete")
    return {"available": True, "split": "oldest 70% train / newest 30% test", "rows": out}


# ============================================================================
# Step 7 - SHAP
# ============================================================================
def _shap(cfg, prog, keys, names, frames, features, fss_global, warnings) -> dict:
    if not cfg.run_shap or not shap_available():
        msg = "SHAP disabled in config" if not cfg.run_shap else "SHAP is not installed - skipped"
        if cfg.run_shap:
            warnings.append(msg)
        prog.set("shap", 1.0, msg)
        return {"available": False, "reason": msg}
    prog.set("shap", 0.1, "Fitting random forests for SHAP")
    k = "phiusiil" if "phiusiil" in keys else keys[0]
    df = stratified_cap(frames[k], cfg.sample_size, cfg.seed).reset_index(drop=True)
    plan = _stable_plan(fss_global, cfg, "mask")
    sample = df.sample(min(500, len(df)), random_state=cfg.seed)
    verdict = dict(zip(fss_global["feature"], fss_global["verdict"]))
    res = {"available": True, "dataset": names[k], "n_samples": int(len(sample)), "models": {}}
    for tag, cols in (("baseline", features), ("debiased", plan["selected_features"])):
        m = clf.build_model("rf", cfg.model_params.get("rf"), y_train=df["label"].to_numpy(), seed=cfg.seed)
        clf.fit_model(m, _mat(df, cols), df["label"].to_numpy())
        g = global_shap(m, sample[cols], PLOTS_DIR, "" if tag == "baseline" else "_debiased",
                        f"SHAP summary - RF {tag} ({names[k]})")
        imp = g["mean_abs_shap"]
        tot = sum(imp.values()) or 1.0
        g["shortcut_reliance_pct"] = 100 * sum(v for f, v in imp.items() if verdict.get(f) == "SHORTCUT") / tot
        res["models"][tag] = g
        prog.set("shap", 0.1 + 0.4 * (1 if tag == "baseline" else 2), f"SHAP {tag} done")
    # keep the canonical file name requested in the brief
    src = PLOTS_DIR / "shap_summary.png"
    if src.exists():
        shutil.copy2(src, OUTPUT_DIR / "shap_summary.png")
    comp = []
    b, d = res["models"]["baseline"]["mean_abs_shap"], res["models"]["debiased"]["mean_abs_shap"]
    tb, td = sum(b.values()) or 1, sum(d.values()) or 1
    for f in features:
        comp.append({"feature": f, "verdict": verdict.get(f), "baseline_share": b.get(f, 0) / tb,
                     "debiased_share": d.get(f, 0) / td if f in d else 0.0, "removed_in_debiased": f not in d})
    res["comparison"] = sorted(comp, key=lambda r: -r["baseline_share"])
    return res


# ============================================================================
# Step 8 - final pooled models (used by /api/predict and the model registry)
# ============================================================================
def _final_models(cfg, prog, keys, names, frames, features, fss_global, run_id, warnings) -> dict:
    prog.set("final_models", 0.05, "Building path-balanced multi-dataset pool")
    # Counteract the benchmark 'homepage-only benign' bias (PhiUSIIL & PhishOFE benign rows are 100%
    # bare homepages with PathDepth==0): prioritize real path-bearing benign URLs (PathDepth>0) when
    # available alongside homepage benign URLs, paired with balanced phishing samples across datasets.
    all_df = pd.concat([frames[k] for k in keys], ignore_index=True).drop_duplicates("norm_url")
    # STRATUM-BALANCED pooling: benign:phishing is forced to 1:1 *inside* each URL-shape
    # stratum (bare homepage vs. URL-with-path).  Otherwise "has a path => benign" /
    # "is a bare homepage => phishing" becomes a shape shortcut: well-known homepages such as
    # https://github.com/ would be scored from their shape instead of their lexical content.
    cap = cfg.sample_size or 25000
    is_home = all_df["PathDepth"] == 0
    strata = {"home": all_df[is_home], "deep": all_df[~is_home]}
    per_class = max(cap // 2, 500)
    parts, strata_info = [], {}
    for sname, sdf in strata.items():
        b, p = sdf[sdf["label"] == 0], sdf[sdf["label"] == 1]
        n = min(per_class, len(b), len(p))
        strata_info[sname] = {"benign_available": int(len(b)), "phishing_available": int(len(p)), "per_class_used": int(n)}
        if n >= 100:
            parts += [b.sample(n, random_state=cfg.seed), p.sample(n, random_state=cfg.seed)]
    if not parts:                                    # degenerate fallback
        parts = [all_df.sample(min(len(all_df), 2 * per_class), random_state=cfg.seed)]
    pooled = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)
    deep_b = all_df[(all_df["label"] == 0) & (~is_home)]
    warnings.append(f"Final live models use stratum-balanced pooling (benign:phishing = 1:1 within bare-homepage and "
                    f"path-bearing URL strata): {strata_info}")
    tr, te = train_test_split(pooled, test_size=0.2, stratify=pooled["label"], random_state=cfg.seed)
    plan = _stable_plan(fss_global, cfg, "mask")
    y_tr = tr["label"].to_numpy()
    med_all = tr[features].median()
    registry = []
    avail = clf.available_models()
    todo = [(m, t) for m in cfg.models if avail.get(m) for t in ("baseline", "debiased")]
    for i, (mk, tag) in enumerate(todo):
        cols = features if tag == "baseline" else plan["selected_features"]
        prog.set("final_models", 0.1 + 0.85 * i / len(todo), f"{clf.MODEL_DISPLAY[mk]} ({tag})")
        model = clf.build_model(mk, cfg.model_params.get(mk), y_train=y_tr, seed=cfg.seed)
        secs = clf.fit_model(model, _mat(tr, cols), y_tr)
        met = evaluate(te["label"].to_numpy(), model.predict_proba(_mat(te, cols))[:, 1])
        name = f"final_{mk}_{tag}"
        meta = {"features": cols, "medians": med_all[cols].to_dict(), "model_key": mk, "tag": tag,
                "run_id": run_id, "datasets": keys, "random_state": cfg.seed,
                "path_balanced_benign": bool(len(deep_b) >= 1000),
                "trained_at": datetime.now(timezone.utc).isoformat()}
        path = clf.save_model(model, name, meta)
        registry.append({"name": name, "model": mk, "model_name": clf.MODEL_DISPLAY[mk], "tag": tag,
                         "n_features": len(cols), "train_seconds": round(secs, 3), "path": path,
                         "pooled_holdout_accuracy": met["accuracy"], "pooled_holdout_f1": met["f1"],
                         "pooled_holdout_roc_auc": met["roc_auc"], "n_train": int(len(tr)), "n_test": int(len(te))})
    prog.set("final_models", 1.0, "Final models saved")
    return {"note": "Pooled hold-out metrics are IN-DISTRIBUTION (path-balanced multi-dataset pool) and must not "
                    "be read as cross-dataset generalisation performance - see cross_dataset_results.csv for that.",
            "models": registry, "features_baseline": features, "features_debiased": plan["selected_features"]}


# ============================================================================
# Summary
# ============================================================================
def _summary(cfg, run_id, keys, names, fss, cdf, adf, quality, temporal, warnings, secs) -> dict:
    sc = summarise(fss)
    s: dict = {"run_id": run_id, "finished_at": datetime.now(timezone.utc).isoformat(),
               "duration_seconds": round(secs, 1), "config": asdict(cfg), "datasets": {k: names[k] for k in keys},
               "n_features": len(fss), "fss": sc, "warnings": warnings,
               "temporal_available": temporal.get("available", False)}
    if len(cdf):
        base = cdf[cdf.tag == "baseline"]
        ind = base[base.scenario == "in_distribution"]
        crs = base[base.scenario == "cross_dataset"]
        deb = cdf[(cdf.tag == "debiased") & (cdf.scenario == "cross_dataset")]
        s["headline"] = {
            "in_distribution_accuracy_baseline": float(ind.accuracy.mean()),
            "cross_dataset_accuracy_baseline": float(crs.accuracy.mean()),
            "accuracy_drop": float(ind.accuracy.mean() - crs.accuracy.mean()),
            "cross_dataset_accuracy_debiased": float(deb.accuracy.mean()) if len(deb) else None,
            "cross_dataset_f1_baseline": float(crs.f1.mean()),
            "cross_dataset_f1_debiased": float(deb.f1.mean()) if len(deb) else None,
            "cross_dataset_auc_baseline": float(crs.roc_auc.mean()),
            "cross_dataset_auc_debiased": float(deb.roc_auc.mean()) if len(deb) else None,
        }
    if len(adf):
        s["attack_headline"] = {}
        for mode in adf.attack_mode.unique():
            sub = adf[(adf.attack_mode == mode)]
            rf = sub[sub.model == "rf"] if (sub.model == "rf").any() else sub
            s["attack_headline"][mode] = {
                str(int(k)): {"baseline_evasion": float(g.baseline_evasion.mean()),
                              "debiased_evasion": float(g.debiased_evasion.mean()),
                              "evasion_drop": float(g.evasion_drop.mean()), "model": "rf" if (sub.model == "rf").any() else "all"}
                for k, g in rf.groupby("k")}
    s["n_models_trained"] = int(len(cdf))
    return s
