"""Unit and integration tests for De-Biased Phishing Detection (DBPD)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import FSSConfig, RANDOM_STATE
from app.main import app
from app.ml import classifiers as clf
from app.ml.debiasing import DebiasConfig, select_features
from app.ml.evaluation import bootstrap_ci, evaluate, mcnemar_test
from app.ml.feature_extraction import FEATURE_NAMES, extract_features_df, extract_url_features, normalize_url_for_overlap
from app.ml.feature_stability import compute_fss, univariate_auc
from app.ml.preprocessing import CleanOptions, clean_frame, overlap_matrix, remove_overlap
from app.ml.robustness import attack_model, benign_medians, flip_features
from app.ml.shortcut_detection import detect_shortcuts


# ----------------------------------------------------------------------------
# 1. URL Feature Extraction
# ----------------------------------------------------------------------------
def test_url_feature_extraction_valid_and_malformed():
    f = extract_url_features("https://sub.login-bank.example.com/verify/account?id=123&x=1")
    assert f["ValidURL"] == 1.0
    assert f["IsHTTPS"] == 1.0
    assert f["NoOfSubDomain"] == 2.0
    assert f["NoOfParams"] == 2.0
    assert f["SuspiciousKeywordCount"] >= 3.0
    assert 0.0 <= f["DegitRatioInURL"] <= 1.0

    # Malformed / empty / NaN URLs must never crash
    for bad in [None, "", "   ", float("nan"), "://bad", "x" * 10000]:
        r = extract_url_features(bad)
        assert r["ValidURL"] == 0.0
        assert r["URLLength"] == 0.0


def test_url_normalization_overlap():
    assert normalize_url_for_overlap("https://www.Example.COM/") == "example.com"
    assert normalize_url_for_overlap("http://example.com") == "example.com"


# ----------------------------------------------------------------------------
# 2. Preprocessing & Leakage Control
# ----------------------------------------------------------------------------
def test_preprocessing_and_overlap_removal():
    df_a = pd.DataFrame({
        "url": ["https://www.a.com/", "http://a.com", "https://b.com", "https://conflict.com", "https://conflict.com", ""],
        "label": [0, 0, 1, 0, 1, 1],
    })
    cleaned, steps = clean_frame(df_a, CleanOptions())
    assert steps["dropped_missing"] == 1
    assert steps["dropped_conflicting_labels"] == 2
    assert steps["dropped_duplicates"] == 1
    assert len(cleaned) == 2

    df_b = pd.DataFrame({
        "url": ["https://a.com", "https://only-b.com"],
        "label": [0, 1],
    })
    cleaned_b, _ = clean_frame(df_b, CleanOptions())
    ov = overlap_matrix({"a": cleaned, "b": cleaned_b})
    assert ov[0]["shared_urls"] == 1
    assert ov[0]["label_agree"] == 1

    te_no_leak, removed = remove_overlap(cleaned, cleaned_b)
    assert removed == 1
    assert len(te_no_leak) == 1
    assert not (set(cleaned["norm_url"]) & set(te_no_leak["norm_url"]))


# ----------------------------------------------------------------------------
# 3. Feature Stability Score (FSS) & Shortcut Detection
# ----------------------------------------------------------------------------
def test_fss_direction_consistency_effect_and_constant_features():
    rng = np.random.default_rng(RANDOM_STATE)
    n = 400
    y1 = np.array([0] * (n // 2) + [1] * (n // 2))
    y2 = y1.copy()

    # stable_pos: positively associated in both datasets
    # flipped_shortcut: positively associated in ds1, negatively in ds2
    # constant_feat: zero variance everywhere
    X1 = pd.DataFrame({
        "stable_pos": y1 * 3.0 + rng.normal(0, 0.5, n),
        "stable_neg": -y1 * 2.5 + rng.normal(0, 0.5, n),
        "flipped_shortcut": y1 * 3.0 + rng.normal(0, 0.5, n),
        "one_ds_only": y1 * 2.0 + rng.normal(0, 0.5, n),
        "constant_feat": np.zeros(n),
    })
    X2 = pd.DataFrame({
        "stable_pos": y2 * 2.8 + rng.normal(0, 0.5, n),
        "stable_neg": -y2 * 2.4 + rng.normal(0, 0.5, n),
        "flipped_shortcut": -y2 * 3.0 + rng.normal(0, 0.5, n),
        "one_ds_only": rng.normal(0, 1.0, n),
        "constant_feat": np.zeros(n),
    })

    fss = compute_fss({"ds1": (X1, y1), "ds2": (X2, y2)}, FSSConfig())
    fss = detect_shortcuts(fss, ["ds1", "ds2"])
    by_feat = fss.set_index("feature")

    # Constant feature handled cleanly without NaN FSS
    assert np.isfinite(by_feat.loc["constant_feat", "fss"])
    assert by_feat.loc["constant_feat", "verdict"] == "SHORTCUT"

    # Reversed direction flagged as SHORTCUT with direction_consistency == 0.5
    assert by_feat.loc["flipped_shortcut", "direction_consistency"] == pytest.approx(0.5)
    assert by_feat.loc["flipped_shortcut", "verdict"] == "SHORTCUT"
    assert "direction_reversal" in by_feat.loc["flipped_shortcut", "flags"]

    # Stable features rank highest and have direction_consistency == 1.0
    assert by_feat.loc["stable_pos", "direction_consistency"] == 1.0
    assert by_feat.loc["stable_pos", "verdict"] == "STABLE"
    assert by_feat.loc["stable_pos", "fss"] > by_feat.loc["flipped_shortcut", "fss"]

    # Temporal stability explicitly marked unavailable (never faked)
    assert not bool(fss["temporal_available"].any())
    assert fss["temporal_stability"].isna().all()


# ----------------------------------------------------------------------------
# 4. De-Biasing, Models, Reproducibility & Robustness
# ----------------------------------------------------------------------------
def test_debiasing_models_and_robustness():
    rng = np.random.default_rng(RANDOM_STATE)
    n = 300
    y = np.array([0] * 150 + [1] * 150)
    X = pd.DataFrame({
        "URLLength": (y * 40 + 25 + rng.normal(0, 5, n)).astype(np.float32),
        "NoOfDegitsInURL": (y * 8 + rng.uniform(0, 2, n)).astype(np.float32),
        "DegitRatioInURL": np.zeros(n, dtype=np.float32),
        "IsHTTPS": ((1 - y) * 1.0).astype(np.float32),
        "URLEntropy": (y * 1.5 + 3.0 + rng.normal(0, 0.2, n)).astype(np.float32),
        "NoOfSubDomain": (y * 2 + rng.integers(0, 2, n)).astype(np.float32),
        "PathLength": (y * 15 + 5 + rng.normal(0, 3, n)).astype(np.float32),
    })
    X["DegitRatioInURL"] = (X["NoOfDegitsInURL"] / X["URLLength"].clip(lower=1)).clip(0, 1).astype(np.float32)

    fss_df = pd.DataFrame({
        "feature": list(X.columns),
        "fss": [90.0, 88.0, 85.0, 20.0, 80.0, 25.0, 78.0],
        "verdict": ["STABLE", "STABLE", "STABLE", "SHORTCUT", "STABLE", "SHORTCUT", "STABLE"],
    })
    plan_mask = select_features(fss_df, DebiasConfig(method="mask", min_features=5))
    assert "IsHTTPS" in plan_mask["removed_features"]
    assert "NoOfSubDomain" in plan_mask["removed_features"]
    assert len(plan_mask["selected_features"]) == 5

    plan_w = select_features(fss_df, DebiasConfig(method="weight"))
    assert plan_w["weights"]["IsHTTPS"] < plan_w["weights"]["URLLength"]

    # Verify baseline and de-biased models use intended feature counts and are reproducible
    m1 = clf.build_model("rf", {"n_estimators": 20}, seed=RANDOM_STATE)
    m2 = clf.build_model("rf", {"n_estimators": 20}, seed=RANDOM_STATE)
    clf.fit_model(m1, X[plan_mask["selected_features"]].to_numpy(), y)
    clf.fit_model(m2, X[plan_mask["selected_features"]].to_numpy(), y)
    p1 = clf.predict_proba1(m1, X[plan_mask["selected_features"]].to_numpy())
    p2 = clf.predict_proba1(m2, X[plan_mask["selected_features"]].to_numpy())
    assert np.allclose(p1, p2)
    assert m1.n_features_in_ == len(plan_mask["selected_features"])

    # Metrics + bootstrap CI + McNemar
    ev = evaluate(y, p1)
    assert ev["accuracy"] > 0.9
    ci = bootstrap_ci(y, p1, n_boot=30, seed=RANDOM_STATE)
    assert ci["accuracy"][0] <= ev["accuracy"] <= ci["accuracy"][1]
    mc = mcnemar_test(y, (p1 >= 0.5).astype(int), (p2 >= 0.5).astype(int))
    assert mc["p_value"] == 1.0

    # Robustness ratio consistency
    med = benign_medians(X, y)
    ph = X[y == 1].copy()
    flipped = flip_features(ph, ["NoOfDegitsInURL", "URLLength"], med)
    assert np.allclose(
        flipped["DegitRatioInURL"],
        (flipped["NoOfDegitsInURL"] / flipped["URLLength"].clip(lower=1)).clip(0, 1),
        atol=1e-4,
    )
    res = attack_model(m1, plan_mask["selected_features"], ph, flipped)
    assert 0.0 <= res["evasion_rate"] <= 1.0


# ----------------------------------------------------------------------------
# 5. API Integration Smoke Tests
# ----------------------------------------------------------------------------
def test_api_endpoints():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r = client.get("/api/config/defaults")
    assert r.status_code == 200
    assert len(r.json()["datasets"]) == 3

    r = client.get("/api/features")
    assert r.status_code == 200
    assert r.json()["n_features"] == len(FEATURE_NAMES)

    r = client.post("/api/features/extract", json={"url": "https://example.com/login?a=1"})
    assert r.status_code == 200
    assert r.json()["valid"] is True

    r = client.get("/api/datasets")
    assert r.status_code == 200
    keys = [d["key"] for d in r.json()["datasets"]]
    assert {"phiusiil", "urlphish", "phishofe"}.issubset(set(keys))


def test_admin_auth_protects_mutating_endpoints():
    client = TestClient(app)

    # Unauthenticated calls to admin/mutating endpoints must be rejected with 401
    assert client.post("/api/run-pipeline", json={}).status_code == 401
    assert client.post("/api/datasets/download", json={"datasets": ["phiusiil"]}).status_code == 401
    assert client.delete("/api/experiments/nonexistent").status_code == 401
    assert client.get("/api/auth/me").status_code == 401

    # Wrong password rejected
    r_bad = client.post("/api/auth/login", json={"username": "admin", "password": "wrong"})
    assert r_bad.status_code == 401

    # Valid credentials issue a working Bearer token
    r_ok = client.post("/api/auth/login", json={"username": "admin", "password": "verifyurl2026"})
    assert r_ok.status_code == 200
    token = r_ok.json()["access_token"]
    r_me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r_me.status_code == 200
    assert r_me.json()["authenticated"] is True
    assert r_me.json()["username"] == "admin"
