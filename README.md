# VerifyURL — De-Biased Phishing URL Checker

**Full Title:** VerifyURL: Feature-Stability-Aware Cross-Dataset Evaluation of URL-Based Phishing Classifiers  
**Authors:** M. Zohaib (FA23-BSE-048) & Abdul Rehman (FA23-BSE-021)

### Two-Portal Architecture (User Portal + Researcher/Admin Studio)
- **Public User Portal (`/` and `/insights`):** Clean, read-only URL Phishing Scanner with plain-English TreeSHAP explanations and executive research highlights. No internal ML knobs, training buttons, or destructive actions are exposed.
- **Login-Protected Researcher Studio (`/admin`):** Password-protected workbench (`/admin/login`) with full access to Datasets & EDA, Feature Stability (FSS) & De-Biasing Simulator, Cross-Dataset 6-Pair Evaluation, Model Training Lab, Shortcut-Flip Attack Lab, SHAP Lab, and Experiment History. All mutating backend endpoints require a signed Bearer token.
  - Default credentials: **`admin`** / **`verifyurl2026`** (override via `VERIFYURL_ADMIN_USER` / `VERIFYURL_ADMIN_PASS` in `.env`).

---

## 1. Overview & Problem Statement

Machine-learning phishing URL detectors routinely report 95–99% accuracy on single-dataset benchmarks, yet lose substantial accuracy when evaluated on unseen phishing collections. A primary driver is **shortcut learning**: models rely on dataset-specific collection artefacts (such as `https://`, `www.` prefixes, subdomain counts, or overrepresented domains) whose association with phishing labels reverses or vanishes across independent datasets.

**DBPD** is a complete end-to-end ML research web application (FastAPI backend + React/TypeScript/Tailwind dashboard) that:
1. Auto-downloads and cleans three independent phishing URL datasets (**PhiUSIIL**, **URL-Phish**, **PhishOFE**) from official online direct links (plus supports custom dataset uploads with column mapping).
2. Extracts **39 consistent offline URL-lexical & structural features** (zero external network fetches, no HTML/screenshots).
3. Performs **Exploratory Data Analysis (EDA)** and feature-scaling covariate-shift visualization.
4. Computes the **Feature Stability Score (FSS)** combining Direction Consistency, Effect-Size Stability, and Temporal Stability (when timestamps exist).
5. Flags potential **shortcut features** with plain-English explanations and domain-sensitivity diagnostics.
6. Applies **De-Biasing** via Method A (Feature Masking) and Method B (Model-Specific Reliability Down-Weighting).
7. Trains and compares **5 classifier families** (Logistic Regression, Random Forest, LightGBM, XGBoost, MLP 64→32) across all **6 directed cross-dataset transfer pairs** plus 80/20 in-distribution reference splits, with strict exact-URL overlap removal, 95% Bootstrap CIs, and McNemar's test.
8. Evaluates adversarial robustness via a controlled **Shortcut-Flip Attack** (flipping 3–5 attacker-controllable features to benign training medians with ratio consistency).
9. Provides **Global & Local SHAP Explainability**, a live URL prediction playground, experiment tracking (SQLite default / PostgreSQL ready), and **CSV / Excel / ZIP / PDF** report exports.

---

## 2. Datasets (Direct Online URLs)

| Dataset | Expected Rows | Direct URL | Label Handling |
|---|---:|---|---|
| **PhiUSIIL** | 235,795 | `https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip` | Raw `1 = legitimate, 0 = phishing` → **automatically inverted** to `1 = phishing, 0 = benign` |
| **URL-Phish** | 116,600 | `https://data.mendeley.com/public-api/zip/65z9twcx3r/download/2` | `1 = phishing, 0 = benign` (verified via cross-dataset URL overlap) |
| **PhishOFE** | 101,063 | Primary: `https://raw.githubusercontent.com/arikustiawan/PhishOFE/5b6d63776e0c647d564b9b2a87b8fc3c27f9505b/dataset/PhishOFE_ds.csv` (auto-falls back to `.../HEAD/dataset/PhishOFE_ds.csv` if commit URL returns 404) | `1 = phishing, 0 = benign` |

Original raw datasets in `datasets/raw/` are never modified. Cleaned copies are saved in `datasets/processed/` and extracted Parquet feature matrices are cached in `datasets/features/`.

---

## 3. Project Architecture

```
DBPD/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI entry point & Swagger UI (/docs)
│   │   ├── core/config.py           # Paths, dataset URLs, FSS defaults, seed=42
│   │   ├── database/db.py           # SQLAlchemy models (SQLite default / PostgreSQL via DATABASE_URL)
│   │   ├── schemas/api.py           # Pydantic request validation
│   │   ├── routes/                  # Modular endpoints: datasets, pipeline, experiments, reports
│   │   ├── services/                # Background JobManager, Results reader, Live URL Predictor
│   │   └── ml/
│   │       ├── data_loader.py       # Auto-download, ZIP extraction, column mapping, uploads
│   │       ├── feature_extraction.py# 39 offline lexical/domain/statistical URL features
│   │       ├── preprocessing.py     # Cleaning, quality reports, overlap/leakage removal
│   │       ├── eda.py               # EDA statistics, scaling shift & Matplotlib/Seaborn figures
│   │       ├── feature_stability.py # Mathematical FSS (Direction + Effect + Temporal)
│   │       ├── shortcut_detection.py# Rule + statistical shortcut flagging & explanations
│   │       ├── debiasing.py         # Method A (Masking) & Method B (Reliability Down-Weighting)
│   │       ├── classifiers.py       # LogReg, RF (300), LightGBM (300), XGBoost (300), MLP (64→32)
│   │       ├── evaluation.py        # Metrics, Bootstrap CIs, McNemar's test, ROC/PR curves
│   │       ├── robustness.py        # Offline feature-space Shortcut-Flip attack (fixed & adaptive)
│   │       ├── explainability.py    # TreeSHAP global/local + occlusion fallback
│   │       ├── pipeline.py          # End-to-end orchestrator with leave-target-out FSS
│   │       └── reporting.py         # Result plots, CSV ZIP, Excel (.xlsx), PDF report
│   ├── run_pipeline_cli.py          # CLI runner for the full ML pipeline
│   ├── tests/test_dbpd.py           # Pytest unit & API integration test suite
│   └── requirements.txt
├── frontend/                        # React 18 + TypeScript + Vite + Tailwind CSS + Recharts
│   └── src/
│       ├── components/              # Layout (dark/light sidebar), KPI cards, Banners
│       ├── hooks/useJob.tsx         # Live background job polling context
│       ├── services/api.ts          # Typed API client
│       └── pages/                   # 7 pages: Dashboard, Datasets & EDA, FSS, Cross-Dataset,
│                                    #          Shortcut-Flip Attack, Predict & SHAP, Reports & About
├── datasets/                        # raw/, processed/, features/
├── outputs/                         # Real CSV, JSON, and PNG plots
├── trained_models/                  # Persisted joblib models
├── experiments/                     # SQLite DB & per-run snapshots
├── .env.example
├── docker-compose.yml
└── README.md
```

---

## 4. Installation & Local Run Instructions

### Quick Run (Already Set Up — Copy & Paste in PowerShell)

#### Option 1: One-Command Launch — Backend + Frontend (Recommended)
```powershell
cd "c:\Users\user\Desktop\Machine Learning\DBPD"
.\start_dbpd.ps1
```
*(If PowerShell blocks script execution, run:)*
```powershell
powershell -ExecutionPolicy Bypass -File "c:\Users\user\Desktop\Machine Learning\DBPD\start_dbpd.ps1"
```
- **Public User Portal (URL Scanner):** `http://localhost:5173`
- **Researcher / Admin Studio Login:** `http://localhost:5173/admin/login` *(Default: `admin` / `verifyurl2026`)*
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

#### Option 2: Single-Terminal Launch (FastAPI Serves Both API & Built React UI)
```powershell
cd "c:\Users\user\Desktop\Machine Learning\DBPD\backend"
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Then open **`http://127.0.0.1:8000`** in your browser.

#### Option 3: Manual Two-Terminal Launch
**Terminal 1 (Backend API):**
```powershell
cd "c:\Users\user\Desktop\Machine Learning\DBPD\backend"
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
**Terminal 2 (Frontend UI):**
```powershell
cd "c:\Users\user\Desktop\Machine Learning\DBPD\frontend"
node dev-server.mjs
```
Then open **`http://localhost:5173`** in your browser.

---

### First-Time Setup & Useful Commands

#### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Node.js 18+ & npm

#### Backend Setup
```powershell
cd "c:\Users\user\Desktop\Machine Learning\DBPD"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```
*(Optional: To use PostgreSQL instead of the default local SQLite database, copy `.env.example` to `.env` and set `DATABASE_URL=postgresql+psycopg://...`.)*

#### Frontend Setup / Rebuild (only needed after editing frontend code)
```powershell
cd "c:\Users\user\Desktop\Machine Learning\DBPD\frontend"
npm install
npm run build
```

#### Re-Run Full ML Pipeline via CLI (models & results are already saved)
```powershell
cd "c:\Users\user\Desktop\Machine Learning\DBPD"
.\.venv\Scripts\python.exe backend\run_pipeline_cli.py --sample-size 20000 --test-cap 60000
```

#### Run Automated Tests
```powershell
cd "c:\Users\user\Desktop\Machine Learning\DBPD\backend"
..\.venv\Scripts\python.exe -m pytest -v
```

---

## 5. Key API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/run-pipeline` | POST | Start full ML pipeline in background, returns `job_id` |
| `/api/status/{job_id}` | GET | Poll step-level progress (%, step name, live logs) |
| `/api/datasets` | GET | List datasets and quality statistics |
| `/api/datasets/upload` | POST | Upload custom CSV/TSV/Parquet/XLSX/ZIP dataset |
| `/api/eda` | GET | Exploratory data analysis stats, histograms & correlations |
| `/api/fss` | GET | Feature Stability Scores, per-dataset directions & shortcut flags |
| `/api/debiasing/analyze` | POST | Interactive what-if feature masking / weighting preview |
| `/api/cross-dataset` | GET | Cross-dataset & in-distribution results + McNemar tests + leakage audit |
| `/api/shortcut-attack` | GET | Shortcut-flip evasion rates (baseline vs de-biased) |
| `/api/predict` | POST | Predict phishing/benign for any URL with SHAP feature contributions |
| `/api/shap` | GET | Global SHAP importance comparison & summary plots |
| `/api/reports/csv/{name}` | GET | Download individual CSV outputs |
| `/api/reports/pdf` / `excel` / `bundle.zip` | GET | Export PDF report, Excel workbook, or full ZIP bundle |

---

## 6. Output Files Description (`outputs/`)

- **`feature_stability_scores.csv`**: Rank, FSS (0–100), `core_score`, direction consistency, mean/min/max effect sizes, per-dataset AUCs/directions/correlations, domain sensitivity, shortcut flags, explanation, and `STABLE`/`SHORTCUT` verdict.
- **`cross_dataset_results.csv`**: Every model × train→test pair × `baseline`/`debiased`/`weighted` evaluation row with accuracy, ROC-AUC, PR-AUC, F1, precision, recall, FPR, FNR, confusion matrix (`tn`, `fp`, `fn`, `tp`), 95% bootstrap CIs, and count of overlapping URLs removed.
- **`shortcut_flip_attack.csv`**: Fixed & adaptive shortcut-flip results across `k ∈ {3, 4, 5}` flipped features and all models: original/manipulated detection rates, `baseline_evasion`, `debiased_evasion`, and `evasion_drop`.
- **`mcnemar_results.csv`**: Paired McNemar significance tests between baseline and de-biased predictions.
- **`shap_summary.png`** & **`outputs/plots/*.png`**: High-resolution EDA, scaling, FSS, accuracy heatmap, evasion comparison, and SHAP summary plots.

---

## 7. Honest Research Limitations

- **No Timestamps in Public Benchmarks:** PhiUSIIL, URL-Phish, and PhishOFE do not include verified collection dates; DBPD explicitly reports temporal stability and temporal evaluation as unavailable rather than synthesizing dates.
- **Feature-Space Perturbation:** The shortcut-flip test mutates feature vectors using benign training medians and recomputes dependent ratios; it measures reliance on controllable lexical features rather than guaranteeing every vector maps to a live working URL.
- **URL-Only Scope:** Purely lexical models cannot detect benign-looking compromised domains without page content or DNS/TLS signals.
- **Experimental Cutoffs:** Default FSS weights (`0.4 / 0.4 / 0.2`) and the 30th-percentile shortcut cutoff are configurable experimental choices, not universal standards.
