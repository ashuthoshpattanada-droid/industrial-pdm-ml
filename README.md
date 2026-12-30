# Industrial Predictive Maintenance (AI4I 2020)

An end-to-end, **Dockerized** machine learning system that predicts industrial machine failures in advance from live sensor telemetry — built with leak-free validation, physics-based feature engineering, and **two slim, split Docker containers** (**FastAPI** inference backend + pure-black **Streamlit** dashboard) orchestrated with Docker Compose.

---

## Problem Statement

Unplanned equipment downtime in manufacturing is expensive, disruptive, and unsafe. Detecting impending machine failure from raw sensor telemetry is challenging for three reasons:

1. **Severe Class Imbalance:** Only **`3.39%`** of operating cycles result in failure (`339` failures vs. `9,661` normal runs in AI4I 2020 — a **`28.5:1`** ratio). Standard classifiers optimized for accuracy miss critical failures or flood operators with false alarms.
2. **Nonlinear Physical Failure Modes:** Machine breakdowns arise from combined physical stress — insufficient heat dissipation, out-of-range mechanical power, and excessive tool-wear strain — which raw linear models struggle to separate (`LogisticRegression` baseline PR-AUC: **`0.3818`**).
3. **Data Leakage & Deployment Gaps:** Industrial datasets often include post-failure diagnostic flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) and identifiers (`UDI`, `Product ID`) that leak the target if left in training, and models left inside notebooks are fragile to reproduce or deploy for real-time operators.

## Solution

This project solves all three challenges with a **reproducible, Dockerized predictive maintenance stack**:

- **Leak-Free Training Pipeline ([train.py](train.py), [features.py](features.py)):** Drops all IDs and failure-mode flags, splits **80/20 stratified** (`random_state=42`) *before* any preprocessing, and optimizes for **PR-AUC (`average_precision`)** instead of accuracy.
- **Physics Feature Engineering:** Embeds three domain-informed features directly inside the scikit-learn `Pipeline` (`temp_diff`, `power_W`, `wear_x_torque`), accounting for **`38.0%`** of total Random Forest importance, lifting PR-AUC from **`0.8085` → `0.8622` (`+0.0537`)**, and cutting false alarms by **`92%`** (`51` → **`4`** false positives at equal recall).
- **CV-Driven Model & Threshold Selection:** Uses 5-fold `StratifiedKFold` CV (`0.8877 ± 0.0258` for `RandomForest (n=200, balanced)`) and tunes the decision threshold (`0.55` max-F1 default, `0.57` for higher precision) strictly on out-of-fold training probabilities.
- **Containerized Split Architecture ([Dockerfile.api](Dockerfile.api), [Dockerfile.ui](Dockerfile.ui), [docker-compose.yml](docker-compose.yml)):** Deploys **FastAPI** (`pdm-api`) and **Streamlit** (`pdm-ui`) as two isolated, non-root containers with pinned requirements ([requirements.api.txt](requirements.api.txt), [requirements.ui.txt](requirements.ui.txt)), CI/CD layer caching, Python `urllib` healthchecks, and **much smaller images & build contexts** — runnable anywhere with a single `docker compose up --build -d`.

---

## Docker Architecture

The application is split into **two isolated, single-responsibility containers** orchestrated by Docker Compose — the UI never loads the ML model or its dependencies.

```mermaid
flowchart LR
    User([Browser / Client]) -->|":8501"| UI["pdm-ui<br/>(Streamlit · python:3.11-slim)<br/>non-root appuser"]
    User -->|":8000"| API["pdm-api<br/>(FastAPI · python:3.12-slim)<br/>non-root appuser"]
    UI -->|"POST /predict · GET /health, /metadata<br/>API_URL=http://api:8000"| API
    API -.->|"loads at startup"| Model["models/best_pipeline.joblib<br/>models/metadata.json"]
    UI -.->|"reads static assets"| Assets["models/evaluation_summary.json<br/>models/plots/*.png"]
```

### Design Highlights

- **Split images (strict decoupling):** `pdm-api` carries only inference dependencies (`fastapi`, `scikit-learn`, `xgboost`, `joblib`). `pdm-ui` carries only dashboard dependencies (`streamlit`, `plotly`, `requests`, `pandas`).
- **CI/CD layer caching:** Both Dockerfiles copy and install `requirements.*.txt` *before* copying source code or model files, so code edits rebuild in seconds using cached dependency layers.
- **Security & health:** Both containers run as non-root `appuser`, use `PYTHONDONTWRITEBYTECODE=1` / `PYTHONUNBUFFERED=1`, include Python `urllib` `HEALTHCHECK` probes (no `curl` installed), and restart with `restart: unless-stopped`.
- **Pinned reproducibility:** All dependencies in [requirements.api.txt](requirements.api.txt) and [requirements.ui.txt](requirements.ui.txt) are strictly pinned to the exact versions tested in the containers.

### Image Size Optimization

| Metric | Before | After | Reduction / Note |
| :--- | :---: | :---: | :--- |
| **`pdm-api` (unpacked)** | `1.90 GB` *(python:3.11-slim)* | **`1.33 GB`** *(python:3.12-slim)* | **`−570 MB` (`−30%`)** — also fixed `scikit-learn==1.10.0` compatibility |
| **`pdm-api` (compressed)** | `642 MB` | **`439 MB`** | **`−203 MB` (`−32%`)** faster CI/CD pull & push |
| **`pdm-ui` (unpacked / compressed)** | Bundled w/ ML stack (`1.33 GB`) | **`942 MB` / `208 MB`** | **`−231 MB` (`−53%` compressed)** vs. API image — no ML libs or model |
| **Build context (`.dockerignore`)** | **`1.2 GB`** *(`.venv/` + repo)* | **`6.24 MB` (API) / `761 KB` (UI)** | **`>99%` smaller** build context sent to Docker daemon |

> **Why `python:3.12-slim` for `pdm-api`?** The trained pipeline (`models/best_pipeline.joblib`) was serialized with `scikit-learn==1.10.0` and `numpy==2.6.0` (which require Python `>=3.12`). Under `python:3.11-slim`, pip downgraded to `scikit-learn 1.9.1` and failed to unpickle `Tree.__cinit__()`. Moving `Dockerfile.api` to `python:3.12-slim` fixed startup cleanly **and** shrank the API image by `30%`.

---

## Running with Docker (Recommended)

Build and start both containers in one command:

```bash
docker compose up --build -d
```

- **Streamlit Dashboard:** http://localhost:8501
- **FastAPI Docs (Swagger):** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health

Useful Docker Compose commands:

```bash
# Check container health & ports
docker compose ps

# Inspect image sizes
docker images | grep industrial-pdm-ml

# Stream live logs
docker compose logs -f

# Stop and remove containers
docker compose down
```

---

## CI/CD Pipeline Architecture

Every push and pull request to `main` runs an automated two-stage GitHub Actions workflow ([.github/workflows/ci.yml](.github/workflows/ci.yml)) with least-privilege permissions (`contents: read`).

```mermaid
flowchart LR
    Trigger(["Push / PR to main"]) --> J1["Job 1: lint-and-test<br/>Python 3.12 · pip cache"]
    J1 --> L["ruff check<br/>api/ ui/ features.py tests/"]
    L --> T["pytest -v<br/>features + FastAPI tests"]
    T -->|"passes"| J2["Job 2: docker-smoke-test<br/>Buildx + GHA layer cache"]
    J2 --> BA["Build Dockerfile.api<br/>(scope=api)"]
    J2 --> BU["Build Dockerfile.ui<br/>(scope=ui)"]
    BA & BU --> UP["docker compose up -d --no-build"]
    UP --> HC["Poll /health (:8000) &<br/>/_stcore/health (:8501)"]
    HC --> DN["if: always()<br/>docker compose down"]
```

### What Each Stage Checks

1. **`lint-and-test` (Fast Feedback — Python 3.12)**
   - Installs pinned [requirements.api.txt](requirements.api.txt) with pip caching plus `ruff`, `pytest`, and `httpx`.
   - Runs `ruff check api/ ui/ features.py tests/` to catch syntax, import, and style bugs before building images.
   - Runs `pytest -v` on [tests/test_api.py](tests/test_api.py) to verify:
     - `add_physics_features()` creates `temp_diff`, `power_W`, and `wear_x_torque` without mutating the input DataFrame.
     - `GET /health` returns HTTP `200` with model metadata.
     - `POST /predict` returns HTTP `200` with a valid probability in `[0, 1]` and prediction label.
     - `POST /predict` rejects invalid product `type` (`"X"`) with HTTP `422`.
2. **`docker-smoke-test` (Container Verification — gated by Job 1)**
   - Uses Docker Buildx with GitHub Actions layer caching (`cache-from: type=gha`, `cache-to: type=gha,mode=max`) scoped separately for `api` and `ui` (`load: true`, `push: false`).
   - Boots the full multi-container stack with `docker compose up -d --no-build` so it tests the exact images built by Buildx.
   - Polls both `http://127.0.0.1:8000/health` and `http://127.0.0.1:8501/_stcore/health` for HTTP `200` (prints `docker compose ps` and `docker compose logs` on failure).
   - Always tears containers down (`if: always(): docker compose down`).

---

## Key Dataset Facts

- **Dataset:** UCI AI4I 2020 (`data/ai4i2020.csv`) — `10,000` rows, `14` columns, `0` missing values, `0` duplicates, loaded with `encoding="utf-8-sig"` to strip the UTF-8 BOM.
- **Imbalance:** `9,661` normal (`96.61%`) vs. `339` failure (`3.39%`) overall (`1,932` neg / `68` pos, **`28.4:1`** on the held-out test set).
- **Engineered Features:**
  - `temp_diff` = `Process temperature [K] - Air temperature [K]` (`0.0833` importance)
  - `power_W` = `Torque [Nm] * Rotational speed [rpm] * (2π / 60)` (`0.1880` importance)
  - `wear_x_torque` = `Tool wear [min] * Torque [Nm]` (`0.1090` importance)

---

## Dashboard Preview

Pure-black Streamlit dashboard (`ui/app.py`) decoupled from model artifacts and powered by FastAPI (`/health`, `/metadata`, `/predict`).

### Model Overview & KPIs
![Dashboard Overview](docs/screenshots/dashboard_overview.jpg)

### Diagnostic Curves Gallery
![Dashboard Diagnostics Gallery](docs/screenshots/dashboard_diagnostics.jpg)

### Live Failure Prediction
![Live Failure Prediction](docs/screenshots/dashboard_live_prediction.jpg)

---

## Phase 1 vs. Phase 2 Model Comparison

Held-out test set (`n = 2,000`, `68` actual failures, no-skill PR-AUC baseline = `0.0340`):

| Model / Phase | Threshold | CV PR-AUC (5-fold) | Test PR-AUC | ROC-AUC | Precision | Recall | F1-Score | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1:** `XGBClassifier` *(raw features baseline)* | `0.50` | — | `0.8085` | — | `0.5234` | `0.8235` | `0.6400` | `51` | `12` | `56` |
| **Phase 2:** `RandomForest (n=200, balanced)` *(+ physics)* | `0.50` | `0.8877 ± 0.0258` | **`0.8622`** | **`0.9701`** | `0.9333` | **`0.8235`** | **`0.8750`** | **`4`** | `12` | `56` |
| **Phase 2:** `RandomForest (n=200, balanced)` *(max-F1 default)* | `0.55` | `0.8877 ± 0.0258` | **`0.8622`** | **`0.9701`** | `0.9322` | `0.8088` | `0.8661` | **`4`** | `13` | `55` |
| **Phase 2:** `RandomForest (n=200, balanced)` *(Recall ≥ 0.80)* | `0.57` | `0.8877 ± 0.0258` | **`0.8622`** | **`0.9701`** | **`0.9643`** | `0.7941` | `0.8710` | **`2`** | `14` | `54` |

**Key wins:**
- **PR-AUC:** `0.8085` → **`0.8622`** (`+0.0537` on test; `0.8877 ± 0.0258` 5-fold CV, beating the best tuned `XGBClassifier` CV score of `0.8709 ± 0.0264`).
- **False Positives:** dropped from **`51` → `4`** at `0.50` (and **`2`** at `0.57`) — a **`92%`** reduction in false alarms at equal recall.
- **Error Analysis (`13` FN at `threshold = 0.55`):** `0` `PWF` and `0` `OSF` failures missed (`100%` caught); `9` of `13` missed failures are stochastic `TWF` (Tool Wear Failure), `2` are `HDF`, and `2` carry no failure-mode flag.

---

## Visual Results

### Training Progression (Phase 1 vs. Phase 2)

| Phase 1 Baseline PR Curves | Phase 2 Tuned PR Curve |
| :---: | :---: |
| ![Phase 1 Baseline PR Curves](models/pr_curves.png) | ![Phase 2 PR Curve](models/pr_curves_v2.png) |

### Full Diagnostic Suite (`models/plots/`)

| Precision–Recall Curve | ROC Curve |
| :---: | :---: |
| ![Precision-Recall Curve](models/plots/pr_curve.png) | ![ROC Curve](models/plots/roc_curve.png) |
| *Primary imbalanced metric (`PR-AUC = 0.8622`).* | *`ROC-AUC = 0.9701` (optimistic under `28.4:1` imbalance).* |

| Threshold Tuning Curve | Confusion Matrices (`0.50` vs. `0.55`) |
| :---: | :---: |
| ![Threshold Tuning Curve](models/plots/threshold_tuning.png) | ![Confusion Matrices](models/plots/confusion_matrices.png) |
| *Precision, Recall & F1 across thresholds `0.05–0.95`.* | *Counts and class/total percentages on `n = 2,000` test rows.* |

| Feature Importances | Calibration (Reliability) Curve |
| :---: | :---: |
| ![Feature Importances](models/plots/feature_importance.png) | ![Calibration Curve](models/plots/calibration_curve.png) |
| *Derived physics features highlighted in red (`38.0%` combined).* | *10-bin reliability diagram with log-scale sample counts.* |

---

## Project Structure

```text
industrial-pdm-ml/
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions CI (lint, pytest, Docker smoke test)
├── .streamlit/
│   └── config.toml                # Pure-black obsidian Streamlit theme
├── api/
│   └── main.py                    # FastAPI inference server (/health, /metadata, /predict)
├── data/
│   └── ai4i2020.csv               # UCI AI4I 2020 dataset (10,000 rows, UTF-8 BOM)
├── docs/
│   └── screenshots/               # Dashboard screenshots shown in README
│       ├── dashboard_diagnostics.jpg
│       ├── dashboard_live_prediction.jpg
│       └── dashboard_overview.jpg
├── models/
│   ├── plots/                     # 6 diagnostic PNG charts generated by evaluate.py
│   │   ├── calibration_curve.png
│   │   ├── confusion_matrices.png
│   │   ├── feature_importance.png
│   │   ├── pr_curve.png
│   │   ├── roc_curve.png
│   │   └── threshold_tuning.png
│   ├── best_pipeline.joblib       # Trained Phase 2 scikit-learn Pipeline
│   ├── evaluation_summary.json    # Detailed test metrics, importances & FN breakdown
│   ├── metadata.json              # Winner metadata, CV scores, thresholds & feature lists
│   ├── pr_curves.png              # Phase 1 baseline comparison plot
│   └── pr_curves_v2.png           # Phase 2 PR curve with threshold markers
├── ui/
│   └── app.py                     # Streamlit prediction & diagnostics dashboard
├── .dockerignore                  # Excludes .venv, data, training scripts from build context
├── .gitignore
├── DATA_SUMMARY.md                # Clean markdown reference tables for ai4i2020.csv
├── Dockerfile.api                 # Slim FastAPI inference image (python:3.12-slim, non-root)
├── Dockerfile.ui                  # Slim Streamlit dashboard image (python:3.11-slim, non-root)
├── docker-compose.yml             # Orchestrates pdm-api + pdm-ui over private bridge network
├── evaluate.py                    # Generates models/plots/* and evaluation_summary.json
├── explore.py                     # Terminal EDA script for CSV data in data/
├── features.py                    # Shared add_physics_features() transformer & schemas
├── requirements.api.txt           # Pinned API & ML serving dependencies
├── requirements.ui.txt            # Pinned lightweight UI dependencies
├── tests/
│   └── test_api.py                # Unit & FastAPI integration tests (pytest)
├── train.py                       # Phase 2 CV training, threshold tuning & artifact export
└── README.md
```

---

## Running Locally (Without Docker)

Start the **FastAPI** backend and **Streamlit** dashboard in two terminals (using `.venv`):

```bash
# Terminal 1 — FastAPI backend (http://127.0.0.1:8000)
.venv/bin/uvicorn api.main:app --reload

# Terminal 2 — Streamlit UI (http://localhost:8501)
.venv/bin/streamlit run ui/app.py
```

*(Optional)* Re-run exploration, training, or evaluation:

```bash
.venv/bin/python explore.py
.venv/bin/python train.py
.venv/bin/python evaluate.py
```

---

## API Endpoints

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | Returns service status, loaded `model_name`, and `default_threshold` (`0.55`). |
| `GET` | `/metadata` | Returns full contents of `models/metadata.json` (features, CV results, metrics). |
| `POST` | `/predict` | Accepts the 6 raw sensor fields (plus optional `threshold` override) and returns `failure_probability`, `prediction` (`0`/`1`), `label` (`"Normal"` / `"Failure Alert"`), `threshold_used`, and `model_name`. |

Example request:

```json
POST /predict
{
  "type": "L",
  "air_temp_k": 298.9,
  "process_temp_k": 309.1,
  "rotational_speed_rpm": 2861,
  "torque_nm": 4.6,
  "tool_wear_min": 143
}
```

Example response:

```json
{
  "failure_probability": 1.0,
  "prediction": 1,
  "label": "Failure Alert",
  "threshold_used": 0.55,
  "model_name": "RandomForest (n=200, balanced)"
}
```
