# Industrial Predictive Maintenance (AI4I 2020)

End-to-end machine learning pipeline for predicting industrial machine failures using the **UCI AI4I 2020 Predictive Maintenance Dataset** — complete with leak-free preprocessing, domain-informed physics feature engineering, cross-validated model & threshold tuning, full evaluation diagnostics, a **FastAPI** inference service, and a **Streamlit** dashboard.

---

## Project Overview

- **Dataset:** UCI AI4I 2020 (`data/ai4i2020.csv`) — `10,000` rows, `14` columns, `0` missing values, `0` duplicates, loaded with `encoding="utf-8-sig"` to strip the UTF-8 BOM.
- **Class Imbalance:** `9,661` normal (`96.61%`) vs. `339` failure (`3.39%`) — a **`28.5:1`** imbalance ratio (`28.4:1` on the held-out test set: `1,932` neg / `68` pos). Because raw accuracy is misleading here, **PR-AUC (`average_precision`)** is the primary metric.
- **Leak-Free Setup:**
  - Dropped identifiers (`UDI`, `Product ID`) and failure-mode leakage flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) before training.
  - Performed a stratified **80/20 train/test split** (`random_state=42`) *before* any preprocessing, imputation, scaling, or encoding.
  - Kept feature engineering inside the scikit-learn `Pipeline` via `FunctionTransformer(add_physics_features, validate=False)` from [features.py](features.py).
  - Tuned decision thresholds strictly on **5-fold out-of-fold training probabilities**, leaving `X_test` untouched for final evaluation.
- **Physics Feature Engineering:**
  - `temp_diff` = `Process temperature [K] - Air temperature [K]`
  - `power_W` = `Torque [Nm] * Rotational speed [rpm] * (2π / 60)`
  - `wear_x_torque` = `Tool wear [min] * Torque [Nm]`

These 3 derived features account for **`38.0%`** of total Random Forest Gini importance (`power_W`: `0.1880`, `wear_x_torque`: `0.1090`, `temp_diff`: `0.0833`).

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
├── DATA_SUMMARY.md                # Clean markdown reference tables for ai4i2020.csv
├── evaluate.py                    # Generates models/plots/* and evaluation_summary.json
├── explore.py                     # Terminal EDA script for CSV data in data/
├── features.py                    # Shared add_physics_features() transformer & schemas
├── train.py                       # Phase 2 CV training, threshold tuning & artifact export
├── .gitignore
└── README.md
```

---

## Running Locally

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
