# Dataset Reference Table — AI4I 2020 Predictive Maintenance

Clean, readable summary of [ai4i2020.csv](file:///home/user/industrial-pdm-ml/data/ai4i2020.csv).

---

## 1. File Overview

| Property | Value |
| :--- | :--- |
| File | `data/ai4i2020.csv` |
| File size | `509.8 KB` |
| Encoding | `UTF-8 with BOM` (load with `encoding="utf-8-sig"`) |
| Rows | `10,000` |
| Columns | `14` |
| Missing values | `0` |
| Duplicate rows | `0` |
| Duplicate IDs (`UDI`, `Product ID`) | `0` |

---

## 2. Column Dictionary & Modeling Role

| # | Column | Type | Unique | Nulls | Range / Values | Meaning | Modeling Role |
| :-: | :--- | :--- | :-: | :-: | :--- | :--- | :--- |
| 1 | `UDI` | `int64` | 10,000 | 0 | `1` – `10,000` | Sequential row identifier | **Drop** (not a sensor feature) |
| 2 | `Product ID` | `str` | 10,000 | 0 | `L`/`M`/`H` + 5 digits | Part identifier (prefix matches `Type`) | **Drop** (redundant ID) |
| 3 | `Type` | `str` | 3 | 0 | `L`, `M`, `H` | Product quality variant (Low, Medium, High) | **Feature** (encode) |
| 4 | `Air temperature [K]` | `float64` | 93 | 0 | `295.3` – `304.5` K | Ambient air temperature | **Feature** |
| 5 | `Process temperature [K]` | `float64` | 82 | 0 | `305.7` – `313.8` K | Internal process temperature | **Feature** |
| 6 | `Rotational speed [rpm]` | `int64` | 941 | 0 | `1,168` – `2,886` rpm | Shaft rotational speed | **Feature** |
| 7 | `Torque [Nm]` | `float64` | 577 | 0 | `3.8` – `76.6` Nm | Mechanical torque load | **Feature** |
| 8 | `Tool wear [min]` | `int64` | 246 | 0 | `0` – `253` min | Cumulative tool wear time | **Feature** |
| 9 | `Machine failure` | `int64` | 2 | 0 | `0` (normal), `1` (fail) | Overall failure indicator | **Target** |
| 10 | `TWF` | `int64` | 2 | 0 | `0`, `1` | Tool Wear Failure | **Drop** (target leakage) |
| 11 | `HDF` | `int64` | 2 | 0 | `0`, `1` | Heat Dissipation Failure | **Drop** (target leakage) |
| 12 | `PWF` | `int64` | 2 | 0 | `0`, `1` | Power Failure | **Drop** (target leakage) |
| 13 | `OSF` | `int64` | 2 | 0 | `0`, `1` | Overstrain Failure | **Drop** (target leakage) |
| 14 | `RNF` | `int64` | 2 | 0 | `0`, `1` | Random Failure | **Drop** (target leakage) |

> **Leakage rule:** For predicting `Machine failure`, use only columns `3`–`8` (plus any engineered features computed from them). Do **not** include `UDI`, `Product ID`, or `TWF`/`HDF`/`PWF`/`OSF`/`RNF`.

---

## 3. Sensor Statistics & Outliers

| Sensor Column | Min | Q1 (25%) | Median | Mean | Q3 (75%) | Max | Std Dev | Skew | IQR Outliers |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Air temperature [K]` | 295.3 | 298.3 | 300.1 | 300.00 | 301.5 | 304.5 | 2.00 | 0.114 | 0 |
| `Process temperature [K]` | 305.7 | 308.8 | 310.1 | 310.01 | 311.1 | 313.8 | 1.48 | 0.015 | 0 |
| `Rotational speed [rpm]` | 1,168 | 1,423 | 1,503 | 1,538.78 | 1,612 | 2,886 | 179.28 | 1.993 | 418 |
| `Torque [Nm]` | 3.8 | 33.2 | 40.1 | 39.99 | 46.8 | 76.6 | 9.97 | -0.010 | 69 |
| `Tool wear [min]` | 0 | 53 | 108 | 107.95 | 162 | 253 | 63.65 | 0.027 | 0 |

---

## 4. Target Class Balance

| `Machine failure` | Count | Share | Ratio |
| :-: | :-: | :-: | :-: |
| `0` (Normal) | 9,661 | 96.61% | 28.5 |
| `1` (Failure) | 339 | 3.39% | 1.0 |

---

## 5. Failure Mode Breakdown & Consistency

| Flag | Meaning | Total (`== 1`) | Share | `Machine failure == 1` | `Machine failure == 0` |
| :--- | :--- | :-: | :-: | :-: | :-: |
| `HDF` | Heat Dissipation Failure | 115 | 1.15% | 115 | 0 |
| `OSF` | Overstrain Failure | 98 | 0.98% | 98 | 0 |
| `PWF` | Power Failure | 95 | 0.95% | 95 | 0 |
| `TWF` | Tool Wear Failure | 46 | 0.46% | 46 | 0 |
| `RNF` | Random Failure | 19 | 0.19% | 1 | 18 |

**Important label edge cases:**

| Check | Rows | Notes |
| :--- | :-: | :--- |
| Rows with `0` mode flags active | 9,652 | Includes 9 rows labeled `Machine failure == 1` |
| Rows with `1` mode flag active | 324 | Single failure mode |
| Rows with `2` mode flags active | 23 | Overlapping failure modes |
| Rows with `3` mode flags active | 1 | Overlapping failure modes |
| `Machine failure == 1` with **no** mode flag set | 9 | Target is `1` even though `TWF`–`RNF` are all `0` |
| `Machine failure == 0` with mode flag set | 18 | All 18 have `RNF == 1` |
| `Product ID` prefix ≠ `Type` | 0 | Always consistent |

---

## 6. Failure Rate by Product `Type`

| `Type` | Quality Tier | Total Rows | Failures | Failure Rate |
| :-: | :--- | :-: | :-: | :-: |
| `L` | Low | 6,000 | 235 | 3.92% |
| `M` | Medium | 2,997 | 83 | 2.77% |
| `H` | High | 1,003 | 21 | 2.09% |

---

## 7. Sensors & Derived Physics Features: Normal vs Failure

| Feature | Normal Mean | Normal Median | Failure Mean | Failure Median | Unit / Formula |
| :--- | :-: | :-: | :-: | :-: | :--- |
| `Air temperature [K]` | 299.97 | 300.00 | 300.89 | 301.60 | K |
| `Process temperature [K]` | 310.00 | 310.00 | 310.29 | 310.40 | K |
| `Rotational speed [rpm]` | 1,540.26 | 1,507.00 | 1,496.49 | 1,365.00 | rpm |
| `Torque [Nm]` | 39.63 | 39.90 | 50.17 | 53.70 | Nm |
| `Tool wear [min]` | 106.69 | 107.00 | 143.78 | 165.00 | min |
| **Temp diff** *(derived)* | 10.02 | 9.80 | 9.40 | 9.30 | `Process temp - Air temp` (K) |
| **Power** *(derived)* | 6,244.55 | 6,243.05 | 7,282.82 | 7,611.43 | `Torque × rpm × 2π / 60` (W) |
| **Wear × Torque** *(derived)* | 4,213.84 | 3,952.80 | 7,187.94 | 7,681.80 | `Tool wear × Torque` (min·Nm) |

---

## 8. Strongest Correlations (Pearson `r`)

| Feature A | Feature B | Pearson `r` | Interpretation |
| :--- | :--- | :-: | :--- |
| `Air temperature [K]` | `Process temperature [K]` | `+0.876` | Very strong positive linear link |
| `Rotational speed [rpm]` | `Torque [Nm]` | `-0.875` | Very strong inverse link (power curve) |
| `Machine failure` | `HDF` | `+0.576` | Leakage flag |
| `Machine failure` | `OSF` | `+0.531` | Leakage flag |
| `Machine failure` | `PWF` | `+0.523` | Leakage flag |
| `Machine failure` | `TWF` | `+0.363` | Leakage flag |
| `UDI` | `Process temperature [K]` | `+0.324` | Temperature drift across row order |
| `Torque [Nm]` | `Machine failure` | `+0.191` | Strongest raw sensor correlation |
| `Torque [Nm]` | `OSF` | `+0.183` | High torque drives overstrain |
| `Tool wear [min]` | `OSF` | `+0.156` | High wear drives overstrain |

---

## 9. Sample Data (First 10 Rows)

| UDI | Product ID | Type | Air temp [K] | Process temp [K] | Speed [rpm] | Torque [Nm] | Tool wear [min] | Failure | TWF | HDF | PWF | OSF | RNF |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | M14860 | M | 298.1 | 308.6 | 1551 | 42.8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | L47181 | L | 298.2 | 308.7 | 1408 | 46.3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | L47182 | L | 298.1 | 308.5 | 1498 | 49.4 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4 | L47183 | L | 298.2 | 308.6 | 1433 | 39.5 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| 5 | L47184 | L | 298.2 | 308.7 | 1408 | 40.0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| 6 | M14865 | M | 298.1 | 308.6 | 1425 | 41.9 | 11 | 0 | 0 | 0 | 0 | 0 | 0 |
| 7 | L47186 | L | 298.1 | 308.6 | 1558 | 42.4 | 14 | 0 | 0 | 0 | 0 | 0 | 0 |
| 8 | L47187 | L | 298.1 | 308.6 | 1527 | 40.2 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| 9 | M14868 | M | 298.3 | 308.7 | 1667 | 28.6 | 18 | 0 | 0 | 0 | 0 | 0 | 0 |
| 10 | M14869 | M | 298.5 | 309.0 | 1741 | 28.0 | 21 | 0 | 0 | 0 | 0 | 0 | 0 |

---

## 10. Quick Checklist Before Modeling

| Step | Action |
| :--- | :--- |
| Loading | Always pass `encoding="utf-8-sig"` to strip the BOM |
| Features | Use `Type` + 5 sensors + engineered features (`temp_diff`, `power_W`, `wear_x_torque`) |
| Drop | Remove `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF` |
| Validation | Use stratified train/test split (`28.5:1` class imbalance) |
| Metrics | Track `PR-AUC`, `F1`, `Recall`, and `Precision` (not raw accuracy) |

> To regenerate raw console diagnostics anytime, run: `.venv/bin/python explore.py`
