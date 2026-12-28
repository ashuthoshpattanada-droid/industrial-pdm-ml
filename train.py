"""Phase 2 training pipeline: physics features, 5-fold CV tuning, threshold tuning.

Usage:
    .venv/bin/python train.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import (
    ALL_CATEGORICAL_FEATURES,
    ALL_NUMERIC_FEATURES,
    DERIVED_NUMERIC_FEATURES,
    DROP_COLS,
    RAW_CATEGORICAL_FEATURES,
    RAW_FEATURES,
    RAW_NUMERIC_FEATURES,
    TARGET_COL,
    add_physics_features,
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "ai4i2020.csv"
MODELS_DIR = ROOT_DIR / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
TARGET_RECALL_FLOOR = 0.80

# Exact Phase 1 baseline metrics (XGBClassifier, raw features, threshold = 0.50)
PHASE1_BASELINE = {
    "model": "XGBClassifier (Phase 1 baseline)",
    "threshold": 0.50,
    "pr_auc": 0.808501,
    "recall": 0.823529,
    "precision": 0.523364,
    "f1": 0.640000,
    "confusion_matrix": {
        "matrix": [[1881, 51], [12, 56]],
        "tn": 1881,
        "fp": 51,
        "fn": 12,
        "tp": 56,
    },
}


def build_pipeline(classifier) -> Pipeline:
    """Create a leak-free Pipeline with physics features -> ColumnTransformer -> model."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ALL_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, ALL_CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("physics", FunctionTransformer(add_physics_features, validate=False)),
            ("preprocessor", preprocessor),
            ("model", classifier),
        ]
    )


def build_candidates(scale_pos_weight: float) -> list[dict]:
    """Build RandomForest baseline + lightly tuned XGBoost configurations."""
    candidates: list[dict] = [
        {
            "name": "RandomForest (n=200, balanced)",
            "family": "RandomForestClassifier",
            "params": {
                "n_estimators": 200,
                "class_weight": "balanced",
                "n_jobs": -1,
                "random_state": RANDOM_STATE,
            },
            "estimator": lambda p: RandomForestClassifier(**p),
        }
    ]

    for max_depth in (3, 5, 7):
        for learning_rate in (0.03, 0.05):
            for n_estimators in (200, 400):
                name = (
                    f"XGB (d={max_depth}, lr={learning_rate:.2f}, n={n_estimators})"
                )
                params = {
                    "max_depth": max_depth,
                    "learning_rate": learning_rate,
                    "n_estimators": n_estimators,
                    "scale_pos_weight": round(scale_pos_weight, 6),
                    "eval_metric": "aucpr",
                    "n_jobs": -1,
                    "random_state": RANDOM_STATE,
                }
                candidates.append(
                    {
                        "name": name,
                        "family": "XGBClassifier",
                        "params": params,
                        "estimator": lambda p: XGBClassifier(**p),
                    }
                )

    return candidates


def find_oof_thresholds(
    y_train: pd.Series, oof_proba: np.ndarray, recall_floor: float = TARGET_RECALL_FLOOR
) -> dict[str, dict]:
    """Compute candidate thresholds from out-of-fold training probabilities only."""
    precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
    p = precision[:-1]
    r = recall[:-1]
    t = thresholds

    denom = np.where((p + r) > 0, p + r, 1.0)
    f1_scores = (2.0 * p * r) / denom

    # 1. Threshold maximizing F1-score
    idx_f1 = int(np.argmax(f1_scores))
    max_f1 = {
        "threshold": round(float(t[idx_f1]), 6),
        "oof_precision": round(float(p[idx_f1]), 6),
        "oof_recall": round(float(r[idx_f1]), 6),
        "oof_f1": round(float(f1_scores[idx_f1]), 6),
    }

    # 2. Threshold maximizing Precision while keeping Recall >= recall_floor
    valid_mask = r >= recall_floor
    if np.any(valid_mask):
        valid_indices = np.where(valid_mask)[0]
        # Tie-break by higher recall, then higher threshold
        best_idx = max(
            valid_indices,
            key=lambda i: (float(p[i]), float(r[i]), float(t[i])),
        )
        recall_constrained = {
            "recall_floor": recall_floor,
            "threshold": round(float(t[best_idx]), 6),
            "oof_precision": round(float(p[best_idx]), 6),
            "oof_recall": round(float(r[best_idx]), 6),
            "oof_f1": round(float(f1_scores[best_idx]), 6),
        }
    else:
        recall_constrained = {
            "recall_floor": recall_floor,
            "threshold": 0.50,
            "oof_precision": None,
            "oof_recall": None,
            "oof_f1": None,
        }

    return {
        "max_f1": max_f1,
        "max_precision_recall_gte_80": recall_constrained,
    }


def evaluate_at_threshold(
    y_true: pd.Series, y_proba: np.ndarray, threshold: float
) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "threshold": round(float(threshold), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def plot_pr_curve_v2(
    y_test: pd.Series,
    y_proba: np.ndarray,
    winner_name: str,
    metrics_default: dict,
    metrics_tuned: dict,
    baseline_rate: float,
    output_path: Path,
) -> None:
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = metrics_default["pr_auc"]

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)

    ax.plot(
        recall_curve,
        precision_curve,
        linewidth=2.3,
        color="#d62728",
        label=f"Phase 2: {winner_name} (PR-AUC = {pr_auc:.4f})",
    )

    # Operating point at threshold = 0.50
    ax.scatter(
        [metrics_default["recall"]],
        [metrics_default["precision"]],
        s=90,
        color="#1f77b4",
        edgecolors="white",
        linewidths=1.2,
        zorder=5,
        label=(
            f"Threshold = 0.50 "
            f"(R={metrics_default['recall']:.3f}, P={metrics_default['precision']:.3f}, "
            f"F1={metrics_default['f1']:.3f})"
        ),
    )

    # Operating point at tuned max-F1 threshold
    ax.scatter(
        [metrics_tuned["recall"]],
        [metrics_tuned["precision"]],
        s=100,
        color="#2ca02c",
        edgecolors="white",
        linewidths=1.2,
        zorder=6,
        label=(
            f"Tuned max-F1 threshold = {metrics_tuned['threshold']:.4f} "
            f"(R={metrics_tuned['recall']:.3f}, P={metrics_tuned['precision']:.3f}, "
            f"F1={metrics_tuned['f1']:.3f})"
        ),
    )

    # No-skill baseline
    ax.axhline(
        y=baseline_rate,
        color="#555555",
        linestyle="--",
        linewidth=1.5,
        label=f"No-skill baseline (pos. rate = {baseline_rate:.3f})",
    )

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(
        "Phase 2 Precision–Recall Curve — Physics Features + Tuned Model\n"
        f"(vs. Phase 1 Baseline PR-AUC = {PHASE1_BASELINE['pr_auc']:.4f})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.8)
    ax.legend(loc="lower left", frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def print_cv_table(cv_results: list[dict]) -> None:
    print(f"\n{'=' * 78}")
    print(f"{N_SPLITS}-Fold StratifiedKFold CV Results on X_train (metric = average_precision)")
    print("=" * 78)
    print(f"{'Rank':<5} {'Configuration':<38} {'Mean PR-AUC':>12} {'Std':>10}")
    print("-" * 78)
    for rank, row in enumerate(cv_results, start=1):
        marker = " *" if rank == 1 else ""
        print(
            f"{rank:<5} {row['name']:<38} {row['mean_pr_auc']:>12.4f} "
            f"± {row['std_pr_auc']:>7.4f}{marker}"
        )
    print("=" * 78)


def print_test_comparison(rows: list[tuple[str, dict]]) -> None:
    print(f"\n{'=' * 108}")
    print("Held-Out Test Set Comparison vs. Phase 1 Baseline")
    print("=" * 108)
    print(
        f"{'Evaluation':<40} {'Thresh':>7} {'PR-AUC':>8} {'Recall':>8} "
        f"{'Precision':>10} {'F1':>8}  {'CM [TN, FP; FN, TP]':<22}"
    )
    print("-" * 108)
    for label, m in rows:
        cm = m["confusion_matrix"]
        cm_str = f"[[{cm['tn']:4d}, {cm['fp']:3d}], [{cm['fn']:2d}, {cm['tp']:2d}]]"
        print(
            f"{label:<40} {m['threshold']:>7.4f} {m['pr_auc']:>8.4f} {m['recall']:>8.4f} "
            f"{m['precision']:>10.4f} {m['f1']:>8.4f}  {cm_str:<22}"
        )
    print("=" * 108)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset and preserve exact Phase 1 split
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig").drop(columns=DROP_COLS)
    X = df[RAW_FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count
    test_pos_rate = float(y_test.mean())

    print(f"Loaded {len(df):,} rows | Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(
        f"Train balance -> neg: {neg_count:,}, pos: {pos_count:,} "
        f"(scale_pos_weight = {scale_pos_weight:.4f})"
    )
    print(
        f"Test balance  -> neg: {int((y_test == 0).sum()):,}, "
        f"pos: {int((y_test == 1).sum()):,} (pos. rate = {test_pos_rate:.4f})"
    )
    print(f"Added physics features (inside Pipeline): {DERIVED_NUMERIC_FEATURES}")

    # 2. 5-fold StratifiedKFold CV on X_train only
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidates(scale_pos_weight=scale_pos_weight)
    cv_results: list[dict] = []

    for cand in candidates:
        pipe = build_pipeline(cand["estimator"](cand["params"]))
        scores = cross_val_score(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring="average_precision",
            n_jobs=1,
        )
        cv_results.append(
            {
                "name": cand["name"],
                "family": cand["family"],
                "params": cand["params"],
                "mean_pr_auc": round(float(scores.mean()), 6),
                "std_pr_auc": round(float(scores.std()), 6),
                "fold_scores": [round(float(s), 6) for s in scores],
            }
        )

    cv_results.sort(key=lambda r: r["mean_pr_auc"], reverse=True)
    print_cv_table(cv_results)

    winner_info = cv_results[0]
    winner_cand = next(c for c in candidates if c["name"] == winner_info["name"])
    print(
        f"\nCV Winner: {winner_info['name']} "
        f"(PR-AUC = {winner_info['mean_pr_auc']:.4f} ± {winner_info['std_pr_auc']:.4f})"
    )

    # 3. Out-of-fold probabilities on X_train for leak-free threshold tuning
    oof_pipe = build_pipeline(winner_cand["estimator"](winner_cand["params"]))
    oof_proba = cross_val_predict(
        oof_pipe,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    oof_pr_auc = float(average_precision_score(y_train, oof_proba))
    thresholds = find_oof_thresholds(y_train, oof_proba, recall_floor=TARGET_RECALL_FLOOR)

    t_f1 = thresholds["max_f1"]
    t_r80 = thresholds["max_precision_recall_gte_80"]

    print(f"\nOut-of-fold Threshold Tuning on X_train (OOF PR-AUC = {oof_pr_auc:.4f})")
    print("-" * 78)
    print(
        f"  1) Max F1 threshold             : {t_f1['threshold']:.6f} "
        f"(OOF Recall={t_f1['oof_recall']:.4f}, Precision={t_f1['oof_precision']:.4f}, "
        f"F1={t_f1['oof_f1']:.4f})"
    )
    print(
        f"  2) Max Precision (Recall>=0.80) : {t_r80['threshold']:.6f} "
        f"(OOF Recall={t_r80['oof_recall']:.4f}, Precision={t_r80['oof_precision']:.4f}, "
        f"F1={t_r80['oof_f1']:.4f})"
    )

    # 4. Refit winning pipeline on full X_train and evaluate ONCE on X_test
    final_pipeline = build_pipeline(winner_cand["estimator"](winner_cand["params"]))
    final_pipeline.fit(X_train, y_train)
    test_proba = final_pipeline.predict_proba(X_test)[:, 1]

    metrics_050 = evaluate_at_threshold(y_test, test_proba, threshold=0.50)
    metrics_max_f1 = evaluate_at_threshold(y_test, test_proba, threshold=t_f1["threshold"])
    metrics_r80 = evaluate_at_threshold(y_test, test_proba, threshold=t_r80["threshold"])

    print_test_comparison(
        [
            ("Phase 1: XGBClassifier baseline", PHASE1_BASELINE),
            ("Phase 2: Winner @ threshold 0.50", metrics_050),
            ("Phase 2: Winner @ max-F1 threshold", metrics_max_f1),
            ("Phase 2: Winner @ Recall>=0.80 thresh", metrics_r80),
        ]
    )

    delta_pr_auc = metrics_050["pr_auc"] - PHASE1_BASELINE["pr_auc"]
    delta_f1 = metrics_max_f1["f1"] - PHASE1_BASELINE["f1"]
    print(
        f"Delta vs Phase 1 -> PR-AUC: {delta_pr_auc:+.4f} "
        f"({PHASE1_BASELINE['pr_auc']:.4f} -> {metrics_050['pr_auc']:.4f}) | "
        f"F1 (@ max-F1 thresh): {delta_f1:+.4f} "
        f"({PHASE1_BASELINE['f1']:.4f} -> {metrics_max_f1['f1']:.4f})"
    )

    # 5. Save PR curve plot (Phase 2)
    pr_plot_path = MODELS_DIR / "pr_curves_v2.png"
    plot_pr_curve_v2(
        y_test=y_test,
        y_proba=test_proba,
        winner_name=winner_info["name"],
        metrics_default=metrics_050,
        metrics_tuned=metrics_max_f1,
        baseline_rate=test_pos_rate,
        output_path=pr_plot_path,
    )
    print(f"\nSaved PR curve plot : {pr_plot_path}")

    # 6. Persist winning pipeline & metadata
    model_path = MODELS_DIR / "best_pipeline.joblib"
    metadata_path = MODELS_DIR / "metadata.json"

    joblib.dump(final_pipeline, model_path)

    metadata = {
        "phase": 2,
        "winner": winner_info["name"],
        "winner_family": winner_info["family"],
        "winner_params": winner_info["params"],
        "selection_metric": "cv_average_precision",
        "default_threshold": t_f1["threshold"],
        "candidate_thresholds": thresholds,
        "target_column": TARGET_COL,
        "dropped_columns": DROP_COLS,
        "features": {
            "raw": RAW_FEATURES,
            "raw_numeric": RAW_NUMERIC_FEATURES,
            "raw_categorical": RAW_CATEGORICAL_FEATURES,
            "derived_numeric": DERIVED_NUMERIC_FEATURES,
            "all_numeric": ALL_NUMERIC_FEATURES,
            "all_categorical": ALL_CATEGORICAL_FEATURES,
        },
        "split": {
            "test_size": TEST_SIZE,
            "stratified": True,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive_count": pos_count,
            "train_negative_count": neg_count,
            "test_positive_count": int((y_test == 1).sum()),
            "test_negative_count": int((y_test == 0).sum()),
            "test_positive_rate": round(test_pos_rate, 6),
            "scale_pos_weight": round(scale_pos_weight, 6),
        },
        "cv": {
            "strategy": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_STATE})",
            "scoring": "average_precision",
            "winner_mean_pr_auc": winner_info["mean_pr_auc"],
            "winner_std_pr_auc": winner_info["std_pr_auc"],
            "winner_fold_scores": winner_info["fold_scores"],
            "winner_oof_pr_auc": round(oof_pr_auc, 6),
            "all_configs": cv_results,
        },
        "test_metrics": {
            "pr_auc": metrics_050["pr_auc"],
            "at_0_50": metrics_050,
            "at_max_f1_threshold": metrics_max_f1,
            "at_recall_gte_80_threshold": metrics_r80,
        },
        "phase1_baseline": PHASE1_BASELINE,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Saved best pipeline : {model_path}")
    print(f"Saved metadata      : {metadata_path}")


if __name__ == "__main__":
    main()
