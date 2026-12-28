"""Generate pure-black styled evaluation charts and diagnostics for the Phase 2 model.

Usage:
    .venv/bin/python evaluate.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Ensure custom pipeline transformer module is importable before joblib.load
import features  # noqa: E402, F401
from features import DROP_COLS, RAW_FEATURES, TARGET_COL, add_physics_features  # noqa: E402

DATA_PATH = ROOT_DIR / "data" / "ai4i2020.csv"
MODELS_DIR = ROOT_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"
MODEL_PATH = MODELS_DIR / "best_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
SUMMARY_PATH = MODELS_DIR / "evaluation_summary.json"

FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
EVAL_THRESHOLDS = [0.50, 0.55, 0.57]
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Pure-black obsidian palette
BG = "#000000"
LEGEND_BG = "#0A0C10"
GRID = "#1A1D24"
SPINE = "#252936"
TEXT = "#E5E7EB"
MUTED = "#8B949E"
BASELINE = "#4B5563"

# Distinct chart accent colors
CYAN = "#00E5FF"
VIOLET = "#A78BFA"
ROSE = "#FB7185"
AMBER = "#F59E0B"
GOLD = "#FBBF24"
EMERALD = "#10B981"
TEAL = "#2DD4BF"
SKY = "#38BDF8"


def apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "savefig.facecolor": BG,
            "savefig.edgecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.9,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "grid.color": GRID,
            "grid.linestyle": "-",
            "grid.linewidth": 0.75,
            "grid.alpha": 0.95,
            "legend.facecolor": LEGEND_BG,
            "legend.edgecolor": SPINE,
            "legend.framealpha": 0.94,
            "legend.labelcolor": TEXT,
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor(BG)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.75, alpha=0.95)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)


def compute_metrics(
    y_true: pd.Series, y_proba: np.ndarray, threshold: float, pr_auc: float, roc_auc: float
) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(pr_auc), 6),
        "roc_auc": round(float(roc_auc), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "specificity": round(float(specificity), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _clean_feature_name(raw_name: str) -> str:
    for prefix in ("num__", "cat__"):
        if raw_name.startswith(prefix):
            return raw_name[len(prefix) :]
    return raw_name


def plot_pr_curve(
    y_test: pd.Series,
    y_proba: np.ndarray,
    metrics_50: dict,
    metrics_55: dict,
    baseline_rate: float,
    output_path: Path,
) -> None:
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = metrics_50["pr_auc"]

    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=180)
    style_axes(ax)

    # Subtle glow fill under curve
    ax.fill_between(rec, prec, 0, color=CYAN, alpha=0.06)
    ax.plot(rec, prec, color=CYAN, linewidth=2.4, label=f"Phase 2 RF (PR-AUC = {pr_auc:.4f})")

    ax.scatter(
        [metrics_50["recall"]],
        [metrics_50["precision"]],
        s=105,
        color=AMBER,
        edgecolors=BG,
        linewidths=1.6,
        zorder=5,
        label=(
            f"Threshold 0.50  (R={metrics_50['recall']:.3f}, "
            f"P={metrics_50['precision']:.3f}, F1={metrics_50['f1']:.3f})"
        ),
    )
    ax.scatter(
        [metrics_55["recall"]],
        [metrics_55["precision"]],
        s=105,
        color=EMERALD,
        edgecolors=BG,
        linewidths=1.6,
        zorder=6,
        label=(
            f"Threshold 0.55  (R={metrics_55['recall']:.3f}, "
            f"P={metrics_55['precision']:.3f}, F1={metrics_55['f1']:.3f})"
        ),
    )
    ax.axhline(
        y=baseline_rate,
        color=BASELINE,
        linestyle="--",
        linewidth=1.4,
        label=f"No-skill baseline (pos. rate = {baseline_rate:.3f})",
    )

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall", fontsize=11, labelpad=8)
    ax.set_ylabel("Precision", fontsize=11, labelpad=8)
    ax.set_title("Precision–Recall Curve", fontsize=13.5, fontweight="bold", pad=12, color=TEXT)
    ax.legend(loc="lower left", frameon=True, fontsize=9.1, borderpad=0.65)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_roc_curve(
    y_test: pd.Series,
    y_proba: np.ndarray,
    roc_auc: float,
    imbalance_ratio: float,
    output_path: Path,
) -> None:
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=180)
    style_axes(ax)

    ax.fill_between(fpr, tpr, 0, color=VIOLET, alpha=0.07)
    ax.plot(fpr, tpr, color=VIOLET, linewidth=2.4, label=f"Phase 2 RF (ROC-AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color=BASELINE, linestyle="--", linewidth=1.4, label="Random baseline (AUC = 0.5000)")

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.03)
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=11, labelpad=8)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11, labelpad=8)
    ax.set_title("ROC Curve", fontsize=13.5, fontweight="bold", pad=22, color=TEXT)
    ax.text(
        0.5,
        1.025,
        f"Note: ROC can look overly optimistic on {imbalance_ratio:.1f}:1 imbalanced data compared to PR-AUC",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.2,
        color=MUTED,
    )
    ax.legend(loc="lower right", frameon=True, fontsize=9.3, borderpad=0.65)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_threshold_tuning(
    y_test: pd.Series, y_proba: np.ndarray, output_path: Path
) -> None:
    thresholds = np.linspace(0.05, 0.95, 181)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred, zero_division=0))
        f1s.append(f1_score(y_test, y_pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=180)
    style_axes(ax)

    ax.plot(thresholds, precisions, color=CYAN, linewidth=2.2, label="Precision")
    ax.plot(thresholds, recalls, color=ROSE, linewidth=2.2, label="Recall")
    ax.plot(thresholds, f1s, color=GOLD, linewidth=2.4, label="F1-score")

    ax.axvline(0.50, color="#6B7280", linestyle="--", linewidth=1.35, label="Threshold = 0.50")
    ax.axvline(0.55, color=EMERALD, linestyle="--", linewidth=1.55, label="Tuned default = 0.55")

    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Decision Threshold", fontsize=11, labelpad=8)
    ax.set_ylabel("Score", fontsize=11, labelpad=8)
    ax.set_title("Precision, Recall & F1-Score vs. Decision Threshold", fontsize=13.5, fontweight="bold", pad=12, color=TEXT)
    ax.legend(loc="lower left", frameon=True, fontsize=9.1, borderpad=0.65)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_confusion_matrices(
    metrics_50: dict, metrics_55: dict, output_path: Path
) -> None:
    # Custom obsidian -> indigo -> teal -> emerald colormap
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "obsidian_emerald",
        ["#090C12", "#172554", "#0E7490", "#10B981"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), dpi=180)
    fig.patch.set_facecolor(BG)

    panels = [
        (axes[0], metrics_50, "Threshold = 0.50"),
        (axes[1], metrics_55, "Threshold = 0.55 (Tuned Default)"),
    ]

    for ax, m, title in panels:
        ax.set_facecolor(BG)
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        row_totals = cm.sum(axis=1, keepdims=True)
        pct_of_row = cm / row_totals * 100.0
        pct_of_all = cm / cm.sum() * 100.0

        im = ax.imshow(pct_of_row, cmap=cmap, vmin=0, vmax=100)
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                ax.text(
                    j,
                    i,
                    f"{labels[i][j]}: {val:,}\n"
                    f"{pct_of_row[i, j]:.1f}% of class\n"
                    f"{pct_of_all[i, j]:.2f}% of total",
                    ha="center",
                    va="center",
                    color="#FFFFFF",
                    fontsize=9.6,
                    fontweight="bold",
                    linespacing=1.4,
                )

        # Subtle cell separators
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="#1E2028", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xticklabels(["Pred: Normal (0)", "Pred: Failure (1)"], fontsize=9.8, color=TEXT)
        ax.set_yticklabels(["Actual: Normal (0)", "Actual: Failure (1)"], fontsize=9.8, color=TEXT)
        for spine in ax.spines.values():
            spine.set_color(SPINE)
            spine.set_linewidth(1.0)

        ax.set_title(
            f"{title}\nP={m['precision']:.3f}   R={m['recall']:.3f}   F1={m['f1']:.3f}",
            fontsize=11.0,
            fontweight="bold",
            color=TEXT,
            pad=10,
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("% of Actual Class", color=MUTED, fontsize=9.5)
        cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED)
        cbar.outline.set_edgecolor(SPINE)

    fig.suptitle(
        "Confusion Matrices on Held-Out Test Set (n = 2,000)",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_feature_importance(pipeline, output_path: Path) -> list[tuple[str, float]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    names = [_clean_feature_name(n) for n in preprocessor.get_feature_names_out()]
    importances = model.feature_importances_

    order = np.argsort(importances)
    sorted_names = [names[i] for i in order]
    sorted_vals = [float(importances[i]) for i in order]

    # Teal (#2DD4BF) -> Sky (#38BDF8) gradient along sorted importance
    grad_cmap = mcolors.LinearSegmentedColormap.from_list("teal_sky", [TEAL, SKY])
    norm_vals = np.linspace(0.0, 1.0, len(sorted_vals))
    bar_colors = [grad_cmap(v) for v in norm_vals]

    is_derived = [n in features.DERIVED_NUMERIC_FEATURES for n in sorted_names]
    display_labels = [
        f"★ {n}" if drv else n for n, drv in zip(sorted_names, is_derived)
    ]
    edge_colors = ["#F3F4F6" if drv else BG for drv in is_derived]
    edge_widths = [1.1 if drv else 0.0 for drv in is_derived]

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=180)
    style_axes(ax, grid_axis="x")

    bars = ax.barh(
        display_labels,
        sorted_vals,
        color=bar_colors,
        edgecolor=edge_colors,
        linewidth=edge_widths,
        height=0.68,
    )
    ax.set_xlim(0, max(sorted_vals) * 1.20)

    # Color y-tick labels to highlight derived physics features
    for tick_label, drv in zip(ax.get_yticklabels(), is_derived):
        tick_label.set_color(TEAL if drv else TEXT)
        if drv:
            tick_label.set_fontweight("bold")

    for bar, val, drv in zip(bars, sorted_vals, is_derived):
        ax.text(
            val + max(sorted_vals) * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=9.2,
            color=TEAL if drv else TEXT,
            fontweight="bold" if drv else "normal",
        )

    legend_handles = [
        Patch(facecolor=TEAL, edgecolor="#F3F4F6", linewidth=1.1, label="★ Derived physics feature"),
        Patch(facecolor=SKY, edgecolor="none", label="Raw sensor / encoded feature"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=9.1, borderpad=0.6)
    ax.set_xlabel("Gini Feature Importance (Mean Decrease in Impurity)", fontsize=10.8, labelpad=8)
    ax.set_title("Random Forest Feature Importances", fontsize=13.5, fontweight="bold", pad=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    return list(reversed(list(zip(sorted_names, sorted_vals))))


def plot_calibration_curve(
    y_test: pd.Series, y_proba: np.ndarray, output_path: Path
) -> None:
    prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=10, strategy="uniform")

    bin_edges = np.linspace(0.0, 1.0, 11)
    bin_counts, _ = np.histogram(y_proba, bins=bin_edges)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8.6, 5.9), dpi=180, gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    style_axes(ax1)
    style_axes(ax2, grid_axis="y")

    ax1.plot([0, 1], [0, 1], color=BASELINE, linestyle="--", linewidth=1.4, label="Perfect calibration")
    ax1.plot(
        prob_pred,
        prob_true,
        marker="o",
        markersize=7.5,
        markerfacecolor=AMBER,
        markeredgecolor=BG,
        markeredgewidth=1.2,
        linewidth=2.3,
        color=AMBER,
        label="Phase 2 RF (10 bins)",
    )
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_ylabel("Actual Failure Fraction", fontsize=10.8, labelpad=8)
    ax1.set_title("Calibration (Reliability) Curve", fontsize=13.5, fontweight="bold", pad=12, color=TEXT)
    ax1.legend(loc="upper left", frameon=True, fontsize=9.3, borderpad=0.65)

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    ax2.bar(
        bin_centers,
        bin_counts,
        width=0.082,
        color=AMBER,
        alpha=0.55,
        edgecolor=AMBER,
        linewidth=0.8,
    )
    ax2.set_yscale("log")
    ax2.set_xlabel("Mean Predicted Failure Probability", fontsize=10.8, labelpad=8)
    ax2.set_ylabel("Count (log)", fontsize=9.8, labelpad=6)
    ax2.set_xlim(-0.02, 1.02)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def inspect_false_negatives(
    df_test_full: pd.DataFrame, y_test: pd.Series, y_proba: np.ndarray, threshold: float = 0.55
) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    fn_mask = (y_test.to_numpy() == 1) & (y_pred == 0)

    fn_df = add_physics_features(df_test_full.loc[fn_mask].copy())
    fn_df["failure_probability"] = np.round(y_proba[fn_mask], 4)

    mode_counts = {mode: int(fn_df[mode].sum()) for mode in FAILURE_MODES}
    mode_sum = fn_df[FAILURE_MODES].sum(axis=1)
    no_mode = int((mode_sum == 0).sum())
    multi_mode = int((mode_sum > 1).sum())

    rows = []
    for _, r in fn_df.sort_values("failure_probability", ascending=False).iterrows():
        active_modes = [m for m in FAILURE_MODES if int(r[m]) == 1]
        rows.append(
            {
                "UDI": int(r["UDI"]),
                "Product ID": str(r["Product ID"]),
                "Type": str(r["Type"]),
                "failure_probability": float(r["failure_probability"]),
                "active_modes": active_modes if active_modes else ["None"],
                "air_temp_k": float(r["Air temperature [K]"]),
                "process_temp_k": float(r["Process temperature [K]"]),
                "temp_diff": round(float(r["temp_diff"]), 2),
                "rotational_speed_rpm": int(r["Rotational speed [rpm]"]),
                "torque_nm": float(r["Torque [Nm]"]),
                "tool_wear_min": int(r["Tool wear [min]"]),
                "power_W": round(float(r["power_W"]), 1),
                "wear_x_torque": round(float(r["wear_x_torque"]), 1),
            }
        )

    return {
        "threshold": threshold,
        "total_fn": int(fn_mask.sum()),
        "total_actual_positives": int((y_test == 1).sum()),
        "failure_mode_counts": mode_counts,
        "no_mode_flag_count": no_mode,
        "multiple_modes_count": multi_mode,
        "rows": rows,
    }


def main() -> None:
    apply_dark_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load raw CSV keeping failure modes & IDs ONLY for post-hoc FN inspection
    df_full = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    X = df_full[RAW_FEATURES].copy()
    y = df_full[TARGET_COL].astype(int).copy()

    # Exact same stratified 80/20 split as train.py
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df_full.index,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    del X_train, y_train, idx_train

    df_test_full = df_full.loc[idx_test].reset_index(drop=True)
    y_test_reset = y_test.reset_index(drop=True)
    X_test_reset = X_test.reset_index(drop=True)

    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    model_name = metadata["winner"]

    y_proba = pipeline.predict_proba(X_test_reset)[:, 1]
    pr_auc = float(average_precision_score(y_test_reset, y_proba))
    roc_auc = float(roc_auc_score(y_test_reset, y_proba))
    baseline_rate = float(y_test_reset.mean())
    pos_count = int((y_test_reset == 1).sum())
    neg_count = int((y_test_reset == 0).sum())
    imbalance_ratio = neg_count / pos_count

    metrics_by_threshold = {
        f"{t:.2f}": compute_metrics(y_test_reset, y_proba, t, pr_auc, roc_auc)
        for t in EVAL_THRESHOLDS
    }

    # 2. Generate all 6 pure-black charts
    plot_pr_curve(
        y_test_reset,
        y_proba,
        metrics_by_threshold["0.50"],
        metrics_by_threshold["0.55"],
        baseline_rate,
        PLOTS_DIR / "pr_curve.png",
    )
    plot_roc_curve(
        y_test_reset,
        y_proba,
        roc_auc,
        imbalance_ratio,
        PLOTS_DIR / "roc_curve.png",
    )
    plot_threshold_tuning(
        y_test_reset,
        y_proba,
        PLOTS_DIR / "threshold_tuning.png",
    )
    plot_confusion_matrices(
        metrics_by_threshold["0.50"],
        metrics_by_threshold["0.55"],
        PLOTS_DIR / "confusion_matrices.png",
    )
    ranked_importances = plot_feature_importance(
        pipeline,
        PLOTS_DIR / "feature_importance.png",
    )
    plot_calibration_curve(
        y_test_reset,
        y_proba,
        PLOTS_DIR / "calibration_curve.png",
    )

    # 3. False negative inspection at threshold = 0.55 (post-hoc only!)
    fn_report = inspect_false_negatives(df_test_full, y_test_reset, y_proba, threshold=0.55)

    # 4. Save evaluation_summary.json
    summary = {
        "model_name": model_name,
        "test_rows": int(len(y_test_reset)),
        "test_positives": pos_count,
        "test_negatives": neg_count,
        "test_positive_rate": round(baseline_rate, 6),
        "imbalance_ratio": round(imbalance_ratio, 2),
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "metrics_by_threshold": metrics_by_threshold,
        "feature_importances": [
            {"feature": name, "importance": round(val, 6)} for name, val in ranked_importances
        ],
        "false_negatives_at_0_55": fn_report,
        "plots": [
            "models/plots/pr_curve.png",
            "models/plots/roc_curve.png",
            "models/plots/threshold_tuning.png",
            "models/plots/confusion_matrices.png",
            "models/plots/feature_importance.png",
            "models/plots/calibration_curve.png",
        ],
        "dropped_columns_during_training": DROP_COLS,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # 5. Terminal summary
    print("=" * 98)
    print(f"Phase 2 Evaluation Summary — {model_name} (Pure-Black Theme)")
    print("=" * 98)
    print(
        f"Test set: {len(y_test_reset):,} rows ({neg_count:,} neg / {pos_count:,} pos, "
        f"pos rate = {baseline_rate:.4f}, imbalance = {imbalance_ratio:.1f}:1)"
    )
    print(f"Ranking metrics -> PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")
    print("-" * 98)
    print(
        f"{'Thresh':>6} {'PR-AUC':>8} {'ROC-AUC':>8} {'Prec':>8} {'Recall':>8} "
        f"{'Spec':>8} {'F1':>8}  {'TN':>5} {'FP':>4} {'FN':>4} {'TP':>4}"
    )
    print("-" * 98)
    for key, m in metrics_by_threshold.items():
        print(
            f"{key:>6} {m['pr_auc']:>8.4f} {m['roc_auc']:>8.4f} {m['precision']:>8.4f} "
            f"{m['recall']:>8.4f} {m['specificity']:>8.4f} {m['f1']:>8.4f}  "
            f"{m['tn']:>5} {m['fp']:>4} {m['fn']:>4} {m['tp']:>4}"
        )
    print("=" * 98)
    print(f"\nSaved evaluation JSON : {SUMMARY_PATH}")
    print(f"Saved 6 dark charts   : {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
