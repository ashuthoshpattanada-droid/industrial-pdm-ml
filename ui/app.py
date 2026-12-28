"""Sleek pure-black Streamlit dashboard for AI4I 2020 predictive maintenance.

Strictly decoupled from ML code: communicates only with FastAPI (/health,
/metadata, /predict) and reads models/evaluation_summary.json + models/plots/*.png.

Run:
    .venv/bin/streamlit run ui/app.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"
EVAL_SUMMARY_PATH = MODELS_DIR / "evaluation_summary.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"

# Real AI4I 2020 preset telemetry rows
PRESETS: dict[str, dict[str, Any]] = {
    "Normal": {
        "type": "M",
        "air_temp_k": 298.1,
        "process_temp_k": 308.6,
        "rotational_speed_rpm": 1551,
        "torque_nm": 42.8,
        "tool_wear_min": 0,
    },
    "Heat Risk": {
        "type": "M",
        "air_temp_k": 300.8,
        "process_temp_k": 309.4,
        "rotational_speed_rpm": 1342,
        "torque_nm": 62.4,
        "tool_wear_min": 113,
    },
    "Power Risk": {
        "type": "L",
        "air_temp_k": 298.9,
        "process_temp_k": 309.1,
        "rotational_speed_rpm": 2861,
        "torque_nm": 4.6,
        "tool_wear_min": 143,
    },
    "Overstrain": {
        "type": "L",
        "air_temp_k": 298.9,
        "process_temp_k": 309.0,
        "rotational_speed_rpm": 1410,
        "torque_nm": 65.7,
        "tool_wear_min": 191,
    },
}

PLOT_SPECS = [
    (
        "pr_curve.png",
        "Precision–Recall Curve",
        "Primary metric under 28.4:1 imbalance; cyan curve holds >0.93 precision through ~0.82 recall.",
    ),
    (
        "roc_curve.png",
        "ROC Curve",
        "TPR vs. FPR shown for completeness; ROC-AUC can look optimistic compared to PR-AUC.",
    ),
    (
        "threshold_tuning.png",
        "Threshold Tuning Curve",
        "Precision, Recall, and F1-score from 0.05 to 0.95 with vertical markers at 0.50 and 0.55.",
    ),
    (
        "confusion_matrices.png",
        "Confusion Matrices (0.50 vs. 0.55)",
        "Raw counts and class/total percentages across the 2,000-row held-out test set.",
    ),
    (
        "feature_importance.png",
        "Feature Importances",
        "Starred derived physics features contribute 38.0% of total Random Forest importance.",
    ),
    (
        "calibration_curve.png",
        "Calibration (Reliability) Curve",
        "Predicted failure probabilities vs. observed failure fractions with log-scale bin counts.",
    ),
]

OSF_LIMITS = {"L": 11000.0, "M": 12000.0, "H": 13000.0}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --bg: #000000;
    --surface: #0B0B0F;
    --border: #1E2028;
    --border-hover: #334155;
    --text: #F3F4F6;
    --muted: #8B949E;
    --sky: #38BDF8;
    --emerald: #10B981;
    --crimson: #F43F5E;
    --amber: #F59E0B;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.stApp {
    background-color: var(--bg);
}

/* Header styling */
.hero-header {
    padding: 0.25rem 0 1rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.25rem;
}
.hero-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--text);
    margin: 0;
}
.hero-subtitle {
    font-family: 'Inter', sans-serif;
    font-size: 0.9rem;
    color: var(--muted);
    margin-top: 0.3rem;
}

/* Refined sidebar */
section[data-testid="stSidebar"] {
    background-color: #050608;
    border-right: 1px solid var(--border);
}

/* Sleek KPI cards */
.kpi-card {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.05rem 1.15rem;
    transition: border-color 0.2s ease;
    height: 100%;
}
.kpi-card:hover {
    border-color: var(--border-hover);
}
.kpi-label {
    font-family: 'Inter', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    margin-bottom: 0.45rem;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1.15;
}
.kpi-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 0.35rem;
}
.kpi-accent-cyan { color: #00E5FF; }
.kpi-accent-violet { color: #A78BFA; }
.kpi-accent-emerald { color: #10B981; }
.kpi-accent-amber { color: #F59E0B; }

/* Section titles */
.section-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--text);
    margin: 1.5rem 0 0.75rem 0;
}

/* Plot gallery cards */
.plot-title {
    font-family: 'Inter', sans-serif;
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 0.3rem;
}
.plot-caption {
    font-family: 'Inter', sans-serif;
    font-size: 0.8rem;
    color: var(--muted);
    margin-top: 0.35rem;
    margin-bottom: 1.1rem;
}

/* Understated glowing status card */
.status-card {
    background-color: var(--surface);
    border-radius: 12px;
    padding: 1.15rem 1.35rem;
    margin: 0.5rem 0 1.15rem 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    transition: border-color 0.2s ease;
}
.status-card-normal {
    border: 1px solid rgba(16, 185, 129, 0.45);
    box-shadow: 0 0 22px rgba(16, 185, 129, 0.10);
}
.status-card-alert {
    border: 1px solid rgba(244, 63, 94, 0.55);
    box-shadow: 0 0 24px rgba(244, 63, 94, 0.14);
}
.status-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
}
.badge-normal {
    color: #10B981;
    background-color: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.4);
    box-shadow: 0 0 12px rgba(16, 185, 129, 0.18);
}
.badge-alert {
    color: #F43F5E;
    background-color: rgba(244, 63, 94, 0.14);
    border: 1px solid rgba(244, 63, 94, 0.45);
    box-shadow: 0 0 14px rgba(244, 63, 94, 0.24);
}
.status-headline {
    font-family: 'Inter', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text);
    margin-top: 0.45rem;
}
.status-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    color: var(--muted);
    margin-top: 0.2rem;
}
.status-prob {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.15rem;
    font-weight: 700;
    line-height: 1;
}

/* API pill */
.api-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    padding: 0.28rem 0.6rem;
    border-radius: 8px;
    border: 1px solid var(--border);
    background-color: var(--surface);
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 0.75rem;
}

/* Tabs polish */
button[data-baseweb="tab"] {
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.92rem !important;
}

/* Monospace dataframe/code tweaks */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}
div[data-testid="stExpander"] {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
}
div[data-testid="stExpander"]:hover {
    border-color: var(--border-hover);
}
</style>
"""


def load_eval_summary() -> dict | None:
    if not EVAL_SUMMARY_PATH.is_file():
        return None
    return json.loads(EVAL_SUMMARY_PATH.read_text(encoding="utf-8"))


@st.cache_data(ttl=15, show_spinner=False)
def fetch_api_metadata(api_url: str) -> dict | None:
    try:
        r = requests.get(f"{api_url}/metadata", timeout=2.5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


def check_api_health(api_url: str) -> dict | None:
    try:
        r = requests.get(f"{api_url}/health", timeout=2.0)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


def kpi_card(label: str, value: str, sub: str, accent_class: str = "") -> str:
    cls = f"kpi-value {accent_class}".strip()
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="{cls}">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def render_diagnostics_tab(summary: dict | None, api_meta: dict | None) -> None:
    if summary is None:
        st.warning(
            f"`{EVAL_SUMMARY_PATH.name}` not found. Run `.venv/bin/python evaluate.py` first."
        )
        return

    m50 = summary["metrics_by_threshold"]["0.50"]
    m55 = summary["metrics_by_threshold"]["0.55"]
    m57 = summary["metrics_by_threshold"]["0.57"]

    if api_meta and "cv" in api_meta:
        cv_mean = float(api_meta["cv"]["winner_mean_pr_auc"])
        cv_std = float(api_meta["cv"]["winner_std_pr_auc"])
        cv_display = f"{cv_mean:.4f} ± {cv_std:.4f}"
        phase1 = api_meta.get("phase1_baseline", {})
        p1_pr_auc = float(phase1.get("pr_auc", 0.8085))
        p1_fp = int(phase1.get("confusion_matrix", {}).get("fp", 51))
        p1_fn = int(phase1.get("confusion_matrix", {}).get("fn", 12))
        p1_tp = int(phase1.get("confusion_matrix", {}).get("tp", 56))
        p1_prec = float(phase1.get("precision", 0.5234))
        p1_rec = float(phase1.get("recall", 0.8235))
        p1_f1 = float(phase1.get("f1", 0.6400))
    else:
        cv_display = "0.8877 ± 0.0258"
        p1_pr_auc, p1_fp, p1_fn, p1_tp = 0.8085, 51, 12, 56
        p1_prec, p1_rec, p1_f1 = 0.5234, 0.8235, 0.6400

    # Top row: 4 sleek KPI cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            kpi_card(
                "Test PR-AUC",
                f"{summary['pr_auc']:.4f}",
                f"+{summary['pr_auc'] - p1_pr_auc:.4f} vs Phase 1",
                "kpi-accent-cyan",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            kpi_card(
                "5-Fold CV PR-AUC",
                cv_display,
                "StratifiedKFold · X_train",
                "kpi-accent-violet",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card(
                "Precision @ 0.50",
                f"{m50['precision']:.4f}",
                f"Recall {m50['recall']:.4f} · F1 {m50['f1']:.4f}",
                "kpi-accent-emerald",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            kpi_card(
                "False Positives",
                f"{p1_fp} → {m50['fp']}",
                f"-{(p1_fp - m50['fp']) / p1_fp * 100:.0f}% false alarms",
                "kpi-accent-amber",
            ),
            unsafe_allow_html=True,
        )

    # Phase 1 vs Phase 2 comparison table + evaluation summary
    st.markdown(
        '<div class="section-title">Phase 1 vs. Phase 2 — Held-Out Test Set (n = 2,000)</div>',
        unsafe_allow_html=True,
    )
    comparison_rows = [
        {
            "Configuration": "Phase 1 · XGBClassifier (raw baseline)",
            "Threshold": "0.50",
            "PR-AUC": round(p1_pr_auc, 4),
            "ROC-AUC": "—",
            "Precision": round(p1_prec, 4),
            "Recall": round(p1_rec, 4),
            "F1-Score": round(p1_f1, 4),
            "FP": p1_fp,
            "FN": p1_fn,
            "TP": p1_tp,
        },
        {
            "Configuration": f"Phase 2 · {summary['model_name']}",
            "Threshold": "0.50",
            "PR-AUC": round(m50["pr_auc"], 4),
            "ROC-AUC": round(m50["roc_auc"], 4),
            "Precision": round(m50["precision"], 4),
            "Recall": round(m50["recall"], 4),
            "F1-Score": round(m50["f1"], 4),
            "FP": m50["fp"],
            "FN": m50["fn"],
            "TP": m50["tp"],
        },
        {
            "Configuration": f"Phase 2 · {summary['model_name']} (default max-F1)",
            "Threshold": "0.55",
            "PR-AUC": round(m55["pr_auc"], 4),
            "ROC-AUC": round(m55["roc_auc"], 4),
            "Precision": round(m55["precision"], 4),
            "Recall": round(m55["recall"], 4),
            "F1-Score": round(m55["f1"], 4),
            "FP": m55["fp"],
            "FN": m55["fn"],
            "TP": m55["tp"],
        },
        {
            "Configuration": f"Phase 2 · {summary['model_name']} (Recall ≥ 0.80)",
            "Threshold": "0.57",
            "PR-AUC": round(m57["pr_auc"], 4),
            "ROC-AUC": round(m57["roc_auc"], 4),
            "Precision": round(m57["precision"], 4),
            "Recall": round(m57["recall"], 4),
            "F1-Score": round(m57["f1"], 4),
            "FP": m57["fp"],
            "FN": m57["fn"],
            "TP": m57["tp"],
        },
    ]
    st.dataframe(
        pd.DataFrame(comparison_rows),
        use_container_width=True,
        hide_index=True,
    )

    # 6 pure-black diagnostic PNGs in a neat 2-column grid
    st.markdown(
        '<div class="section-title">Diagnostic Curves & Visualizations</div>',
        unsafe_allow_html=True,
    )
    for idx in range(0, len(PLOT_SPECS), 2):
        left_col, right_col = st.columns(2, gap="medium")
        for col, (filename, title, caption) in zip(
            (left_col, right_col), PLOT_SPECS[idx : idx + 2]
        ):
            plot_path = PLOTS_DIR / filename
            with col:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="plot-title">{title}</div>',
                        unsafe_allow_html=True,
                    )
                    if plot_path.is_file():
                        st.image(str(plot_path), use_container_width=True)
                    else:
                        st.warning(f"Missing chart: `{plot_path}`")
                    st.markdown(
                        f'<div class="plot-caption">{caption}</div>',
                        unsafe_allow_html=True,
                    )

    # Expandable False Negative failure-mode breakdown
    fn_info = summary["false_negatives_at_0_55"]
    with st.expander(
        f"False Negative Breakdown @ threshold = {fn_info['threshold']:.2f} "
        f"({fn_info['total_fn']} missed out of {fn_info['total_actual_positives']} actual failures)"
    ):
        counts_rows = [
            {"Failure Mode": mode, "Missed Count": cnt}
            for mode, cnt in fn_info["failure_mode_counts"].items()
        ]
        counts_rows.append(
            {
                "Failure Mode": "No mode flag set",
                "Missed Count": fn_info["no_mode_flag_count"],
            }
        )
        counts_rows.append(
            {
                "Failure Mode": "Multiple modes",
                "Missed Count": fn_info["multiple_modes_count"],
            }
        )
        c_left, c_right = st.columns([1, 2.2])
        with c_left:
            st.dataframe(
                pd.DataFrame(counts_rows),
                use_container_width=True,
                hide_index=True,
            )
        with c_right:
            if fn_info["rows"]:
                fn_df = pd.DataFrame(fn_info["rows"]).copy()
                fn_df["active_modes"] = fn_df["active_modes"].apply(
                    lambda ms: ", ".join(ms)
                )
                st.dataframe(
                    fn_df[
                        [
                            "UDI",
                            "Product ID",
                            "Type",
                            "failure_probability",
                            "active_modes",
                            "temp_diff",
                            "power_W",
                            "wear_x_torque",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )


def build_risk_gauge(probability: float, threshold: float) -> go.Figure:
    """Dark-themed radial risk gauge with emerald/amber/crimson arc and white threshold marker."""
    prob_pct = probability * 100.0
    thresh_pct = threshold * 100.0
    bar_color = "#F43F5E" if probability >= threshold else "#10B981"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={
                "suffix": "%",
                "valueformat": ".1f",
                "font": {"family": "JetBrains Mono, monospace", "size": 42, "color": "#F3F4F6"},
            },
            title={
                "text": f"Failure Risk Score  ·  Threshold {threshold:.2f}",
                "font": {"family": "Inter, sans-serif", "size": 14, "color": "#8B949E"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#374151",
                    "tickfont": {"family": "JetBrains Mono, monospace", "size": 11, "color": "#8B949E"},
                },
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#0B0B0F",
                "borderwidth": 1,
                "bordercolor": "#1E2028",
                "steps": [
                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.28)"},
                    {"range": [35, 65], "color": "rgba(245, 158, 11, 0.28)"},
                    {"range": [65, 100], "color": "rgba(244, 63, 94, 0.30)"},
                ],
                "threshold": {
                    "line": {"color": "#FFFFFF", "width": 3.5},
                    "thickness": 0.85,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        font={"family": "Inter, sans-serif", "color": "#F3F4F6"},
        margin={"t": 55, "b": 20, "l": 28, "r": 28},
        height=310,
    )
    return fig


def build_physics_chart(
    temp_diff: float, power_w: float, wear_x_torque: float, product_type: str
) -> go.Figure:
    """Compare derived physics features against AI4I 2020 safe operating limits."""
    osf_limit = OSF_LIMITS.get(product_type, 11000.0)
    # Express each metric as % of its upper stress limit (temp_diff inverted: lower ΔT = higher heat risk)
    heat_stress_pct = min(max((8.6 / max(temp_diff, 0.1)) * 100.0, 0.0), 140.0)
    # Power stress: deviation outside safe 3500–9000 W band (or % of 9000 W upper limit when normal)
    if power_w < 3500.0:
        power_stress_pct = min(max((3500.0 / max(power_w, 1.0)) * 100.0, 0.0), 140.0)
        power_note = f"{power_w:,.0f} W  (below 3,500 W floor)"
    else:
        power_stress_pct = min(max((power_w / 9000.0) * 100.0, 0.0), 140.0)
        power_note = f"{power_w:,.0f} W  (safe: 3,500–9,000 W)"
    strain_stress_pct = min(max((wear_x_torque / osf_limit) * 100.0, 0.0), 140.0)

    labels = ["wear_x_torque (min·Nm)", "power_W (W)", "temp_diff (K)"]
    values = [strain_stress_pct, power_stress_pct, heat_stress_pct]
    colors = ["#F59E0B", "#A78BFA", "#00E5FF"]
    annotations = [
        f"{wear_x_torque:,.0f} min·Nm  (limit: {osf_limit:,.0f})",
        power_note,
        f"{temp_diff:.2f} K  (safe: ≥ 8.6 K)",
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker={
                "color": colors,
                "line": {"color": "#000000", "width": 0.6},
            },
            text=[f"{v:.0f}%" for v in values],
            textposition="inside",
            insidetextanchor="end",
            textfont={"family": "JetBrains Mono, monospace", "size": 12, "color": "#000000"},
            hovertemplate="<b>%{y}</b><br>Stress index: %{x:.1f}%<extra></extra>",
        )
    )

    # Safe operating boundary line at 100%
    fig.add_vline(
        x=100,
        line_width=1.8,
        line_dash="dash",
        line_color="#E5E7EB",
        annotation_text="Safe limit (100%)",
        annotation_position="top",
        annotation_font={"family": "JetBrains Mono, monospace", "size": 10.5, "color": "#E5E7EB"},
    )

    # Clean readout labels beside each bar
    for y_label, val, note, col in zip(labels, values, annotations, colors):
        fig.add_annotation(
            x=min(val + 3, 103),
            y=y_label,
            text=note,
            showarrow=False,
            xanchor="left",
            yshift=-21,
            font={"family": "JetBrains Mono, monospace", "size": 10.2, "color": col},
        )

    fig.update_layout(
        title={
            "text": "Derived Physics vs. Safe Operating Limits",
            "font": {"family": "Inter, sans-serif", "size": 14, "color": "#E5E7EB"},
            "x": 0.0,
        },
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        font={"family": "Inter, sans-serif", "color": "#F3F4F6"},
        xaxis={
            "title": "% of Operating Stress Limit",
            "range": [0, 148],
            "gridcolor": "#1A1D24",
            "zerolinecolor": "#252936",
            "tickfont": {"family": "JetBrains Mono, monospace", "size": 10.5, "color": "#8B949E"},
        },
        yaxis={
            "gridcolor": "#1A1D24",
            "tickfont": {"family": "JetBrains Mono, monospace", "size": 11.2, "color": "#E5E7EB"},
        },
        margin={"t": 55, "b": 42, "l": 18, "r": 18},
        height=310,
        showlegend=False,
    )
    return fig


def _init_sensor_state() -> None:
    defaults = PRESETS["Normal"]
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "active_preset" not in st.session_state:
        st.session_state["active_preset"] = "Normal"


def _apply_preset(name: str) -> None:
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


def render_prediction_tab(api_url: str, default_threshold: float, health: dict | None) -> None:
    _init_sensor_state()

    with st.sidebar:
        st.markdown(
            '<div style="font-family: Inter, sans-serif; font-size: 0.72rem; '
            'font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; '
            'color: #8B949E; margin-bottom: 0.4rem;">Telemetry Input</div>',
            unsafe_allow_html=True,
        )

        if health:
            st.markdown(
                f'<div class="api-pill">'
                f'<span style="color:#10B981;">●</span>'
                f'<span style="color:#F3F4F6;">API Online</span>'
                f'<span style="color:#8B949E;">· {health.get("default_threshold", default_threshold):.2f}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="api-pill">'
                '<span style="color:#F43F5E;">●</span>'
                '<span style="color:#F3F4F6;">API Offline</span>'
                '</div>',
                unsafe_allow_html=True,
            )

        selected_preset = st.pills(
            "Presets",
            options=list(PRESETS.keys()),
            default=st.session_state["active_preset"],
            selection_mode="single",
            key="preset_selector",
        )
        if selected_preset and selected_preset != st.session_state["active_preset"]:
            st.session_state["active_preset"] = selected_preset
            _apply_preset(selected_preset)
            st.rerun()

        st.divider()

        product_type = st.selectbox(
            "Product Type",
            options=["L", "M", "H"],
            key="type",
        )
        air_temp_k = st.number_input(
            "Air temperature [K]",
            step=0.1,
            format="%.1f",
            key="air_temp_k",
        )
        process_temp_k = st.number_input(
            "Process temperature [K]",
            step=0.1,
            format="%.1f",
            key="process_temp_k",
        )
        rotational_speed_rpm = st.number_input(
            "Rotational speed [rpm]",
            min_value=1,
            step=10,
            key="rotational_speed_rpm",
        )
        torque_nm = st.number_input(
            "Torque [Nm]",
            min_value=0.0,
            step=0.5,
            format="%.1f",
            key="torque_nm",
        )
        tool_wear_min = st.number_input(
            "Tool wear [min]",
            min_value=0,
            step=5,
            key="tool_wear_min",
        )

        st.divider()
        threshold = st.slider(
            "Decision Threshold",
            min_value=0.05,
            max_value=0.95,
            value=default_threshold,
            step=0.01,
            help="Defaults to the OOF-tuned threshold served by FastAPI GET /metadata.",
        )
        run_pred = st.button("Predict Failure Risk", type="primary", use_container_width=True)

    # Derived physics readouts for current sensor state
    temp_diff = float(process_temp_k) - float(air_temp_k)
    power_w = float(torque_nm) * float(rotational_speed_rpm) * (2.0 * math.pi / 60.0)
    wear_x_torque = float(tool_wear_min) * float(torque_nm)

    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(
            kpi_card("Temp Diff", f"{temp_diff:.2f} K", "Safe floor: ≥ 8.60 K", "kpi-accent-cyan"),
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            kpi_card("Mechanical Power", f"{power_w:,.0f} W", "Safe band: 3,500–9,000 W", "kpi-accent-violet"),
            unsafe_allow_html=True,
        )
    with p3:
        osf_lim = OSF_LIMITS.get(product_type, 11000.0)
        st.markdown(
            kpi_card("Wear × Torque", f"{wear_x_torque:,.0f}", f"Type {product_type} limit: {osf_lim:,.0f} min·Nm", "kpi-accent-amber"),
            unsafe_allow_html=True,
        )

    payload = {
        "type": product_type,
        "air_temp_k": float(air_temp_k),
        "process_temp_k": float(process_temp_k),
        "rotational_speed_rpm": float(rotational_speed_rpm),
        "torque_nm": float(torque_nm),
        "tool_wear_min": float(tool_wear_min),
        "threshold": float(threshold),
    }

    # Call /predict automatically when API is reachable or when button is clicked
    result = None
    if run_pred or health is not None:
        try:
            resp = requests.post(f"{api_url}/predict", json=payload, timeout=4.0)
            resp.raise_for_status()
            result = resp.json()
            st.session_state["last_prediction"] = result
        except requests.RequestException as exc:
            st.error(f"Could not reach FastAPI server at `{api_url}`: {exc}")
            st.info("Start it with: `.venv/bin/uvicorn api.main:app --reload`")
            return
    else:
        st.info(
            "FastAPI backend is offline. Start it with `.venv/bin/uvicorn api.main:app --reload` "
            "to enable live predictions."
        )

    if result:
        prob = float(result["failure_probability"])
        thresh_used = float(result["threshold_used"])
        is_alert = int(result["prediction"]) == 1

        card_cls = "status-card-alert" if is_alert else "status-card-normal"
        badge_cls = "badge-alert" if is_alert else "badge-normal"
        badge_text = "FAILURE ALERT" if is_alert else "NORMAL"
        prob_color = "#F43F5E" if is_alert else "#10B981"
        headline = (
            "Immediate inspection recommended"
            if is_alert
            else "Operating within normal parameters"
        )

        st.markdown(
            f'<div class="status-card {card_cls}">'
            f'<div>'
            f'<span class="status-badge {badge_cls}">{badge_text}</span>'
            f'<div class="status-headline">{headline}</div>'
            f'<div class="status-meta">'
            f'model: {result["model_name"]}  ·  threshold: {thresh_used:.2f}'
            f'</div>'
            f'</div>'
            f'<div class="status-prob" style="color:{prob_color};">{prob:.1%}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        g_col, b_col = st.columns(2, gap="medium")
        with g_col:
            with st.container(border=True):
                st.plotly_chart(
                    build_risk_gauge(prob, thresh_used),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
        with b_col:
            with st.container(border=True):
                st.plotly_chart(
                    build_physics_chart(temp_diff, power_w, wear_x_torque, product_type),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )


def main() -> None:
    st.set_page_config(
        page_title="Industrial PdM · AI4I 2020",
        page_icon=":material/precision_manufacturing:",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    api_url = DEFAULT_API_URL
    health = check_api_health(api_url)
    api_meta = fetch_api_metadata(api_url) if health else None
    default_threshold = float(api_meta["default_threshold"]) if api_meta else 0.55
    summary = load_eval_summary()

    st.markdown(
        '<div class="hero-header">'
        '<div class="hero-title">Industrial Predictive Maintenance</div>'
        '<div class="hero-subtitle">'
        'AI4I 2020 · Random Forest + Physics Feature Engineering · Decoupled FastAPI Inference'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    tab_diagnostics, tab_predict = st.tabs(
        [
            ":material/analytics: Model & Diagnostic Curves",
            ":material/sensors: Live Failure Prediction",
        ]
    )
    with tab_diagnostics:
        render_diagnostics_tab(summary, api_meta)
    with tab_predict:
        render_prediction_tab(api_url, default_threshold, health)


if __name__ == "__main__":
    main()
