"""Flashy pure-black Streamlit dashboard for AI4I 2020 predictive maintenance.

Strictly decoupled from ML code: talks only to FastAPI (/health, /metadata,
/predict) and reads models/evaluation_summary.json + models/plots/*.png.

Uses modern Streamlit (1.5x+) features: top navigation, native Google fonts via
config.toml, bordered metrics with sparklines, badges, pills, segmented control,
dialogs, toasts, fragments, horizontal containers and column_config progress bars.

Run:
    .venv/bin/streamlit run ui/app.py
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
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
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# ── Palette ──────────────────────────────────────────────────────────────────
CYAN, VIOLET, AMBER, EMERALD = "#00E5FF", "#A78BFA", "#F59E0B", "#10B981"
ROSE, CRIMSON, SKY, TEAL = "#FB7185", "#F43F5E", "#38BDF8", "#2DD4BF"
TEXT, MUTED, GRID, BORDER = "#F3F4F6", "#8B949E", "#1A1D24", "#1E2028"
MONO = "JetBrains Mono, monospace"
SANS = "Inter, sans-serif"

# Phase 1 baseline results (from train.py Phase 1 run, raw features, threshold 0.50)
PHASE1_MODELS = {
    "LogisticRegression": {"pr_auc": 0.3818, "fp": 339},
    "RandomForest (raw)": {"pr_auc": 0.7551, "fp": 18},
    "XGBClassifier (raw)": {"pr_auc": 0.8085, "fp": 51},
}

# Real AI4I 2020 telemetry rows used as presets
PRESETS: dict[str, dict[str, Any]] = {
    "Normal": {"type": "M", "air_temp_k": 298.1, "process_temp_k": 308.6,
               "rotational_speed_rpm": 1551, "torque_nm": 42.8, "tool_wear_min": 0},
    "Heat Risk": {"type": "M", "air_temp_k": 300.8, "process_temp_k": 309.4,
                  "rotational_speed_rpm": 1342, "torque_nm": 62.4, "tool_wear_min": 113},
    "Power Risk": {"type": "L", "air_temp_k": 298.9, "process_temp_k": 309.1,
                   "rotational_speed_rpm": 2861, "torque_nm": 4.6, "tool_wear_min": 143},
    "Overstrain": {"type": "L", "air_temp_k": 298.9, "process_temp_k": 309.0,
                   "rotational_speed_rpm": 1410, "torque_nm": 65.7, "tool_wear_min": 191},
}
PRESET_ICONS = {
    "Normal": ":material/check_circle:",
    "Heat Risk": ":material/local_fire_department:",
    "Power Risk": ":material/bolt:",
    "Overstrain": ":material/fitness_center:",
}
SENSOR_KEYS = list(PRESETS["Normal"].keys())
OSF_LIMITS = {"L": 11000.0, "M": 12000.0, "H": 13000.0}

PLOT_SPECS = [
    ("pr_curve.png", "Precision–Recall Curve", "Ranking",
     "Primary metric under 28.4:1 imbalance — holds >0.93 precision through ~0.82 recall."),
    ("roc_curve.png", "ROC Curve", "Ranking",
     "TPR vs. FPR for completeness; ROC-AUC looks optimistic next to PR-AUC."),
    ("threshold_tuning.png", "Threshold Tuning", "Thresholds",
     "Precision, Recall and F1 from 0.05 to 0.95 with markers at 0.50 and 0.55."),
    ("confusion_matrices.png", "Confusion Matrices", "Thresholds",
     "Counts and class/total percentages on the 2,000-row held-out test set."),
    ("feature_importance.png", "Feature Importances", "Model",
     "Starred physics features contribute 38.0% of total Random Forest importance."),
    ("calibration_curve.png", "Calibration Curve", "Model",
     "Predicted failure probability vs. observed failure fraction, with bin counts."),
]

CSS = f"""
<style>
:root {{
  --cyan:{CYAN}; --violet:{VIOLET}; --amber:{AMBER}; --emerald:{EMERALD};
  --crimson:{CRIMSON}; --border:{BORDER}; --muted:{MUTED}; --text:{TEXT};
}}
.block-container {{ padding-top: 4.2rem; max-width: 1400px; }}

/* Aurora hero */
.hero {{
  position: relative; overflow: hidden; border: 1px solid var(--border);
  border-radius: 18px; padding: 1.6rem 1.8rem 1.4rem; margin-bottom: .9rem;
  background: #05060A;
}}
.hero::before {{
  content: ""; position: absolute; inset: -60%;
  background:
    radial-gradient(35% 45% at 20% 30%, rgba(0,229,255,.22), transparent 70%),
    radial-gradient(30% 40% at 75% 25%, rgba(167,139,250,.22), transparent 70%),
    radial-gradient(35% 45% at 55% 85%, rgba(245,158,11,.14), transparent 70%);
  filter: blur(30px); animation: aurora 18s ease-in-out infinite alternate;
}}
.hero > * {{ position: relative; z-index: 1; }}
@keyframes aurora {{
  0% {{ transform: translate3d(0,0,0) rotate(0deg); }}
  50% {{ transform: translate3d(4%,-3%,0) rotate(8deg); }}
  100% {{ transform: translate3d(-4%,3%,0) rotate(-6deg); }}
}}
.hero-eyebrow {{
  font-family: 'JetBrains Mono', monospace; font-size: .72rem; letter-spacing: .18em;
  text-transform: uppercase; color: var(--muted);
}}
.hero-title {{
  font-family: 'Inter', sans-serif; font-weight: 800; font-size: 2.35rem;
  letter-spacing: -.035em; line-height: 1.1; margin: .35rem 0 .4rem;
  background: linear-gradient(90deg, #FFFFFF 0%, var(--cyan) 45%, var(--violet) 75%, var(--amber) 100%);
  background-size: 200% auto; -webkit-background-clip: text; background-clip: text;
  color: transparent; animation: shine 8s linear infinite;
}}
@keyframes shine {{ to {{ background-position: 200% center; }} }}
.hero-sub {{ color: #A1A8B3; font-size: .95rem; }}

/* Live API chip */
.chip {{
  display:inline-flex; align-items:center; gap:.5rem; padding:.32rem .75rem;
  border:1px solid var(--border); border-radius:999px; background:#0B0B0F;
  font-family:'JetBrains Mono', monospace; font-size:.75rem; color:var(--text);
}}
.dot {{ width:8px; height:8px; border-radius:50%; display:inline-block; }}
.dot-on {{ background:var(--emerald); box-shadow:0 0 0 0 rgba(16,185,129,.7); animation:pulse 1.8s infinite; }}
.dot-off {{ background:var(--crimson); box-shadow:0 0 10px rgba(244,63,94,.6); }}
@keyframes pulse {{
  0% {{ box-shadow:0 0 0 0 rgba(16,185,129,.65); }}
  70% {{ box-shadow:0 0 0 9px rgba(16,185,129,0); }}
  100% {{ box-shadow:0 0 0 0 rgba(16,185,129,0); }}
}}

/* Glow on bordered containers & metrics */
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stMetric"] {{
  transition: border-color .25s ease, box-shadow .25s ease, transform .25s ease;
}}
[data-testid="stVerticalBlockBorderWrapper"]:hover {{
  border-color: rgba(56,189,248,.45) !important;
  box-shadow: 0 0 0 1px rgba(56,189,248,.12), 0 10px 40px -12px rgba(56,189,248,.25);
}}
[data-testid="stMetric"]:hover {{
  border-color: rgba(0,229,255,.5) !important;
  box-shadow: 0 10px 40px -14px rgba(0,229,255,.35); transform: translateY(-2px);
}}
[data-testid="stMetricValue"] {{ font-family:'JetBrains Mono', monospace !important; }}
[data-testid="stMetricLabel"] p {{
  text-transform: uppercase; letter-spacing:.08em; font-size:.72rem !important;
  color: var(--muted) !important; font-weight:600;
}}

.section {{
  font-family:'Inter', sans-serif; font-weight:700; font-size:1.08rem;
  letter-spacing:-.01em; margin:.6rem 0 .1rem; color:var(--text);
}}
.section span {{ color: var(--muted); font-weight:500; font-size:.85rem; margin-left:.4rem; }}
.caption {{ color:var(--muted); font-size:.82rem; margin-top:.15rem; }}

/* Status card */
.status {{
  border-radius:16px; padding:1.2rem 1.4rem; background:#0B0B0F;
  display:flex; justify-content:space-between; align-items:center; gap:1rem; flex-wrap:wrap;
}}
.status-ok {{ border:1px solid rgba(16,185,129,.5); box-shadow:0 0 30px -6px rgba(16,185,129,.35); }}
.status-alert {{
  border:1px solid rgba(244,63,94,.6); animation: alertglow 1.6s ease-in-out infinite;
}}
@keyframes alertglow {{
  0%,100% {{ box-shadow:0 0 18px -6px rgba(244,63,94,.35); }}
  50% {{ box-shadow:0 0 42px -2px rgba(244,63,94,.6); }}
}}
.status-badge {{
  font-family:'JetBrains Mono', monospace; font-size:.75rem; font-weight:700; letter-spacing:.1em;
  padding:.28rem .7rem; border-radius:999px; display:inline-block;
}}
.b-ok {{ color:var(--emerald); background:rgba(16,185,129,.12); border:1px solid rgba(16,185,129,.4); }}
.b-alert {{ color:var(--crimson); background:rgba(244,63,94,.14); border:1px solid rgba(244,63,94,.5); }}
.status-head {{ font-weight:700; font-size:1.25rem; margin-top:.45rem; color:var(--text); }}
.status-meta {{ font-family:'JetBrains Mono', monospace; font-size:.8rem; color:var(--muted); margin-top:.2rem; }}
.status-prob {{ font-family:'JetBrains Mono', monospace; font-weight:800; font-size:2.6rem; line-height:1; }}

/* Top nav polish */
[data-testid="stTopNavLink"] p, [data-testid="stNavSectionHeader"] {{ font-weight:600; }}
</style>
"""


# ── Data / API helpers ───────────────────────────────────────────────────────
def load_eval_summary() -> dict | None:
    if not EVAL_SUMMARY_PATH.is_file():
        return None
    return json.loads(EVAL_SUMMARY_PATH.read_text(encoding="utf-8"))


@st.cache_data(ttl=15, show_spinner=False)
def fetch_metadata() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/metadata", timeout=2.5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


def fetch_health() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/health", timeout=2.0)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


def post_predict(payload: dict) -> dict:
    r = requests.post(f"{API_URL}/predict", json=payload, timeout=4.0)
    r.raise_for_status()
    return r.json()


def section(title: str, hint: str = "") -> None:
    hint_html = f"<span>{hint}</span>" if hint else ""
    st.html(f'<div class="section">{title}{hint_html}</div>')


def dark_layout(fig: go.Figure, height: int = 320, title: str | None = None) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="#000000", plot_bgcolor="#000000", height=height,
        font={"family": SANS, "color": TEXT},
        margin={"t": 50 if title else 20, "b": 30, "l": 10, "r": 10},
        title={"text": title, "font": {"family": SANS, "size": 14, "color": "#E5E7EB"}, "x": 0.01}
        if title else None,
        hoverlabel={"bgcolor": "#0B0B0F", "bordercolor": BORDER, "font": {"family": MONO, "color": TEXT}},
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=BORDER, tickfont={"family": MONO, "color": MUTED})
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=BORDER, tickfont={"family": MONO, "color": "#D1D5DB"})
    return fig


PLOTLY_CFG = {"displayModeBar": False}


# ── Header ───────────────────────────────────────────────────────────────────
@st.fragment(run_every="10s")
def api_chip() -> None:
    health = fetch_health()
    if health:
        st.html(
            f'<div class="chip"><span class="dot dot-on"></span>FastAPI online'
            f'<span style="color:{MUTED}">· {health["model_name"]} · t={health["default_threshold"]:.2f}'
            f' · {datetime.now():%H:%M:%S}</span></div>'
        )
    else:
        st.html(
            '<div class="chip"><span class="dot dot-off"></span>FastAPI offline'
            f'<span style="color:{MUTED}">· run uvicorn api.main:app --reload</span></div>'
        )


def render_hero() -> None:
    st.html(
        '<div class="hero">'
        '<div class="hero-eyebrow">AI4I 2020 · Predictive Maintenance · Phase 2</div>'
        '<div class="hero-title">Industrial Failure Intelligence</div>'
        '<div class="hero-sub">Random Forest + physics feature engineering, served through a '
        'decoupled FastAPI inference layer.</div>'
        "</div>"
    )
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.badge("PR-AUC 0.8622", icon=":material/insights:", color="blue")
        st.badge("CV 0.8877 ± 0.0258", icon=":material/repeat:", color="violet")
        st.badge("False alarms −92%", icon=":material/notifications_off:", color="green")
        st.badge("28.4 : 1 imbalance", icon=":material/balance:", color="orange")
        st.space("stretch")
        api_chip()


# ── Page 1: Overview ─────────────────────────────────────────────────────────
def page_overview() -> None:
    summary = load_eval_summary()
    meta = fetch_metadata()
    if summary is None:
        st.warning("`models/evaluation_summary.json` not found — run `.venv/bin/python evaluate.py`.",
                   icon=":material/warning:")
        return

    m50 = summary["metrics_by_threshold"]["0.50"]
    m55 = summary["metrics_by_threshold"]["0.55"]
    m57 = summary["metrics_by_threshold"]["0.57"]
    cv = (meta or {}).get("cv", {})
    cv_mean = float(cv.get("winner_mean_pr_auc", 0.887657))
    cv_std = float(cv.get("winner_std_pr_auc", 0.02581))
    cv_folds = cv.get("winner_fold_scores", [0.9287, 0.8545, 0.8667, 0.8977, 0.8907])
    p1 = (meta or {}).get("phase1_baseline", {})
    p1_pr_auc = float(p1.get("pr_auc", 0.8085))
    p1_cm = p1.get("confusion_matrix", {"fp": 51, "fn": 12, "tp": 56})

    # KPI metrics with sparklines
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Test PR-AUC", f"{summary['pr_auc']:.4f}", f"+{summary['pr_auc'] - p1_pr_auc:.4f} vs Phase 1",
        border=True, icon=":material/insights:",
        chart_data=[v["pr_auc"] for v in PHASE1_MODELS.values()] + [summary["pr_auc"]],
        chart_type="area", help="LogReg → RF(raw) → XGB(raw) → Phase 2 RF + physics",
    )
    c2.metric(
        "5-Fold CV PR-AUC", f"{cv_mean:.4f}", f"± {cv_std:.4f}", delta_color="off", delta_arrow="off",
        border=True, icon=":material/repeat:", chart_data=cv_folds, chart_type="bar",
        help="Per-fold StratifiedKFold scores on X_train",
    )
    c3.metric(
        "Precision @ 0.50", f"{m50['precision']:.4f}", f"Recall {m50['recall']:.4f}",
        delta_color="off", delta_arrow="off", border=True, icon=":material/target:",
        chart_data=[m50["precision"], m55["precision"], m57["precision"]], chart_type="line",
        help="Precision at thresholds 0.50 → 0.55 → 0.57",
    )
    c4.metric(
        "False Positives", f"{m50['fp']}", f"{m50['fp'] - int(p1_cm['fp'])} vs Phase 1",
        delta_color="inverse", border=True, icon=":material/notifications_off:",
        chart_data=[v["fp"] for v in PHASE1_MODELS.values()] + [m50["fp"]], chart_type="bar",
        help="False alarms on 1,932 normal test rows",
    )

    st.space("small")
    left, right = st.columns([1.55, 1], gap="medium")
    with left:
        with st.container(border=True):
            names = list(PHASE1_MODELS) + ["Phase 2 · RF + physics"]
            vals = [v["pr_auc"] for v in PHASE1_MODELS.values()] + [summary["pr_auc"]]
            colors = ["#374151", "#4B5563", "#6B7280", CYAN]
            fig = go.Figure(go.Bar(
                x=vals, y=names, orientation="h", marker={"color": colors, "line": {"width": 0}},
                text=[f"{v:.4f}" for v in vals], textposition="outside",
                textfont={"family": MONO, "color": TEXT, "size": 12},
                hovertemplate="%{y}<br>PR-AUC %{x:.4f}<extra></extra>",
            ))
            fig.add_vline(x=summary["test_positive_rate"], line_dash="dot", line_color="#4B5563",
                          annotation_text="no-skill 0.034", annotation_position="top right",
                          annotation_font={"family": MONO, "size": 10, "color": MUTED})
            dark_layout(fig, 300, "Model Journey — Test PR-AUC")
            fig.update_xaxes(range=[0, 1.0])
            st.plotly_chart(fig, config=PLOTLY_CFG)
    with right:
        with st.container(border=True):
            fi = summary.get("feature_importances", [])
            derived = {"temp_diff", "power_W", "wear_x_torque"}
            d_sum = sum(f["importance"] for f in fi if f["feature"] in derived)
            labels = [f["feature"] for f in fi if f["feature"] in derived] + ["Raw sensors + Type"]
            values = [f["importance"] for f in fi if f["feature"] in derived] + [1 - d_sum]
            fig = go.Figure(go.Pie(
                labels=labels, values=values, hole=0.68, sort=False,
                marker={"colors": [CYAN, VIOLET, AMBER, "#1F2937"], "line": {"color": "#000", "width": 2}},
                textinfo="none", hovertemplate="%{label}<br>%{value:.4f}<extra></extra>",
            ))
            fig.add_annotation(text=f"<b>{d_sum:.1%}</b>", showarrow=False, y=0.55,
                               font={"family": MONO, "size": 26, "color": TEXT})
            fig.add_annotation(text="physics share", showarrow=False, y=0.40,
                               font={"family": SANS, "size": 12, "color": MUTED})
            dark_layout(fig, 300, "Physics Feature Importance")
            fig.update_layout(legend={"font": {"family": MONO, "size": 10, "color": "#D1D5DB"},
                                      "orientation": "h", "y": -0.05})
            st.plotly_chart(fig, config=PLOTLY_CFG)

    section("Phase 1 vs. Phase 2", "held-out test set · n = 2,000 · 68 failures")
    rows = [
        {"Configuration": "Phase 1 · XGBClassifier (raw)", "Threshold": 0.50, "PR-AUC": p1_pr_auc,
         "Precision": float(p1.get("precision", 0.5234)), "Recall": float(p1.get("recall", 0.8235)),
         "F1": float(p1.get("f1", 0.64)), "FP": int(p1_cm["fp"]), "FN": int(p1_cm["fn"]), "TP": int(p1_cm["tp"])},
    ]
    for label, m in [("Phase 2 · RF + physics", m50), ("Phase 2 · tuned max-F1 (default)", m55),
                     ("Phase 2 · Recall ≥ 0.80", m57)]:
        rows.append({"Configuration": label, "Threshold": m["threshold"], "PR-AUC": m["pr_auc"],
                     "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                     "FP": m["fp"], "FN": m["fn"], "TP": m["tp"]})
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, row_height=42,
        column_config={
            "Configuration": st.column_config.TextColumn(width="large", pinned=True),
            "Threshold": st.column_config.NumberColumn(format="%.2f"),
            "PR-AUC": st.column_config.ProgressColumn(format="%.4f", min_value=0, max_value=1, color=CYAN),
            "Precision": st.column_config.ProgressColumn(format="%.4f", min_value=0, max_value=1, color=VIOLET),
            "Recall": st.column_config.ProgressColumn(format="%.4f", min_value=0, max_value=1, color=ROSE),
            "F1": st.column_config.ProgressColumn(format="%.4f", min_value=0, max_value=1, color=AMBER),
            "FP": st.column_config.NumberColumn(help="False alarms"),
            "FN": st.column_config.NumberColumn(help="Missed failures"),
        },
    )


# ── Page 2: Diagnostics ──────────────────────────────────────────────────────
@st.dialog("Chart viewer", width="large", icon=":material/open_in_full:")
def zoom_chart(filename: str, title: str, caption: str) -> None:
    st.subheader(title)
    st.image(str(PLOTS_DIR / filename), width="stretch")
    st.caption(caption)


def page_diagnostics() -> None:
    summary = load_eval_summary()
    if summary is None:
        st.warning("Run `.venv/bin/python evaluate.py` to generate diagnostics.", icon=":material/warning:")
        return

    with st.container(horizontal=True, vertical_alignment="bottom"):
        section("Diagnostic Gallery", "pure-black matplotlib suite from evaluate.py")
        st.space("stretch")
        category = st.segmented_control(
            "Filter", ["All", "Ranking", "Thresholds", "Model"], default="All",
            label_visibility="collapsed", key="diag_filter",
        ) or "All"

    specs = [s for s in PLOT_SPECS if category == "All" or s[2] == category]
    for i in range(0, len(specs), 2):
        cols = st.columns(2, gap="medium")
        for col, (fname, title, cat, caption) in zip(cols, specs[i:i + 2]):
            with col, st.container(border=True):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"**{title}**")
                    st.badge(cat, color={"Ranking": "blue", "Thresholds": "orange", "Model": "violet"}[cat])
                    st.space("stretch")
                    if st.button("", icon=":material/open_in_full:", key=f"zoom_{fname}",
                                 type="tertiary", help="Open full size"):
                        zoom_chart(fname, title, caption)
                path = PLOTS_DIR / fname
                if path.is_file():
                    st.image(str(path), width="stretch")
                else:
                    st.warning(f"Missing `{path.name}`")
                st.html(f'<div class="caption">{caption}</div>')

    fn = summary["false_negatives_at_0_55"]
    with st.expander(
        f"Missed failures @ {fn['threshold']:.2f} — {fn['total_fn']} of {fn['total_actual_positives']}",
        icon=":material/troubleshoot:",
    ):
        a, b = st.columns([1, 2.2], gap="medium")
        with a:
            modes = dict(fn["failure_mode_counts"])
            modes["No flag"] = fn["no_mode_flag_count"]
            fig = go.Figure(go.Bar(
                x=list(modes.values()), y=list(modes.keys()), orientation="h",
                marker={"color": [AMBER, CRIMSON, VIOLET, CYAN, EMERALD, "#6B7280"]},
                text=list(modes.values()), textposition="outside",
                textfont={"family": MONO, "color": TEXT},
            ))
            dark_layout(fig, 280, "Failure modes among FN")
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(range=[0, max(modes.values()) + 2])
            st.plotly_chart(fig, config=PLOTLY_CFG)
        with b:
            df = pd.DataFrame(fn["rows"])
            if not df.empty:
                df["active_modes"] = df["active_modes"].apply(lambda m: ", ".join(m))
                st.dataframe(
                    df[["UDI", "Type", "failure_probability", "active_modes", "temp_diff",
                        "power_W", "wear_x_torque", "tool_wear_min"]],
                    hide_index=True, height=300,
                    column_config={
                        "failure_probability": st.column_config.ProgressColumn(
                            "P(failure)", format="%.3f", min_value=0, max_value=1, color=CRIMSON),
                        "active_modes": st.column_config.TextColumn("Modes"),
                        "temp_diff": st.column_config.NumberColumn("ΔT [K]", format="%.1f"),
                        "power_W": st.column_config.NumberColumn("Power [W]", format="%.0f"),
                        "wear_x_torque": st.column_config.NumberColumn("Wear×Torque", format="%.0f"),
                        "tool_wear_min": st.column_config.NumberColumn("Wear [min]"),
                    },
                )
        st.caption("9 of 13 misses are stochastic tool-wear failures (TWF); no PWF or OSF failures were missed.")


# ── Page 3: Live prediction ──────────────────────────────────────────────────
def build_gauge(prob: float, threshold: float) -> go.Figure:
    alert = prob >= threshold
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=prob * 100,
        number={"suffix": "%", "valueformat": ".1f", "font": {"family": MONO, "size": 46, "color": TEXT}},
        delta={"reference": threshold * 100, "valueformat": ".1f", "suffix": " pts vs threshold",
               "increasing": {"color": CRIMSON}, "decreasing": {"color": EMERALD},
               "font": {"family": MONO, "size": 13}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#374151",
                     "tickfont": {"family": MONO, "size": 11, "color": MUTED}},
            "bar": {"color": CRIMSON if alert else EMERALD, "thickness": 0.3},
            "bgcolor": "#0B0B0F", "borderwidth": 1, "bordercolor": BORDER,
            "steps": [
                {"range": [0, 35], "color": "rgba(16,185,129,0.22)"},
                {"range": [35, 65], "color": "rgba(245,158,11,0.22)"},
                {"range": [65, 100], "color": "rgba(244,63,94,0.25)"},
            ],
            "threshold": {"line": {"color": "#FFFFFF", "width": 4}, "thickness": 0.9, "value": threshold * 100},
        },
    ))
    return dark_layout(fig, 320, "Failure Risk Score")


def physics_stress(temp_diff: float, power_w: float, wear_x_torque: float, ptype: str) -> list[dict]:
    osf = OSF_LIMITS.get(ptype, 11000.0)
    heat = min((8.6 / max(temp_diff, 0.1)) * 100, 140)
    if power_w < 3500:
        power = min((3500 / max(power_w, 1)) * 100, 140)
        p_note = f"{power_w:,.0f} W · below 3,500 W floor"
    else:
        power = min((power_w / 9000) * 100, 140)
        p_note = f"{power_w:,.0f} W · safe 3,500–9,000 W"
    strain = min((wear_x_torque / osf) * 100, 140)
    return [
        {"name": "temp_diff", "pct": heat, "note": f"{temp_diff:.2f} K · safe ≥ 8.6 K", "color": CYAN},
        {"name": "power_W", "pct": power, "note": p_note, "color": VIOLET},
        {"name": "wear_x_torque", "pct": strain, "note": f"{wear_x_torque:,.0f} · limit {osf:,.0f} min·Nm",
         "color": AMBER},
    ]


def build_physics_chart(stress: list[dict]) -> go.Figure:
    names = [s["name"] for s in stress][::-1]
    pcts = [s["pct"] for s in stress][::-1]
    colors = [s["color"] if s["pct"] < 100 else CRIMSON for s in stress][::-1]
    fig = go.Figure(go.Bar(
        x=pcts, y=names, orientation="h", marker={"color": colors}, width=0.5,
        text=[f"{p:.0f}%" for p in pcts], textposition="outside",
        textfont={"family": MONO, "size": 12, "color": TEXT},
        customdata=[s["note"] for s in stress][::-1],
        hovertemplate="<b>%{y}</b><br>%{customdata}<br>stress %{x:.1f}%<extra></extra>",
    ))
    fig.add_vline(x=100, line_width=1.6, line_dash="dash", line_color="#E5E7EB",
                  annotation_text="safe limit", annotation_position="top",
                  annotation_font={"family": MONO, "size": 10, "color": "#E5E7EB"})
    for s in stress:
        fig.add_annotation(x=0, y=s["name"], text=s["note"], showarrow=False, xanchor="left",
                           yshift=-24, font={"family": MONO, "size": 10, "color": s["color"]})
    dark_layout(fig, 320, "Physics Stress vs. Safe Operating Limits")
    fig.update_xaxes(range=[0, 155], title={"text": "% of limit", "font": {"family": SANS, "color": MUTED}})
    fig.update_yaxes(tickfont={"family": MONO, "size": 12, "color": "#E5E7EB"})
    return fig


def build_history_chart(history: list[dict]) -> go.Figure:
    df = pd.DataFrame(history)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["#"], y=df["probability"], mode="lines+markers", line={"color": SKY, "width": 2.5, "shape": "spline"},
        fill="tozeroy", fillcolor="rgba(56,189,248,0.08)",
        marker={"size": 10, "color": [CRIMSON if p else EMERALD for p in df["prediction"]],
                "line": {"color": "#000", "width": 1.5}},
        customdata=df[["scenario", "time"]], name="P(failure)",
        hovertemplate="#%{x} · %{customdata[0]}<br>%{customdata[1]}<br>P=%{y:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["#"], y=df["threshold"], mode="lines", line={"color": "#E5E7EB", "dash": "dash", "width": 1.3},
        name="threshold", hoverinfo="skip",
    ))
    dark_layout(fig, 260, "Session Prediction Timeline")
    fig.update_yaxes(range=[-0.03, 1.05], tickformat=".0%")
    fig.update_xaxes(dtick=1, title={"text": "prediction #", "font": {"color": MUTED}})
    fig.update_layout(showlegend=False)
    return fig


def _restore_sensor_state() -> None:
    """Persist sensor values across top-nav page switches."""
    for k in SENSOR_KEYS:
        if k not in st.session_state:
            st.session_state[k] = st.session_state.get(f"_saved_{k}", PRESETS["Normal"][k])


def _on_preset_change() -> None:
    name = st.session_state.get("preset_pills")
    if name:
        for k, v in PRESETS[name].items():
            st.session_state[k] = v
        st.session_state["_scenario"] = name


def page_live() -> None:
    _restore_sensor_state()
    meta = fetch_metadata()
    default_t = float(meta["default_threshold"]) if meta else 0.55
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("_scenario", "Normal")

    with st.sidebar:
        st.markdown("#### :material/tune: Telemetry")
        st.pills(
            "Scenario presets", list(PRESETS), key="preset_pills", on_change=_on_preset_change,
            format_func=lambda n: f"{PRESET_ICONS[n]} {n}", default=None,
        )
        st.selectbox("Product type", ["L", "M", "H"], key="type", icon=":material/category:")
        c1, c2 = st.columns(2)
        c1.number_input("Air [K]", step=0.1, format="%.1f", key="air_temp_k")
        c2.number_input("Process [K]", step=0.1, format="%.1f", key="process_temp_k")
        st.number_input("Rotational speed [rpm]", min_value=1, step=10, key="rotational_speed_rpm",
                        icon=":material/speed:")
        c3, c4 = st.columns(2)
        c3.number_input("Torque [Nm]", min_value=0.0, step=0.5, format="%.1f", key="torque_nm")
        c4.number_input("Wear [min]", min_value=0, step=5, key="tool_wear_min")
        st.divider()
        threshold = st.slider("Decision threshold", 0.05, 0.95, default_t, 0.01,
                              help="Defaults to the tuned threshold served by GET /metadata.")
        if st.button("Clear timeline", icon=":material/delete_sweep:", width="stretch", type="tertiary"):
            st.session_state["history"] = []

    for k in SENSOR_KEYS:
        st.session_state[f"_saved_{k}"] = st.session_state[k]

    ss = st.session_state
    temp_diff = float(ss.process_temp_k) - float(ss.air_temp_k)
    power_w = float(ss.torque_nm) * float(ss.rotational_speed_rpm) * (2 * math.pi / 60)
    wear_x_torque = float(ss.tool_wear_min) * float(ss.torque_nm)
    stress = physics_stress(temp_diff, power_w, wear_x_torque, ss.type)

    m1, m2, m3 = st.columns(3)
    m1.metric("Temp diff", f"{temp_diff:.2f} K", f"{temp_diff - 8.6:+.2f} K vs 8.6 floor",
              border=True, icon=":material/device_thermostat:")
    m2.metric("Mechanical power", f"{power_w:,.0f} W", f"{stress[1]['pct']:.0f}% of limit",
              delta_color="inverse" if power_w >= 3500 else "red", border=True, icon=":material/bolt:")
    m3.metric("Wear × torque", f"{wear_x_torque:,.0f}", f"{stress[2]['pct']:.0f}% of Type {ss.type} limit",
              delta_color="inverse", border=True, icon=":material/fitness_center:")

    payload = {k: (ss[k] if k == "type" else float(ss[k])) for k in SENSOR_KEYS}
    payload["threshold"] = float(threshold)
    try:
        result = post_predict(payload)
    except requests.RequestException as exc:
        st.error(f"FastAPI unreachable at `{API_URL}` — start it with "
                 f"`.venv/bin/uvicorn api.main:app --reload`.\n\n`{exc}`", icon=":material/cloud_off:")
        return

    prob = float(result["failure_probability"])
    alert = int(result["prediction"]) == 1
    t_used = float(result["threshold_used"])

    # Toast on state change
    if ss.get("_last_label") not in (None, result["label"]):
        st.toast(f"**{result['label']}** — P(failure) {prob:.1%}",
                 icon=":material/warning:" if alert else ":material/verified:")
    ss["_last_label"] = result["label"]

    # Append to timeline when inputs change
    sig = json.dumps(payload, sort_keys=True)
    if ss.get("_last_sig") != sig:
        ss["_last_sig"] = sig
        ss["history"].append({
            "#": len(ss["history"]) + 1, "time": datetime.now().strftime("%H:%M:%S"),
            "scenario": ss.get("_scenario", "Custom"), "type": ss.type,
            "probability": prob, "threshold": t_used, "prediction": int(alert), "label": result["label"],
        })
        ss["history"] = ss["history"][-40:]
        ss["_scenario"] = "Custom"

    badge_cls, card_cls = ("b-alert", "status-alert") if alert else ("b-ok", "status-ok")
    head = "Immediate inspection recommended" if alert else "Operating within normal parameters"
    color = CRIMSON if alert else EMERALD
    st.html(
        f'<div class="status {card_cls}"><div>'
        f'<span class="status-badge {badge_cls}">{result["label"].upper()}</span>'
        f'<div class="status-head">{head}</div>'
        f'<div class="status-meta">{result["model_name"]} · threshold {t_used:.2f} · POST /predict</div>'
        f'</div><div class="status-prob" style="color:{color}">{prob:.1%}</div></div>'
    )
    st.space("small")

    g, p = st.columns(2, gap="medium")
    with g, st.container(border=True):
        st.plotly_chart(build_gauge(prob, t_used), config=PLOTLY_CFG)
    with p, st.container(border=True):
        st.plotly_chart(build_physics_chart(stress), config=PLOTLY_CFG)

    with st.container(border=True):
        hist = ss["history"]
        if len(hist) >= 1:
            st.plotly_chart(build_history_chart(hist), config=PLOTLY_CFG)
            with st.container(horizontal=True, vertical_alignment="center"):
                n_alert = sum(h["prediction"] for h in hist)
                st.badge(f"{len(hist)} predictions", icon=":material/timeline:", color="blue")
                st.badge(f"{n_alert} alerts", icon=":material/warning:", color="red")
                st.badge(f"{len(hist) - n_alert} normal", icon=":material/check:", color="green")
                st.space("stretch")
                with st.popover("Log", icon=":material/table_rows:", width="content"):
                    st.dataframe(
                        pd.DataFrame(hist)[["#", "time", "scenario", "type", "probability", "label"]],
                        hide_index=True, width=520,
                        column_config={"probability": st.column_config.ProgressColumn(
                            "P(failure)", format="%.3f", min_value=0, max_value=1, color=SKY)},
                    )
                st.download_button(
                    "CSV", pd.DataFrame(hist).to_csv(index=False), "prediction_log.csv", "text/csv",
                    icon=":material/download:", on_click="ignore",
                )


# ── App entry ────────────────────────────────────────────────────────────────
def main() -> None:
    st.set_page_config(page_title="Industrial PdM · AI4I 2020",
                       page_icon=":material/precision_manufacturing:", layout="wide")
    st.html(CSS)

    pages = [
        st.Page(page_overview, title="Overview", icon=":material/space_dashboard:", default=True),
        st.Page(page_diagnostics, title="Diagnostics", icon=":material/analytics:"),
        st.Page(page_live, title="Live Prediction", icon=":material/sensors:"),
    ]
    nav = st.navigation(pages, position="top")
    render_hero()
    nav.run()


if __name__ == "__main__":
    main()
