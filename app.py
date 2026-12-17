"""Streamlit dashboard for PredictX AI predictive maintenance."""

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
ASSETS_DIR = BASE_DIR / "assets"
ANALYSIS_SUMMARY_PATH = BASE_DIR / "analysis" / "analysis_summary.md"
SUPPORTED_CHART_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

PRESET_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "Custom / Default Normal": {
        "machine_type": "M",
        "air_temperature": 300.0,
        "process_temperature": 310.0,
        "rotational_speed": 1500.0,
        "torque": 40.0,
        "tool_wear": 100.0,
    },
    "High Torque / Overstrain Risk": {
        "machine_type": "L",
        "air_temperature": 298.8,
        "process_temperature": 308.9,
        "rotational_speed": 1350.0,
        "torque": 68.0,
        "tool_wear": 215.0,
    },
    "Heat Dissipation Risk": {
        "machine_type": "L",
        "air_temperature": 303.6,
        "process_temperature": 311.2,
        "rotational_speed": 1320.0,
        "torque": 56.0,
        "tool_wear": 140.0,
    },
    "Power / Extreme Speed Risk": {
        "machine_type": "M",
        "air_temperature": 300.2,
        "process_temperature": 310.5,
        "rotational_speed": 2650.0,
        "torque": 62.0,
        "tool_wear": 90.0,
    },
}


def _import_prediction_module() -> Tuple[
    Optional[Callable[[], Any]],
    Optional[Callable[..., Dict[str, Any]]],
    Optional[str],
]:
    """Safely import load_model and predict_failure from src.predict."""
    try:
        from src.predict import load_model, predict_failure

        return load_model, predict_failure, None
    except ModuleNotFoundError as exc:
        missing = exc.name or "unknown"
        if missing in ("src", "src.predict"):
            return (
                None,
                None,
                "Prediction module `src/predict.py` is not available yet. "
                "Once `src/predict.py` is added with `load_model` and `predict_failure`, "
                "predictions will be enabled automatically.",
            )
        return (
            None,
            None,
            f"Missing required Python package `{missing}` needed by `src/predict.py`. "
            "Install project dependencies (for example, `pip install -r requirements.txt`) "
            "and reload the app.",
        )
    except ImportError as exc:
        return (
            None,
            None,
            "Found `src/predict.py`, but could not import `load_model` and "
            f"`predict_failure`: {exc}",
        )


@st.cache_resource
def _load_cached_model(_load_model_fn: Callable[[], Any]) -> Any:
    """Load and cache the trained scikit-learn Pipeline across reruns."""
    return _load_model_fn()


@st.cache_data
def _load_dataset(data_path: Path) -> Optional[pd.DataFrame]:
    """Load the AI4I 2020 dataset for live visual analytics comparisons."""
    if not data_path.is_file():
        return None
    return pd.read_csv(data_path)


@st.cache_data
def _load_metrics(metrics_path: Path) -> Optional[Dict[str, Any]]:
    """Load observed model evaluation metrics saved by src/train.py."""
    if not metrics_path.is_file():
        return None
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _get_ready_predictor() -> Tuple[
    Optional[Callable[..., Dict[str, Any]]],
    Optional[Any],
    Optional[str],
]:
    """Import the prediction function and load the cached model if available."""
    load_model_fn, predict_fn, import_error = _import_prediction_module()
    if import_error is not None or load_model_fn is None or predict_fn is None:
        return None, None, import_error

    try:
        model = _load_cached_model(load_model_fn)
        return predict_fn, model, None
    except FileNotFoundError as exc:
        return (
            None,
            None,
            "Trained model artifact `models/model.joblib` was not found. "
            "Run `python src/train.py` first so the dashboard can run predictions. "
            f"Details: {exc}",
        )
    except Exception as exc:
        return None, None, f"Unable to load the trained model: {exc}"


def _inject_custom_css() -> None:
    """Apply Industrial AI styling that stays readable across Streamlit themes."""
    st.markdown(
        """
<style>
.px-hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #0f2942 100%);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
    color: #f8fafc;
}
.px-hero-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.5rem;
}
.px-hero-title {
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
    margin: 0;
}
.px-hero-subtitle {
    color: #cbd5e1;
    font-size: 0.98rem;
    line-height: 1.5;
    margin: 0;
}
.px-badge {
    display: inline-block;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.px-badge-ready {
    background-color: rgba(16, 185, 129, 0.18);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.45);
}
.px-badge-pending {
    background-color: rgba(245, 158, 11, 0.18);
    color: #fcd34d;
    border: 1px solid rgba(245, 158, 11, 0.45);
}
.px-group-label {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #38bdf8;
    margin: 0.75rem 0 0.35rem 0;
}
.px-status-card {
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
    color: #f8fafc;
}
.px-status-safe {
    background: linear-gradient(135deg, #064e3b 0%, #065f46 100%);
    border: 1px solid #10b981;
}
.px-status-danger {
    background: linear-gradient(135deg, #7f1d1d 0%, #991b1b 100%);
    border: 1px solid #ef4444;
}
.px-status-kicker {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    opacity: 0.9;
    margin-bottom: 0.2rem;
}
.px-status-headline {
    font-size: 1.25rem;
    font-weight: 700;
    margin: 0;
}
.px-gauge-card {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin: 0.75rem 0 1rem 0;
    color: #f8fafc;
}
.px-gauge-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.5rem;
}
.px-gauge-label {
    font-size: 0.85rem;
    font-weight: 600;
    color: #cbd5e1;
}
.px-gauge-value {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f8fafc;
}
.px-gauge-track {
    width: 100%;
    height: 12px;
    background-color: #1e293b;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid #334155;
}
.px-gauge-fill {
    height: 100%;
    border-radius: 999px;
}
.px-gauge-scale {
    display: flex;
    justify-content: space-between;
    font-size: 0.74rem;
    color: #94a3b8;
    margin-top: 0.4rem;
}
.px-empty-card {
    background-color: #0f172a;
    border: 1px dashed #475569;
    border-radius: 12px;
    padding: 1.5rem 1.25rem;
    color: #cbd5e1;
    line-height: 1.55;
}
.px-empty-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #f8fafc;
    margin-bottom: 0.4rem;
}
div.stButton > button[kind="primary"],
div.stButton > button[data-testid="baseButton-primary"],
div.stButton > button[data-testid="stBaseButton-primary"] {
    width: 100%;
    min-height: 3rem;
    font-size: 1rem;
    font-weight: 600;
    border-radius: 10px;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_header(model_ready: bool) -> None:
    """Render the top Industrial AI banner with honest model readiness status."""
    if model_ready:
        badge_html = '<span class="px-badge px-badge-ready">Model Ready</span>'
    else:
        badge_html = '<span class="px-badge px-badge-pending">Setup Required</span>'

    st.markdown(
        f"""
<div class="px-hero">
<div class="px-hero-top">
<h1 class="px-hero-title">PredictX AI — Predictive Maintenance</h1>
{badge_html}
</div>
<p class="px-hero-subtitle">
Predict whether an industrial machine may experience a failure (<code>Machine failure</code>)
based on six operating conditions from the UCI AI4I 2020 Predictive Maintenance Dataset,
with live visual analytics and historical dataset comparisons.
</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def _init_input_state() -> None:
    """Initialize session state keys for the 6 operating condition inputs."""
    defaults = PRESET_SCENARIOS["Custom / Default Normal"]
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset() -> None:
    """Apply the selected scenario preset to the input widget state."""
    preset_name = st.session_state.get("selected_preset", "Custom / Default Normal")
    preset = PRESET_SCENARIOS.get(preset_name)
    if preset:
        for key, val in preset.items():
            st.session_state[key] = val


def _render_feature_inputs() -> Dict[str, Any]:
    """Render organized input controls for the six approved operating features."""
    _init_input_state()

    st.subheader("Operating Conditions")
    st.caption("Adjust the six approved inputs matching `PROJECT_SPEC.md`, or load a sample preset.")

    st.selectbox(
        "Quick Scenario Preset",
        options=list(PRESET_SCENARIOS.keys()),
        key="selected_preset",
        on_change=_apply_preset,
        help="Optional sample conditions to quickly test normal and high-risk scenarios.",
    )

    st.markdown('<div class="px-group-label">Machine Profile</div>', unsafe_allow_html=True)
    machine_type = st.selectbox(
        "Type",
        options=["L", "M", "H"],
        key="machine_type",
        help="Product/machine quality variant: L (Low), M (Medium), or H (High).",
    )

    st.markdown('<div class="px-group-label">Thermal Conditions</div>', unsafe_allow_html=True)
    temp_col_1, temp_col_2 = st.columns(2)
    with temp_col_1:
        air_temperature = st.number_input(
            "Air temperature [K]",
            min_value=0.0,
            step=0.1,
            format="%.1f",
            key="air_temperature",
            help="Ambient air temperature in Kelvin.",
        )
    with temp_col_2:
        process_temperature = st.number_input(
            "Process temperature [K]",
            min_value=0.0,
            step=0.1,
            format="%.1f",
            key="process_temperature",
            help="Process temperature in Kelvin.",
        )

    st.markdown(
        '<div class="px-group-label">Mechanical Load & Wear</div>',
        unsafe_allow_html=True,
    )
    mech_col_1, mech_col_2 = st.columns(2)
    with mech_col_1:
        rotational_speed = st.number_input(
            "Rotational speed [rpm]",
            min_value=0.0,
            step=10.0,
            format="%.0f",
            key="rotational_speed",
            help="Rotational speed in revolutions per minute (rpm).",
        )
    with mech_col_2:
        torque = st.number_input(
            "Torque [Nm]",
            min_value=0.0,
            step=0.5,
            format="%.1f",
            key="torque",
            help="Torque in Newton-meters (Nm).",
        )

    tool_wear = st.number_input(
        "Tool wear [min]",
        min_value=0.0,
        step=1.0,
        format="%.0f",
        key="tool_wear",
        help="Tool wear duration in minutes.",
    )

    return {
        "machine_type": str(machine_type),
        "air_temperature": float(air_temperature),
        "process_temperature": float(process_temperature),
        "rotational_speed": float(rotational_speed),
        "torque": float(torque),
        "tool_wear": float(tool_wear),
    }


def _probability_bar_color(probability: float) -> str:
    """Select visual bar color purely from the returned probability range."""
    if probability >= 0.70:
        return "#ef4444"
    if probability >= 0.30:
        return "#f59e0b"
    return "#10b981"


def _render_prediction_result(result: Dict[str, Any]) -> Optional[float]:
    """Display the predicted status, failure probability gauge, and explanation."""
    if not isinstance(result, dict) or (
        "prediction" not in result or "failure_probability" not in result
    ):
        st.error(
            "Unexpected response format from `predict_failure`. "
            "Expected keys `'prediction'` and `'failure_probability'`."
        )
        return None

    prediction = int(result["prediction"])
    failure_probability = float(result["failure_probability"])
    if not math.isfinite(failure_probability):
        st.error("Model returned a non-finite failure probability score.")
        return None

    clamped_probability = max(0.0, min(1.0, failure_probability))
    score_percent = clamped_probability * 100.0
    bar_color = _probability_bar_color(clamped_probability)

    if prediction == 1:
        status_class = "px-status-danger"
        status_headline = "Machine Failure Predicted (1)"
        metric_label = "Failure (1)"
        interpretation = (
            "The model classified these operating conditions as likely to cause a "
            "machine failure (`1`). Consider inspecting the machine, checking tool wear, "
            "torque load, and temperatures before continuing operation."
        )
    else:
        status_class = "px-status-safe"
        status_headline = "No Failure Predicted (0)"
        metric_label = "No Failure (0)"
        interpretation = (
            "The model classified these operating conditions as normal (`0`, no failure "
            "predicted). Routine monitoring and scheduled maintenance are still recommended."
        )

    st.markdown(
        f"""
<div class="px-status-card {status_class}">
<div class="px-status-kicker">Predicted Machine Status</div>
<p class="px-status-headline">{status_headline}</p>
</div>
        """,
        unsafe_allow_html=True,
    )

    metric_col_1, metric_col_2 = st.columns(2)
    with metric_col_1:
        st.metric("Predicted Class", metric_label)
    with metric_col_2:
        st.metric("Failure Probability Score", f"{score_percent:.2f}%")

    st.markdown(
        f"""
<div class="px-gauge-card">
<div class="px-gauge-header">
<span class="px-gauge-label">Failure Probability Meter</span>
<span class="px-gauge-value">{score_percent:.2f}%</span>
</div>
<div class="px-gauge-track">
<div class="px-gauge-fill" style="width: {score_percent:.2f}%; background-color: {bar_color};"></div>
</div>
<div class="px-gauge-scale">
<span>0% (Low Risk)</span>
<span>50%</span>
<span>100% (High Risk)</span>
</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("What do these results mean?", expanded=True):
        st.write(interpretation)
        st.write(
            f"**Model score explanation:** The failure probability score "
            f"(`{score_percent:.2f}%`) is the Random Forest model's estimated likelihood "
            "that `Machine failure = 1` for the exact six inputs you entered. "
            "Values closer to `0%` indicate lower estimated risk, while values closer to "
            "`100%` indicate higher estimated risk."
        )

    return clamped_probability


def _render_result_placeholder(model_ready: bool) -> None:
    """Show a clean initial panel before the Predict button is clicked."""
    if model_ready:
        title = "Ready to Run Prediction"
        body = (
            "Enter the six machine operating conditions on the left and click "
            "<strong>Predict Machine Failure</strong> to see the predicted class and "
            "failure probability score."
        )
    else:
        title = "Waiting for ML Module & Model"
        body = (
            "Predictions will appear here once <code>src/predict.py</code> and "
            "<code>models/model.joblib</code> are available. Review the notice above "
            "for what is currently missing."
        )

    st.markdown(
        f"""
<div class="px-empty-card">
<div class="px-empty-title">{title}</div>
<div>{body}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def _current_inputs_to_feature_map(inputs: Dict[str, Any]) -> Dict[str, float]:
    """Map UI input dict keys to exact dataset feature column names."""
    return {
        "Air temperature [K]": float(inputs["air_temperature"]),
        "Process temperature [K]": float(inputs["process_temperature"]),
        "Rotational speed [rpm]": float(inputs["rotational_speed"]),
        "Torque [Nm]": float(inputs["torque"]),
        "Tool wear [min]": float(inputs["tool_wear"]),
    }


def _plot_probability_bar_chart(failure_prob: float) -> plt.Figure:
    """Chart 1: Horizontal bar chart of No Failure (0) vs Machine Failure (1)."""
    no_fail_prob = (1.0 - failure_prob) * 100.0
    fail_prob = failure_prob * 100.0

    fig, ax = plt.subplots(figsize=(7, 3.2))
    labels = ["Machine Failure (1)", "No Failure (0)"]
    values = [fail_prob, no_fail_prob]
    colors = ["#ef4444", "#10b981"]

    bars = ax.barh(labels, values, color=colors, height=0.5)
    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.5, 92.0),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xlim(0, 108)
    ax.set_xlabel("Predicted Probability (%)")
    ax.set_title("Current Failure Probability")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def _plot_inputs_vs_normal_reference(df: pd.DataFrame, inputs: Dict[str, Any]) -> plt.Figure:
    """Chart 2: Diverging bar chart comparing current inputs vs non-failing average."""
    normal_means = df[df["Machine failure"] == 0][NUMERIC_FEATURES].mean()
    input_map = _current_inputs_to_feature_map(inputs)

    pct_diffs = []
    for feat in NUMERIC_FEATURES:
        ref = float(normal_means[feat])
        diff_pct = ((input_map[feat] - ref) / ref) * 100.0 if ref != 0 else 0.0
        pct_diffs.append(diff_pct)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colors = ["#ef4444" if val > 0 else "#3b82f6" for val in pct_diffs]
    bars = ax.barh(NUMERIC_FEATURES, pct_diffs, color=colors, height=0.55)
    ax.axvline(0.0, color="#0f172a", linewidth=1.2)

    max_abs = max((abs(v) for v in pct_diffs), default=10.0)
    pad = max(max_abs * 0.22, 5.0)
    ax.set_xlim(-(max_abs + pad), max_abs + pad)

    for bar, val in zip(bars, pct_diffs):
        offset = max_abs * 0.04 + 0.5
        ha = "left" if val >= 0 else "right"
        x_pos = val + offset if val >= 0 else val - offset
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.1f}%",
            va="center",
            ha=ha,
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlabel("% Difference from Normal Machine Average (0% = Reference)")
    ax.set_title("Current Inputs vs. Normal Reference")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def _plot_feature_histograms_with_input(df: pd.DataFrame, inputs: Dict[str, Any]) -> plt.Figure:
    """Chart 4: Sensor histograms with red dashed line marking current input."""
    input_map = _current_inputs_to_feature_map(inputs)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()

    for idx, feat in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[idx]
        values = df[feat].dropna()
        current_val = input_map[feat]
        ax.hist(values, bins=30, color="#4C78A8", edgecolor="white", alpha=0.85)
        ax.axvline(
            current_val,
            color="#ef4444",
            linestyle="--",
            linewidth=2.0,
            label=f"Your Input: {current_val:.1f}",
        )
        ax.set_title(feat, fontsize=11)
        ax.set_xlabel(feat)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes_flat[-1].axis("off")
    fig.suptitle("Feature Histograms with Current Operating Input", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def _plot_healthy_vs_failed_boxplots(df: pd.DataFrame, inputs: Dict[str, Any]) -> plt.Figure:
    """Chart 5: Healthy vs Failed boxplots overlaid with current user input."""
    input_map = _current_inputs_to_feature_map(inputs)
    normal_df = df[df["Machine failure"] == 0]
    failed_df = df[df["Machine failure"] == 1]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()

    for idx, feat in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[idx]
        bp = ax.boxplot(
            [normal_df[feat].dropna(), failed_df[feat].dropna()],
            tick_labels=["Normal (0)", "Failed (1)"],
            patch_artist=True,
        )
        for patch, color in zip(bp["boxes"], ["#4C78A8", "#E45756"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        current_val = input_map[feat]
        ax.axhline(
            current_val,
            color="#f59e0b",
            linestyle="--",
            linewidth=2.0,
            label=f"Your Input: {current_val:.1f}",
        )
        ax.set_title(feat, fontsize=11)
        ax.set_ylabel(feat)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes_flat[-1].axis("off")
    fig.suptitle("Healthy vs. Failed Boxplots with Current Input", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def _plot_failure_overview(df: pd.DataFrame) -> plt.Figure:
    """Chart 3: Failure distribution counts and failure rate by machine Type."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    counts = df["Machine failure"].value_counts().sort_index()
    normal_cnt = int(counts.get(0, 0))
    fail_cnt = int(counts.get(1, 0))
    bars1 = ax1.bar(["No Failure (0)", "Machine Failure (1)"], [normal_cnt, fail_cnt], color=["#4C78A8", "#E45756"], width=0.5)
    for bar, val in zip(bars1, [normal_cnt, fail_cnt]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:,}", ha="center", va="bottom", fontweight="bold")
    ax1.set_title("Machine Failure Distribution")
    ax1.set_ylabel("Number of Records")
    ax1.set_ylim(0, max(normal_cnt, fail_cnt) * 1.15)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    type_rates = (df.groupby("Type")["Machine failure"].mean() * 100.0).reindex(["L", "M", "H"])
    bars2 = ax2.bar(type_rates.index.astype(str), type_rates.values, color="#F58518", width=0.45)
    for bar, val in zip(bars2, type_rates.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.2f}%", ha="center", va="bottom", fontweight="bold")
    ax2.set_title("Failure Rate by Machine Type (L, M, H)")
    ax2.set_xlabel("Machine Type")
    ax2.set_ylabel("Failure Rate (%)")
    ax2.set_ylim(0, float(type_rates.max()) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    return fig


def _plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Chart 6: Correlation heatmap for numeric features and Machine failure."""
    corr = df[NUMERIC_FEATURES + ["Machine failure"]].corr()
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson Correlation")

    labels = list(corr.columns)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)

    ax.set_title("Correlation Heatmap (Numeric Features & Machine Failure)")
    fig.tight_layout()
    return fig


def _render_visual_analytics(
    df: Optional[pd.DataFrame],
    inputs: Dict[str, Any],
    last_probability: Optional[float],
    metrics: Optional[Dict[str, Any]],
) -> None:
    """Render the interactive visual analytics tabs and approved analysis charts."""
    st.subheader("Visual Analytics & Model Insights")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Prediction & Input Deviation",
            "Live Sensor Distributions",
            "Dataset Overview & Correlations",
            "Model Metrics & EDA Charts",
        ]
    )

    with tab1:
        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            if last_probability is not None:
                fig_prob = _plot_probability_bar_chart(last_probability)
                st.pyplot(fig_prob)
                plt.close(fig_prob)
            else:
                st.info("Click **Predict Machine Failure** to generate the Current Failure Probability chart.")
        with col_b:
            if df is not None:
                fig_div = _plot_inputs_vs_normal_reference(df, inputs)
                st.pyplot(fig_div)
                plt.close(fig_div)
            else:
                st.warning("Dataset `data/ai4i2020.csv` not found for reference comparison.")

    with tab2:
        if df is not None:
            fig_hist = _plot_feature_histograms_with_input(df, inputs)
            st.pyplot(fig_hist)
            plt.close(fig_hist)

            fig_box = _plot_healthy_vs_failed_boxplots(df, inputs)
            st.pyplot(fig_box)
            plt.close(fig_box)
        else:
            st.warning("Dataset `data/ai4i2020.csv` not found for distribution charts.")

    with tab3:
        if df is not None:
            fig_overview = _plot_failure_overview(df)
            st.pyplot(fig_overview)
            plt.close(fig_overview)

            fig_corr = _plot_correlation_heatmap(df)
            st.pyplot(fig_corr)
            plt.close(fig_corr)
        else:
            st.warning("Dataset `data/ai4i2020.csv` not found for overview and correlation charts.")

    with tab4:
        if metrics:
            st.markdown("#### Random Forest Evaluation Metrics (Test Set)")
            m_cols = st.columns(5)
            m_cols[0].metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
            m_cols[1].metric("Precision", f"{metrics['precision'] * 100:.2f}%")
            m_cols[2].metric("Recall", f"{metrics['recall'] * 100:.2f}%")
            m_cols[3].metric("F1-Score", f"{metrics['f1_score'] * 100:.2f}%")
            m_cols[4].metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

            cm = metrics.get("confusion_matrix")
            fi = metrics.get("feature_importance", {})
            cm_col, fi_col = st.columns(2, gap="large")
            with cm_col:
                if cm:
                    st.markdown("**Confusion Matrix (Test Set)**")
                    cm_df = pd.DataFrame(
                        cm,
                        index=["Actual Normal (0)", "Actual Failure (1)"],
                        columns=["Predicted Normal (0)", "Predicted Failure (1)"],
                    )
                    st.dataframe(cm_df, use_container_width=True)
            with fi_col:
                if fi:
                    st.markdown("**Feature Importance**")
                    fi_df = pd.DataFrame(
                        {"Feature": list(fi.keys()), "Importance": list(fi.values())}
                    ).sort_values("Importance", ascending=True)
                    fig_fi, ax_fi = plt.subplots(figsize=(6, 3.2))
                    ax_fi.barh(fi_df["Feature"], fi_df["Importance"], color="#38bdf8")
                    ax_fi.set_xlabel("Importance")
                    ax_fi.grid(axis="x", linestyle="--", alpha=0.4)
                    fig_fi.tight_layout()
                    st.pyplot(fig_fi)
                    plt.close(fig_fi)
            st.divider()

        _render_charts_section(ASSETS_DIR)


def _get_chart_paths(assets_dir: Path) -> List[Path]:
    """Return sorted paths to approved image charts stored in assets/."""
    if not assets_dir.is_dir():
        return []
    return sorted(
        path
        for path in assets_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_CHART_EXTENSIONS
    )


def _format_chart_title(chart_path: Path) -> str:
    """Convert a chart filename stem into a readable display caption."""
    return chart_path.stem.replace("_", " ").replace("-", " ").strip().title()


def _render_charts_section(assets_dir: Path) -> None:
    """Display approved analysis charts from assets/ when available."""
    st.subheader("Approved Analysis Charts")
    chart_paths = _get_chart_paths(assets_dir)

    if not chart_paths:
        st.info(
            "No approved analysis charts are available in `assets/` yet. "
            "When verified charts (`.png`, `.jpg`, `.jpeg`, `.webp`) are placed in "
            "the `assets/` folder, they will appear here automatically."
        )
        return

    for idx in range(0, len(chart_paths), 2):
        row_charts = chart_paths[idx : idx + 2]
        cols = st.columns(2)
        for col, chart_path in zip(cols, row_charts):
            with col:
                try:
                    st.image(str(chart_path), caption=_format_chart_title(chart_path))
                except Exception as exc:
                    st.warning(f"Could not display chart `{chart_path.name}`: {exc}")


def main() -> None:
    """Configure and render the PredictX AI Streamlit dashboard."""
    st.set_page_config(
        page_title="PredictX AI — Predictive Maintenance",
        page_icon="⚙️",
        layout="wide",
    )
    _inject_custom_css()

    predict_fn, model, readiness_error = _get_ready_predictor()
    model_ready = readiness_error is None and predict_fn is not None and model is not None

    _render_hero_header(model_ready=model_ready)

    if readiness_error is not None:
        st.warning(readiness_error)

    left_col, right_col = st.columns([1.1, 1.0], gap="large")

    with left_col:
        inputs = _render_feature_inputs()
        st.write("")
        predict_clicked = st.button(
            "Predict Machine Failure",
            type="primary",
            disabled=not model_ready,
        )

    if predict_clicked and model_ready and predict_fn is not None:
        try:
            st.session_state["last_result"] = predict_fn(
                machine_type=inputs["machine_type"],
                air_temperature=inputs["air_temperature"],
                process_temperature=inputs["process_temperature"],
                rotational_speed=inputs["rotational_speed"],
                torque=inputs["torque"],
                tool_wear=inputs["tool_wear"],
                model=model,
            )
            st.session_state["last_prediction_error"] = None
        except Exception as exc:
            st.session_state["last_result"] = None
            st.session_state["last_prediction_error"] = f"Prediction could not be completed: {exc}"

    last_probability: Optional[float] = None
    with right_col:
        st.subheader("Prediction & Risk Assessment")
        pred_error = st.session_state.get("last_prediction_error")
        last_result = st.session_state.get("last_result")
        if pred_error:
            st.error(pred_error)
        elif last_result is not None:
            last_probability = _render_prediction_result(last_result)
        else:
            _render_result_placeholder(model_ready=model_ready)

    st.divider()
    df = _load_dataset(DATA_PATH)
    metrics = _load_metrics(METRICS_PATH)
    _render_visual_analytics(
        df=df,
        inputs=inputs,
        last_probability=last_probability,
        metrics=metrics,
    )


if __name__ == "__main__":
    main()
