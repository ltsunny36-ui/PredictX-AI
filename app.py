"""Streamlit dashboard for PredictX AI predictive maintenance."""

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SUPPORTED_CHART_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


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
            "Train and save the model first so the dashboard can run predictions. "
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
based on six operating conditions from the UCI AI4I 2020 Predictive Maintenance Dataset.
</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def _render_feature_inputs() -> Dict[str, Any]:
    """Render organized input controls for the six approved operating features."""
    st.subheader("Operating Conditions")
    st.caption("Adjust the six approved inputs matching `PROJECT_SPEC.md`.")

    st.markdown('<div class="px-group-label">Machine Profile</div>', unsafe_allow_html=True)
    machine_type = st.selectbox(
        "Type",
        options=["L", "M", "H"],
        index=1,
        help="Product/machine quality variant: L (Low), M (Medium), or H (High).",
    )

    st.markdown('<div class="px-group-label">Thermal Conditions</div>', unsafe_allow_html=True)
    temp_col_1, temp_col_2 = st.columns(2)
    with temp_col_1:
        air_temperature = st.number_input(
            "Air temperature [K]",
            min_value=0.0,
            value=300.0,
            step=0.1,
            format="%.1f",
            help="Ambient air temperature in Kelvin.",
        )
    with temp_col_2:
        process_temperature = st.number_input(
            "Process temperature [K]",
            min_value=0.0,
            value=310.0,
            step=0.1,
            format="%.1f",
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
            value=1500.0,
            step=10.0,
            format="%.0f",
            help="Rotational speed in revolutions per minute (rpm).",
        )
    with mech_col_2:
        torque = st.number_input(
            "Torque [Nm]",
            min_value=0.0,
            value=40.0,
            step=0.5,
            format="%.1f",
            help="Torque in Newton-meters (Nm).",
        )

    tool_wear = st.number_input(
        "Tool wear [min]",
        min_value=0.0,
        value=100.0,
        step=1.0,
        format="%.0f",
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


def _render_prediction_result(result: Dict[str, Any]) -> None:
    """Display the predicted status, failure probability gauge, and explanation."""
    if not isinstance(result, dict) or (
        "prediction" not in result or "failure_probability" not in result
    ):
        st.error(
            "Unexpected response format from `predict_failure`. "
            "Expected keys `'prediction'` and `'failure_probability'`."
        )
        return

    prediction = int(result["prediction"])
    failure_probability = float(result["failure_probability"])
    if not math.isfinite(failure_probability):
        st.error("Model returned a non-finite failure probability score.")
        return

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

    with right_col:
        st.subheader("Prediction & Risk Assessment")
        if predict_clicked and model_ready and predict_fn is not None:
            try:
                result = predict_fn(
                    machine_type=inputs["machine_type"],
                    air_temperature=inputs["air_temperature"],
                    process_temperature=inputs["process_temperature"],
                    rotational_speed=inputs["rotational_speed"],
                    torque=inputs["torque"],
                    tool_wear=inputs["tool_wear"],
                    model=model,
                )
                _render_prediction_result(result)
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")
        else:
            _render_result_placeholder(model_ready=model_ready)

    st.divider()
    _render_charts_section(ASSETS_DIR)


if __name__ == "__main__":
    main()
