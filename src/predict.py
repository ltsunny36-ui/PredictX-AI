"""Inference helper for the PredictX AI Random Forest predictive maintenance model."""

import math
from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib
import pandas as pd

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

VALID_TYPES = ("L", "M", "H")
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"


def load_model(model_path: Optional[Union[str, Path]] = DEFAULT_MODEL_PATH) -> Any:
    """Load the trained scikit-learn Pipeline saved with Joblib.

    Args:
        model_path: Path to the saved `.joblib` model file. Defaults to `models/model.joblib`.

    Returns:
        The loaded scikit-learn Pipeline object.

    Raises:
        FileNotFoundError: If the model file does not exist yet.
        RuntimeError: If loading the model file fails or the artifact is invalid.
    """
    path = DEFAULT_MODEL_PATH if model_path is None else Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. "
            "Train the model first (e.g., run notebooks/PredictX_Model.ipynb) "
            "to generate models/model.joblib."
        )

    try:
        loaded = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from '{path}': {exc}") from exc

    if not (hasattr(loaded, "predict") and hasattr(loaded, "predict_proba")):
        raise RuntimeError(
            f"Loaded object from '{path}' is not a valid classifier pipeline "
            "(missing 'predict' or 'predict_proba')."
        )
    return loaded


def _validate_numeric(name: str, value: float, allow_zero: bool = True) -> float:
    """Convert a numeric input to a finite float within physical bounds."""
    if isinstance(value, bool):
        raise ValueError(f"'{name}' must be a valid number, got boolean {value!r}.")

    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be a valid number, got {value!r}.") from exc

    if not math.isfinite(numeric_value):
        raise ValueError(f"'{name}' must be a finite number, got {value!r}.")

    if allow_zero and numeric_value < 0:
        raise ValueError(f"'{name}' cannot be negative, got {numeric_value}.")
    if not allow_zero and numeric_value <= 0:
        raise ValueError(f"'{name}' must be greater than 0, got {numeric_value}.")
    return numeric_value


def predict_failure(
    machine_type: str,
    air_temperature: float,
    process_temperature: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    model: Optional[Any] = None,
) -> Dict[str, Union[int, float]]:
    """Predict machine failure and probability from the six operating condition features.

    Args:
        machine_type: Machine/product quality variant ('L', 'M', or 'H').
        air_temperature: Ambient air temperature in Kelvin ('Air temperature [K]').
        process_temperature: Process temperature in Kelvin ('Process temperature [K]').
        rotational_speed: Rotational speed in rpm ('Rotational speed [rpm]').
        torque: Torque in Nm ('Torque [Nm]').
        tool_wear: Tool wear in minutes ('Tool wear [min]').
        model: Optional pre-loaded scikit-learn Pipeline (for caching in Streamlit).
            If None, loads the default model from `models/model.joblib`.

    Returns:
        Dictionary matching the PROJECT_SPEC.md output contract:
        {
            "prediction": int,            # 0 (No Failure) or 1 (Failure)
            "failure_probability": float  # Probability of class 1 in [0.0, 1.0]
        }

    Raises:
        ValueError: If any input feature is invalid.
        FileNotFoundError: If `model` is None and the model artifact is missing.
    """
    if not isinstance(machine_type, str):
        raise ValueError(f"'Type' must be a string in {VALID_TYPES}, got {machine_type!r}.")

    normalized_type = machine_type.strip().upper()
    if normalized_type not in VALID_TYPES:
        raise ValueError(
            f"Invalid 'Type' value {machine_type!r}. Expected one of {VALID_TYPES}."
        )

    validated_row = [
        normalized_type,
        _validate_numeric("Air temperature [K]", air_temperature, allow_zero=False),
        _validate_numeric("Process temperature [K]", process_temperature, allow_zero=False),
        _validate_numeric("Rotational speed [rpm]", rotational_speed),
        _validate_numeric("Torque [Nm]", torque),
        _validate_numeric("Tool wear [min]", tool_wear),
    ]

    pipeline = load_model() if model is None else model
    if not (hasattr(pipeline, "predict") and hasattr(pipeline, "predict_proba")):
        raise ValueError(
            "Provided 'model' must be a trained classifier pipeline with 'predict' and 'predict_proba'."
        )

    input_df = pd.DataFrame([validated_row], columns=FEATURE_COLUMNS)

    prediction = int(pipeline.predict(input_df)[0])
    probabilities = pipeline.predict_proba(input_df)[0]

    failure_class_index = 1 if len(probabilities) > 1 else 0
    if hasattr(pipeline, "classes_"):
        classes = list(pipeline.classes_)
        if 1 in classes:
            failure_class_index = classes.index(1)

    failure_probability = float(probabilities[failure_class_index])
    return {
        "prediction": prediction,
        "failure_probability": failure_probability,
    }
