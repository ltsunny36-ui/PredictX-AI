
"""Training and evaluation pipeline for the PredictX AI Random Forest model."""

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import FEATURE_COLUMNS, prepare_data

DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


def train_model(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> Dict[str, Any]:
    """Train, evaluate, and persist the Random Forest predictive maintenance pipeline."""
    X_train, X_test, y_train, y_test = prepare_data(file_path=str(data_path))

    preprocessor = ColumnTransformer(
        transformers=[
            ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
            ("numeric", "passthrough", FEATURE_COLUMNS[1:]),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    feature_names = list(model.named_steps["preprocessor"].get_feature_names_out())
    importances = model.named_steps["classifier"].feature_importances_
    feature_importance = {
        name.replace("type__", "").replace("numeric__", ""): round(float(score), 4)
        for name, score in sorted(
            zip(feature_names, importances), key=lambda item: item[1], reverse=True
        )
    }

    metrics: Dict[str, Any] = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_failures": int(y_train.sum()),
        "test_failures": int(y_test.sum()),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "feature_importance": feature_importance,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=" * 60)
    print("PredictX AI - Model Training & Evaluation Summary")
    print("=" * 60)
    print(f"Train samples: {metrics['train_samples']} (failures: {metrics['train_failures']})")
    print(f"Test samples:  {metrics['test_samples']} (failures: {metrics['test_failures']})")
    print(f"Accuracy:      {metrics['accuracy']:.4f}")
    print(f"Precision:     {metrics['precision']:.4f}")
    print(f"Recall:        {metrics['recall']:.4f}")
    print(f"F1-score:      {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:       {metrics['roc_auc']:.4f}")
    print("\nConfusion Matrix (rows=actual [0,1], cols=predicted [0,1]):")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"Model saved to:   {model_path} ({model_path.stat().st_size:,} bytes)")
    print(f"Metrics saved to: {metrics_path}")
    return metrics


if __name__ == "__main__":
    train_model()
