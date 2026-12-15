# PredictX AI — Project Specification

## 1. Project Objective
PredictX AI is a beginner-friendly machine learning application built by a 4-member team using Google Antigravity. Its goal is to predict whether an industrial machine is likely to experience a failure (`Machine failure`) based on six operating condition inputs, and present predictions through a simple Streamlit web dashboard.

## 2. Dataset
- **Source:** UCI AI4I 2020 Predictive Maintenance Dataset
- **Local File Path:** `data/ai4i2020.csv`
- **Scope:** Only the six specified input features and the target column (`Machine failure`) will be used for modeling. Non-feature identifiers and failure-mode sub-columns in the raw CSV will be excluded during data preparation to prevent data leakage.
- **Note on Metrics:** Dataset statistics and model evaluation metrics (such as accuracy, precision, recall, F1-score, and confusion matrix) will be recorded strictly from actual training/evaluation runs once the code is executed.

## 3. Features & Target

### Input Features (6)
| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `Type` | Categorical (`L`, `M`, `H`) | Product/machine quality variant |
| `Air temperature [K]` | Numeric (`float`) | Ambient air temperature in Kelvin |
| `Process temperature [K]` | Numeric (`float`) | Process temperature in Kelvin |
| `Rotational speed [rpm]` | Numeric (`int` / `float`) | Rotational speed in revolutions per minute |
| `Torque [Nm]` | Numeric (`float`) | Torque in Newton-meters |
| `Tool wear [min]` | Numeric (`int` / `float`) | Tool wear duration in minutes |

### Target Column (1)
| Column Name | Type | Values |
| :--- | :--- | :--- |
| `Machine failure` | Binary (`int`) | `0` = No failure, `1` = Machine failure |

## 4. Technology Stack
- **Language:** Python
- **Data Manipulation:** `pandas`, `NumPy`
- **Machine Learning:** `scikit-learn` (`RandomForestClassifier`, `Pipeline`, `ColumnTransformer`, `OneHotEncoder`, train/test split & evaluation metrics)
- **Model Persistence:** `joblib`
- **Dashboard UI:** `Streamlit`

## 5. Folder Structure
```text
PredictX-AI/
├── data/
│   └── ai4i2020.csv          # UCI AI4I 2020 dataset CSV
├── models/
│   └── model.joblib          # Saved scikit-learn Pipeline (preprocessing + Random Forest)
├── src/
│   ├── __init__.py           # Makes src importable as a Python package
│   ├── data_prep.py          # Load CSV, select 6 features & target, validate, train/test split
│   ├── train.py              # Build Pipeline, train RandomForestClassifier, evaluate, save model.joblib
│   └── predict.py            # Load model.joblib and run inference on single-row inputs
├── app.py                    # Streamlit dashboard entry point (`streamlit run app.py`)
├── requirements.txt          # Python package dependencies
├── PROJECT_SPEC.md           # This specification document
└── README.md                 # Project overview and local run instructions
```

## 6. Model-to-Streamlit Communication Contract
The ML model and Streamlit dashboard communicate **in-process via a shared `joblib` artifact and a single-row `pandas.DataFrame` schema**, without extra servers or APIs:

1. **Single Bundled Artifact (`models/model.joblib`):**
   - `src/train.py` wraps preprocessing (`OneHotEncoder` for `Type`, passthrough for the 5 numeric features via `ColumnTransformer`) and `RandomForestClassifier` inside a single `scikit-learn` `Pipeline`.
   - The entire `Pipeline` is saved with `joblib.dump(pipeline, "models/model.joblib")`. Because preprocessing is inside the pipeline, the dashboard never needs a separate encoder file.

2. **Cached Model Loading (`app.py` -> `src/predict.py`):**
   - `app.py` loads the model once through a cached function (`@st.cache_resource`) calling `load_model()` in `src/predict.py`, which runs `joblib.load("models/model.joblib")`.
   - If `models/model.joblib` does not exist yet, the dashboard displays a clear error instructing the user to run `src/train.py` first.

3. **Input Contract (Streamlit -> `src/predict.py` -> `Pipeline`):**
   - The Streamlit UI collects the 6 inputs using widgets matching each feature's valid type (`selectbox` for `Type`, `number_input` for the 5 numeric features).
   - When the user clicks **Predict**, `app.py` passes the values to `predict_failure(...)` in `src/predict.py`.
   - `predict_failure(...)` constructs a 1-row `pandas.DataFrame` with the **exact column names and order** used during training:
     `["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]`.

4. **Inference & Output Contract (`Pipeline` -> `src/predict.py` -> Streamlit):**
   - `src/predict.py` calls `pipeline.predict(input_df)[0]` for the binary class (`0` or `1`) and `pipeline.predict_proba(input_df)[0][1]` for the failure probability (`0.0` to `1.0`).
   - It returns a plain Python dictionary:
     ```python
     {
         "prediction": int,            # 0 (No Failure) or 1 (Failure)
         "failure_probability": float  # Probability of class 1 in [0.0, 1.0]
     }
     ```
   - `app.py` reads this dictionary and renders the predicted machine status (`No Failure` vs. `Machine Failure Predicted`) and the failure probability percentage.

## 7. Team Responsibilities (4 Members)

| Member | Role | Owned Files | Core Responsibilities |
| :--- | :--- | :--- | :--- |
| **Member 1** | Data & Feature Lead | `data/ai4i2020.csv`, `src/data_prep.py` | Place the UCI AI4I 2020 CSV in `data/`, verify column names and data types, handle any missing values, isolate strictly the 6 input features and `Machine failure` target, and implement the train/test split function. |
| **Member 2** | ML Model & Training Lead | `src/train.py`, `models/model.joblib` | Build the scikit-learn `Pipeline` (`ColumnTransformer` + `RandomForestClassifier`), train the model, evaluate it on the test set (printing actual observed metrics), and save the trained pipeline to `models/model.joblib` using `joblib`. |
| **Member 3** | Inference & Integration Lead | `src/predict.py`, `requirements.txt` | Define `requirements.txt` with pinned/clean dependencies, implement `load_model()` and `predict_failure()` in `src/predict.py` enforcing the exact 6-column `DataFrame` contract, and verify inference works independently before UI integration. |
| **Member 4** | Dashboard & Docs Lead | `app.py`, `README.md` | Build the Streamlit dashboard (`app.py`) with input controls for the 6 features, cached model loading, a Predict button, clear result/probability display, and update `README.md` with step-by-step setup, training, and launch commands. |
