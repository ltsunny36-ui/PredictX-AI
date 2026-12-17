# PredictX AI — Industrial Predictive Maintenance

PredictX AI is an end-to-end machine learning web application built on the **UCI AI4I 2020 Predictive Maintenance Dataset**. It predicts whether an industrial machine is likely to experience a failure (`Machine failure`) from six operating conditions and presents predictions alongside interactive visual analytics in a **Streamlit** dashboard.

---

## Project Architecture & Team Integration

```text
PredictX-AI/
├── data/
│   └── ai4i2020.csv              # UCI AI4I 2020 dataset (Member 1)
├── src/
│   ├── __init__.py               # Package initializer
│   ├── data_prep.py              # Dataset loading, validation & stratified split (Member 1)
│   ├── train.py                  # Pipeline training, evaluation & model persistence (Member 1/2)
│   └── predict.py                # Model loading & single-row inference contract (Member 1/3)
├── models/
│   ├── model.joblib              # Trained scikit-learn Pipeline (OneHotEncoder + RandomForestClassifier)
│   └── metrics.json              # Observed test-set evaluation metrics & feature importances
├── analysis/
│   ├── analysis.py               # Exploratory Data Analysis script (Member 2)
│   ├── analysis_summary.md       # Generated EDA summary report
│   └── charts/                   # Generated EDA PNG charts (01–05)
├── assets/                       # Approved EDA charts displayed in the dashboard
├── notebooks/
│   └── PredictX_Model.ipynb      # Interactive model training & evaluation notebook
├── app.py                        # Streamlit dashboard & live visual analytics (Member 3/4)
├── requirements.txt              # Python package dependencies
├── PROJECT_SPEC.md               # Architecture & contract specification
└── README.md                     # Setup, execution, and visual analytics guide
```

---

## Quick Start (Step by Step)

1. **Create and activate a virtual environment, then install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Run Exploratory Data Analysis (optional — regenerates `analysis/charts/` & `analysis/analysis_summary.md`):**
   ```powershell
   python analysis/analysis.py
   ```

3. **Train and evaluate the Random Forest model (generates `models/model.joblib` & `models/metrics.json`):**
   ```powershell
   python src/train.py
   ```

4. **Launch the Streamlit dashboard:**
   ```powershell
   streamlit run app.py
   ```

---

## Understanding the Visual Analytics in PredictX AI

PredictX AI uses interactive and static visualizations to help users understand machine operating conditions, identify unusual patterns, and interpret machine failure predictions.

### 1. Current Failure Probability
**Graph Type:** Horizontal Bar Chart  
Displays the model's predicted probabilities for `No Failure (0)` and `Machine Failure (1)` summing to 100%.

### 2. Current Inputs vs. Normal Reference
**Graph Type:** Diverging Bar Chart  
Compares the user's current operating parameters against the average values of non-failing machines in the dataset (`0%` = normal reference average).

### 3. Failure Distribution and Failure Rate by Type
**Graph Type:** Vertical Bar Charts  
Summarizes healthy vs. failed machine counts and failure rates across machine quality types `L`, `M`, and `H`.

### 4. Feature Histograms
**Graph Type:** Histograms with Live Input Marker  
Shows historical sensor distributions with a red dashed line indicating the user's current input.

### 5. Healthy vs. Failed Boxplots
**Graph Type:** Boxplots with Live Input Marker  
Compares operating parameter distributions between healthy (`0`) and failed (`1`) machines alongside the current user input.

### 6. Correlation Heatmap
**Graph Type:** Correlation Heatmap  
Displays Pearson correlations between numeric sensor features and `Machine failure`.
