
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

TARGET_COLUMN = "Machine failure"

def load_and_validate_data(file_path="data/ai4i2020.csv"):
    df = pd.read_csv(file_path)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    df = df[required_columns].copy()

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    return df

def prepare_data(file_path="data/ai4i2020.csv", test_size=0.2, random_state=42):
    df = load_and_validate_data(file_path)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
