"""Automated preprocessing pipeline for Telco Customer Churn dataset.

Converts the manual preprocessing stages explored in
`Eksperimen_Akhmad-Hidayat.ipynb` into reusable Python functions that output
train/test/full datasets ready for model training.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COL = "Churn"


def load_dataset(raw_path: Path) -> pd.DataFrame:
    """Load raw CSV dataset from disk."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {raw_path}")
    return pd.read_csv(raw_path)


def handle_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop ID column, coerce TotalCharges to numeric, impute median, drop duplicates."""
    cleaned = df.copy()
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["customerID"])

    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    median_total_charges = cleaned["TotalCharges"].median()
    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(median_total_charges)

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def handle_outliers(
    df: pd.DataFrame, numeric_cols: list[str] | None = None
) -> pd.DataFrame:
    """Cap outliers on numerical features using the IQR method."""
    cols = numeric_cols or NUMERIC_COLS
    capped = df.copy()
    for col in cols:
        q1 = capped[col].quantile(0.25)
        q3 = capped[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        capped[col] = capped[col].clip(lower=lower_bound, upper=upper_bound)
    return capped


def bin_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create tenure_group feature via domain-based binning."""
    binned = df.copy()
    binned["tenure_group"] = pd.cut(
        binned["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"],
    )
    return binned


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode target label and one-hot encode categorical predictors."""
    encoded = df.copy()
    encoded[TARGET_COL] = encoded[TARGET_COL].map({"Yes": 1, "No": 0}).astype(int)

    categorical_cols = [
        col
        for col in encoded.select_dtypes(include=["object", "category"]).columns
        if col != TARGET_COL
    ]
    encoded = pd.get_dummies(
        encoded, columns=categorical_cols, drop_first=True, dtype=int
    )
    encoded.columns = [
        col.replace(" ", "_").replace("(", "").replace(")", "")
        for col in encoded.columns
    ]
    return encoded


def split_and_scale(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform stratified train/test split and fit StandardScaler on training features."""
    cols = numeric_cols or NUMERIC_COLS
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    scaler = StandardScaler()
    X_train[cols] = scaler.fit_transform(X_train[cols])
    X_test[cols] = scaler.transform(X_test[cols])

    train_df = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
    test_df = pd.concat([X_test, y_test], axis=1).reset_index(drop=True)
    full_df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)
    return train_df, test_df, full_df


def preprocess_data(
    raw_path: Path,
    output_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full preprocessing pipeline and persist CSV outputs."""
    df = load_dataset(raw_path)
    df = handle_missing_and_duplicates(df)
    df = handle_outliers(df)
    df = bin_features(df)
    df = encode_features(df)
    train_df, test_df, full_df = split_and_scale(
        df, test_size=test_size, random_state=random_state
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train_data.csv", index=False)
    test_df.to_csv(output_dir / "test_data.csv", index=False)
    full_df.to_csv(output_dir / "telco_churn_preprocessed.csv", index=False)

    print(f"Preprocessed files saved to: {output_dir}")
    print(f"  - train_data.csv              : {train_df.shape}")
    print(f"  - test_data.csv               : {test_df.shape}")
    print(f"  - telco_churn_preprocessed.csv: {full_df.shape}")
    print(f"  - Remaining missing values    : {int(full_df.isna().sum().sum())}")
    return train_df, test_df, full_df


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_raw = script_dir.parent / "telco_churn_raw" / "Telco-Customer-Churn.csv"
    default_out = script_dir / "telco_churn_preprocessing"

    parser = argparse.ArgumentParser(
        description="Automated preprocessing for Telco Customer Churn dataset."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=default_raw,
        help="Path to raw Telco Customer Churn CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_out,
        help="Directory to store preprocessed CSV datasets.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of dataset reserved for testing.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for stratified train/test split.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_data(
        raw_path=args.raw_path,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
