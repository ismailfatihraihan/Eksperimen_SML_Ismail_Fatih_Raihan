"""Automated preprocessing for the breast cancer classification dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "breast_cancer_raw"
RAW_PATH = RAW_DIR / "breast_cancer.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "breast_cancer_preprocessing"
TARGET_COLUMN = "diagnosis"
RANDOM_STATE = 42


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = (
        frame.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    return frame


def create_raw_dataset(raw_path: Path = RAW_PATH) -> Path:
    """Create a CSV raw dataset from scikit-learn's bundled data."""
    dataset = load_breast_cancer(as_frame=True)
    frame = dataset.frame.copy()
    frame = normalize_columns(frame)
    frame = frame.rename(columns={"target": TARGET_COLUMN})
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].map({0: "malignant", 1: "benign"})

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(raw_path, index=False)
    return raw_path


def load_raw_data(raw_path: Path = RAW_PATH, create_if_missing: bool = True) -> pd.DataFrame:
    if not raw_path.exists():
        if not create_if_missing:
            raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
        create_raw_dataset(raw_path)

    return pd.read_csv(raw_path)


def preprocess_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    frame = normalize_columns(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)

    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' is missing from raw data")

    features = frame.drop(columns=[TARGET_COLUMN])
    target = frame[TARGET_COLUMN].map({"malignant": 0, "benign": 1})

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    x_train_prepared = scaler.fit_transform(imputer.fit_transform(x_train))
    x_test_prepared = scaler.transform(imputer.transform(x_test))

    train_frame = pd.DataFrame(x_train_prepared, columns=features.columns)
    train_frame[TARGET_COLUMN] = y_train.to_numpy()

    test_frame = pd.DataFrame(x_test_prepared, columns=features.columns)
    test_frame[TARGET_COLUMN] = y_test.to_numpy()

    full_frame = pd.concat([train_frame, test_frame], ignore_index=True)

    metadata = {
        "dataset": "sklearn breast cancer wisconsin",
        "target_column": TARGET_COLUMN,
        "target_mapping": {"malignant": 0, "benign": 1},
        "random_state": RANDOM_STATE,
        "train_rows": int(train_frame.shape[0]),
        "test_rows": int(test_frame.shape[0]),
        "feature_count": int(features.shape[1]),
        "features": list(features.columns),
        "preprocessing_steps": [
            "normalize column names",
            "drop duplicate rows",
            "median imputation",
            "standard scaling",
            "stratified train/test split",
        ],
    }
    return train_frame, test_frame, full_frame, metadata


def save_outputs(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    full_frame: pd.DataFrame,
    metadata: dict,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "train": output_dir / "train.csv",
        "test": output_dir / "test.csv",
        "full": output_dir / "breast_cancer_preprocessed.csv",
        "metadata": output_dir / "metadata.json",
    }

    train_frame.to_csv(paths["train"], index=False)
    test_frame.to_csv(paths["test"], index=False)
    full_frame.to_csv(paths["full"], index=False)
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return paths


def run_preprocessing(raw_path: Path = RAW_PATH, output_dir: Path = OUTPUT_DIR) -> dict[str, Path]:
    raw_frame = load_raw_data(raw_path)
    train_frame, test_frame, full_frame, metadata = preprocess_data(raw_frame)
    return save_outputs(train_frame, test_frame, full_frame, metadata, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess breast cancer dataset.")
    parser.add_argument("--raw-path", type=Path, default=RAW_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_paths = run_preprocessing(args.raw_path, args.output_dir)
    for name, path in output_paths.items():
        print(f"{name}: {path}")

