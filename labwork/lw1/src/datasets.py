"""Self-contained dataset loading, cleaning, and encoding utilities for Labwork 1."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
CKD_PATH = REPO_ROOT / "dataset" / "kidney_disease" / "kidney_disease.csv"
ULC_DIR = REPO_ROOT / "dataset" / "urban+land+cover"

CKD_NUMERIC_COLS = [
    "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wc", "rc",
]

CKD_CATEGORICAL_COLS = [
    "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane",
]

CKD_BINARY_MAPS = {
    "rbc": {"normal": 0, "abnormal": 1},
    "pc": {"normal": 0, "abnormal": 1},
    "pcc": {"notpresent": 0, "present": 1},
    "ba": {"notpresent": 0, "present": 1},
    "htn": {"no": 0, "yes": 1},
    "dm": {"no": 0, "yes": 1},
    "cad": {"no": 0, "yes": 1},
    "appet": {"good": 0, "poor": 1},
    "pe": {"no": 0, "yes": 1},
    "ane": {"no": 0, "yes": 1},
}


def load_ckd_raw(path: str | Path = CKD_PATH) -> pd.DataFrame:
    """Load the raw CKD CSV as strings without stripping to preserve raw artifacts."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_ckd(
    df_raw: pd.DataFrame,
    fix_impossible_values: bool = True,
    impute: bool = True,
) -> pd.DataFrame:
    """Clean CKD dataset: strip whitespace, unify missing tokens, drop id, fix errors, impute."""
    df = df_raw.copy()
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({"": np.nan, "?": np.nan, "nan": np.nan})

    if "id" in df.columns:
        df = df.drop(columns=["id"])

    for col in CKD_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if fix_impossible_values:
        # Physiologically impossible human serum values (likely decimal entry errors)
        df.loc[df["sod"] < 50, "sod"] = np.nan
        df.loc[df["pot"] > 15, "pot"] = np.nan

    if impute:
        for col in CKD_NUMERIC_COLS:
            df[col] = df[col].fillna(df[col].median())
        for col in CKD_CATEGORICAL_COLS:
            df[col] = df[col].fillna(df[col].mode(dropna=True)[0])

    return df


def encode_ckd(df_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Encode cleaned CKD features to numeric matrix X (24 features) and binary target y."""
    X = df_clean[CKD_NUMERIC_COLS + CKD_CATEGORICAL_COLS].copy()
    for col, mapping in CKD_BINARY_MAPS.items():
        X[col] = X[col].map(mapping).astype(float)
    y = df_clean["classification"].copy()
    return X, y


def load_ulc_raw(
    ulc_dir: str | Path = ULC_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw Urban Land Cover training and testing CSV files."""
    ulc_path = Path(ulc_dir)
    df_train = pd.read_csv(ulc_path / "training.csv")
    df_test = pd.read_csv(ulc_path / "testing.csv")
    return df_train, df_test


def integrate_and_clean_ulc(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
) -> pd.DataFrame:
    """Integrate Urban Land Cover train/test tables, strip labels, and deduplicate."""
    df = pd.concat([df_train, df_test], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df["class"] = df["class"].astype(str).str.strip()
    df = df.drop_duplicates().reset_index(drop=True)
    return df
