"""Loading and cleaning of the Pima Indians Diabetes dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    FEATURES,
    PIMA_CSV,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    ZERO_AS_MISSING,
)


def load_raw(path=PIMA_CSV) -> pd.DataFrame:
    """Read the dataset exactly as distributed, with no cleaning applied."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing expected columns: {sorted(missing)}")
    return df


def mark_impossible_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Replace physiologically impossible zeros with NaN.

    A glucose, blood pressure, skin thickness, insulin or BMI reading of 0 means
    "not measured", not "measured as zero". Leaving those zeros in place drags the
    column means toward zero and teaches the model a pattern that does not exist.
    They are converted to NaN here so the imputer in the pipeline can handle them
    on both training and prediction data.
    """
    out = df.copy()
    out[ZERO_AS_MISSING] = out[ZERO_AS_MISSING].replace(0, np.nan)
    return out


def missingness_report(df: pd.DataFrame) -> pd.Series:
    """Percentage of missing values per column, highest first."""
    return (df.isna().mean() * 100).sort_values(ascending=False).round(2)


def load_splits(path=PIMA_CSV, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Return a stratified train/test split of the cleaned dataset.

    Cleaning stops at converting impossible zeros to NaN. Imputation and scaling
    live inside the model pipeline so their parameters are learned from the
    training fold only, which keeps test statistics from leaking into training.
    """
    df = mark_impossible_zeros(load_raw(path))
    X = df[FEATURES]
    y = df[TARGET].astype(int)
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
