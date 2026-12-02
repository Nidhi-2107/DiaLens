from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age"
]
TARGET_ALIASES = ["Outcome", "outcome", "target", "Target", "class", "Class", "diabetes", "Diabetes", "label", "Label"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

class DataValidationError(ValueError):
    pass

def find_target_column(df: pd.DataFrame) -> str:
    for col in TARGET_ALIASES:
        if col in df.columns:
            return col
    lowered = {str(c).strip().lower(): c for c in df.columns}
    for name in ["outcome", "target", "class", "diabetes", "label"]:
        if name in lowered:
            return lowered[name]
    raise DataValidationError(
        "Could not identify the target column. Expected a column named Outcome, target, class, diabetes, or label."
    )

def validate_dataset(raw: pd.DataFrame):
    if raw is None or raw.empty:
        raise DataValidationError("The dataset is empty.")
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    # Standardize known feature names case-insensitively.
    mapping = {str(c).strip().lower(): c for c in df.columns}
    rename = {}
    for feature in FEATURES:
        source = mapping.get(feature.lower())
        if source is not None and source != feature:
            rename[source] = feature
    df = df.rename(columns=rename)

    target_col = find_target_column(df)
    if target_col != "Outcome":
        df = df.rename(columns={target_col: "Outcome"})

    missing_features = [f for f in FEATURES if f not in df.columns]
    if missing_features:
        # Accept reordered/aliased CSVs only when all expected features are present.
        raise DataValidationError(
            "Missing required Pima features: " + ", ".join(missing_features) +
            ". Use the Pima Indians Diabetes CSV with its eight expected input columns."
        )

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Target conversion is intentionally strict; no arbitrary class remapping.
    original_target = df["Outcome"].copy()
    df["Outcome"] = pd.to_numeric(df["Outcome"], errors="coerce")
    if df["Outcome"].isna().any():
        bad = original_target[df["Outcome"].isna()].astype(str).unique()[:5]
        raise DataValidationError(f"Target contains missing/non-numeric labels, for example: {list(bad)}. Target must be 0/1.")
    unique = set(df["Outcome"].dropna().astype(float).unique().tolist())
    if not unique.issubset({0.0, 1.0}) or len(unique) != 2:
        raise DataValidationError(
            f"Target must contain both binary labels 0 and 1. Found: {sorted(unique)}. "
            "Check that you downloaded the Pima diabetes.csv and that Outcome is the target."
        )
    df["Outcome"] = df["Outcome"].astype(int)
    df = df.dropna(subset=["Outcome"])
    if df[FEATURES].isna().all(axis=1).all():
        raise DataValidationError("All rows have missing feature values.")
    # In the Pima dataset, these zero values are commonly treated as missing measurements.
    for col in ZERO_AS_MISSING:
        df.loc[df[col] == 0, col] = np.nan
    df = df.replace([np.inf, -np.inf], np.nan)
    if len(df) < 40:
        raise DataValidationError("Dataset is too small for a meaningful train/test evaluation (minimum 40 rows).")
    if df["Outcome"].nunique() != 2:
        raise DataValidationError("Target must contain both 0 and 1.")
    report = {
        "rows": int(len(df)),
        "features": int(len(FEATURES)),
        "positive_count": int((df["Outcome"] == 1).sum()),
        "negative_count": int((df["Outcome"] == 0).sum()),
        "missing_cells": int(df[FEATURES].isna().sum().sum()),
        "target_column": "Outcome",
        "dataset_note": "Pima-style zero-as-missing handling applied to Glucose, BloodPressure, SkinThickness, Insulin, BMI."
    }
    return df[FEATURES + ["Outcome"]], report

def synthetic_demo_dataset(n=520, seed=27):
    """Clearly synthetic, for UI demonstration only; not suitable for health inference."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 75, n)
    preg = np.clip(rng.poisson(2, n), 0, 12)
    glucose = np.clip(rng.normal(115, 28, n), 55, 205)
    bp = np.clip(rng.normal(72, 12, n), 35, 120)
    skin = np.clip(rng.normal(27, 9, n), 5, 70)
    insulin = np.clip(rng.lognormal(4.2, 0.6, n), 10, 400)
    bmi = np.clip(rng.normal(30, 7, n), 15, 55)
    pedigree = np.clip(rng.gamma(2, 0.25, n), 0.05, 2.5)
    logits = -5.1 + 0.027 * glucose + 0.045 * bmi + 0.018 * age + 0.10 * preg
    p = 1 / (1 + np.exp(-logits))
    outcome = rng.binomial(1, p)
    return pd.DataFrame({
        "Pregnancies": preg, "Glucose": glucose, "BloodPressure": bp,
        "SkinThickness": skin, "Insulin": insulin, "BMI": bmi,
        "DiabetesPedigreeFunction": pedigree, "Age": age, "Outcome": outcome
    })
