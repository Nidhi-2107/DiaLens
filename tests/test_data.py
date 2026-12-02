import pandas as pd
import pytest
from ml.data import validate_dataset, DataValidationError, FEATURES, synthetic_demo_dataset

def test_target_string_zero_one_is_supported():
    df = synthetic_demo_dataset(120)
    df["Outcome"] = df["Outcome"].astype(str)
    cleaned, report = validate_dataset(df)
    assert set(cleaned["Outcome"].unique()) == {0, 1}

def test_wrong_target_is_rejected():
    df = synthetic_demo_dataset(120)
    df["Outcome"] = ["yes" if x else "no" for x in df["Outcome"]]
    with pytest.raises(DataValidationError):
        validate_dataset(df)

def test_missing_feature_is_rejected():
    df = synthetic_demo_dataset(120).drop(columns=["Insulin"])
    with pytest.raises(DataValidationError):
        validate_dataset(df)
