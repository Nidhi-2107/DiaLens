import pytest
from ml.inference import prepare_input
from ml.data import FEATURES

def valid_values():
    return {"Pregnancies":1, "Glucose":120, "BloodPressure":72, "SkinThickness":25,
            "Insulin":80, "BMI":28.5, "DiabetesPedigreeFunction":0.45, "Age":35}

def test_prepare_input_has_correct_columns():
    frame = prepare_input(valid_values())
    assert list(frame.columns) == FEATURES

def test_negative_value_rejected():
    values = valid_values()
    values["Glucose"] = -1
    with pytest.raises(ValueError):
        prepare_input(values)
