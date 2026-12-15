import pytest
from src.prediction import predict_attrition


def test_valid_prediction():
    sample = {
        "Age": 29,
        "Department": "Sales",
        "JobRole": "Sales Executive",
        "Gender": "Female",
        "MonthlyIncome": 3800,
        "JobSatisfaction": 2,
        "YearsAtCompany": 2,
        "WorkLifeBalance": 2,
        "OverTime": "Yes",
        "BusinessTravel": "Travel_Frequently",
    }
    res = predict_attrition(sample)
    assert res["predicted_class"] in {"Yes", "No"}
    assert 0.0 <= res["attrition_probability"] <= 100.0


def test_invalid_prediction_input():
    with pytest.raises(ValueError):
        predict_attrition({"Age": 15, "MonthlyIncome": 3000})
