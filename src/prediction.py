import joblib
import pandas as pd
from config import BEST_MODEL_PATH
from src.model_training import train_and_select_model


def load_trained_bundle() -> dict:
    if not BEST_MODEL_PATH.exists():
        train_and_select_model()
    return joblib.load(BEST_MODEL_PATH)


def predict_attrition(employee_input: dict) -> dict:
    """Predict attrition class and probability for a single employee record."""
    required_keys = [
        "Age", "Department", "JobRole", "Gender", "MonthlyIncome",
        "JobSatisfaction", "YearsAtCompany", "WorkLifeBalance", "OverTime", "BusinessTravel",
    ]
    missing = [k for k in required_keys if k not in employee_input]
    if missing:
        raise ValueError(f"Missing required input fields: {missing}")

    if employee_input["Age"] < 18 or employee_input["MonthlyIncome"] <= 0:
        raise ValueError("Age must be >= 18 and MonthlyIncome must be > 0.")

    bundle = load_trained_bundle()
    pipeline = bundle["pipeline"]
    input_df = pd.DataFrame([employee_input])

    pred_int = int(pipeline.predict(input_df)[0])
    prob = float(pipeline.predict_proba(input_df)[0][1])

    return {
        "model_name": bundle["model_name"],
        "predicted_class": "Yes" if pred_int == 1 else "No",
        "attrition_probability": round(prob * 100, 2),
        "risk_level": "High Risk" if prob >= 0.6 else ("Medium Risk" if prob >= 0.35 else "Low Risk"),
    }
