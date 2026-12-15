import numpy as np
import pandas as pd
from pathlib import Path
from config import DATA_PATH, RANDOM_STATE


def generate_synthetic_dataset(n_samples: int = 350, save_path: Path = DATA_PATH) -> pd.DataFrame:
    """Generate a clearly labeled synthetic HR employee attrition dataset for demonstration."""
    rng = np.random.default_rng(RANDOM_STATE)
    departments = ["Sales", "Research & Development", "Human Resources", "Engineering"]
    job_roles = {
        "Sales": ["Sales Executive", "Sales Representative", "Manager"],
        "Research & Development": ["Research Scientist", "Laboratory Technician", "Manager"],
        "Human Resources": ["HR Specialist", "HR Manager"],
        "Engineering": ["Software Engineer", "DevOps Engineer", "QA Engineer"],
    }
    dept_col = rng.choice(departments, size=n_samples, p=[0.25, 0.30, 0.15, 0.30])
    role_col = [rng.choice(job_roles[d]) for d in dept_col]
    age_col = rng.integers(22, 60, size=n_samples)
    years_col = np.clip(rng.integers(0, 20, size=n_samples), 0, age_col - 20)
    income_col = np.round(2500 + years_col * 450 + rng.normal(0, 900, size=n_samples), 0).clip(2000, 19500)
    sat_col = rng.integers(1, 5, size=n_samples)
    wlb_col = rng.integers(1, 5, size=n_samples)
    ot_col = rng.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])
    travel_col = rng.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], size=n_samples, p=[0.65, 0.20, 0.15])
    gender_col = rng.choice(["Male", "Female"], size=n_samples)

    # Realistic attrition probability signal
    logit = (
        -1.6
        + 1.3 * (ot_col == "Yes")
        + 0.7 * (sat_col <= 2)
        + 0.6 * (wlb_col <= 2)
        + 0.5 * (income_col < 4500)
        - 0.08 * years_col
        + rng.normal(0, 0.4, size=n_samples)
    )
    prob = 1 / (1 + np.exp(-logit))
    attrition_col = np.where(rng.random(n_samples) < prob, "Yes", "No")

    df = pd.DataFrame({
        "Age": age_col,
        "Department": dept_col,
        "JobRole": role_col,
        "Gender": gender_col,
        "MonthlyIncome": income_col.astype(int),
        "JobSatisfaction": sat_col,
        "YearsAtCompany": years_col,
        "WorkLifeBalance": wlb_col,
        "OverTime": ot_col,
        "BusinessTravel": travel_col,
        "Attrition": attrition_col,
    })
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    return df


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load employee dataset from CSV, or generate synthetic sample data if missing."""
    if path.exists():
        return pd.read_csv(path)
    return generate_synthetic_dataset(save_path=path)


def check_data_quality(df: pd.DataFrame) -> dict:
    """Return data quality metrics: shape, missing values, duplicates, and dtypes."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
