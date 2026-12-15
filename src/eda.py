import pandas as pd


def compute_kpis(df: pd.DataFrame) -> dict:
    total = len(df)
    left = int((df["Attrition"] == "Yes").sum())
    rate = round((left / total) * 100, 2) if total > 0 else 0.0
    avg_income = round(float(df["MonthlyIncome"].mean()), 0) if total > 0 else 0.0
    avg_years = round(float(df["YearsAtCompany"].mean()), 1) if total > 0 else 0.0
    return {
        "total_employees": total,
        "employees_left": left,
        "attrition_rate": rate,
        "avg_monthly_income": avg_income,
        "avg_years_at_company": avg_years,
    }


def add_age_and_salary_bands(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["AgeGroup"] = pd.cut(out["Age"], bins=[18, 30, 40, 50, 70], labels=["18-30", "31-40", "41-50", "51+"])
    out["SalaryBand"] = pd.cut(
        out["MonthlyIncome"],
        bins=[0, 4000, 7000, 12000, 25000],
        labels=["<4K", "4K-7K", "7K-12K", "12K+"],
    )
    return out
