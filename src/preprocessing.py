import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import RANDOM_STATE, TEST_SIZE

NUMERIC_FEATURES = ["Age", "MonthlyIncome", "JobSatisfaction", "YearsAtCompany", "WorkLifeBalance"]
CATEGORICAL_FEATURES = ["Department", "JobRole", "Gender", "OverTime", "BusinessTravel"]
TARGET_COL = "Attrition"


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates and rows missing target label."""
    cleaned = df.drop_duplicates().copy()
    if TARGET_COL in cleaned.columns:
        cleaned = cleaned.dropna(subset=[TARGET_COL])
    return cleaned


def split_features_target(df: pd.DataFrame):
    """Split into stratified train/test sets BEFORE fitting any preprocessing."""
    cleaned = clean_dataset(df)
    X = cleaned[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = (cleaned[TARGET_COL] == "Yes").astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def build_preprocessor() -> ColumnTransformer:
    """Create scikit-learn preprocessing pipeline for numeric and categorical features."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])
