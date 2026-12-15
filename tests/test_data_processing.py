import pandas as pd
from src.data_loader import check_data_quality, generate_synthetic_dataset
from src.preprocessing import clean_dataset, split_features_target


def test_dataset_generation_and_quality(tmp_path):
    csv_path = tmp_path / "test_emp.csv"
    df = generate_synthetic_dataset(n_samples=60, save_path=csv_path)
    assert len(df) == 60
    q = check_data_quality(df)
    assert q["rows"] == 60
    assert q["missing_values"] == 0


def test_cleaning_and_stratified_split(tmp_path):
    csv_path = tmp_path / "test_emp2.csv"
    df = generate_synthetic_dataset(n_samples=80, save_path=csv_path)
    dup_df = pd.concat([df, df.iloc[:3]], ignore_index=True)
    cleaned = clean_dataset(dup_df)
    assert len(cleaned) == 80
    X_train, X_test, y_train, y_test = split_features_target(cleaned)
    assert len(X_train) == 64
    assert len(X_test) == 16
