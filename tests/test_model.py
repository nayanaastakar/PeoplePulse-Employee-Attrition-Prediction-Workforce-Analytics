from config import BEST_MODEL_PATH
from src.data_loader import generate_synthetic_dataset
from src.model_training import train_and_select_model


def test_model_training_and_saving(tmp_path):
    df = generate_synthetic_dataset(n_samples=120, save_path=tmp_path / "train_test.csv")
    results, best_name, best_result = train_and_select_model(df)
    assert len(results) == 3
    assert best_name in {"Logistic Regression", "Random Forest", "Decision Tree"}
    assert 0.0 <= best_result["f1_score"] <= 1.0
    assert BEST_MODEL_PATH.exists()
