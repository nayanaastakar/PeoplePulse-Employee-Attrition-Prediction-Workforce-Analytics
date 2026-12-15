import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import BEST_MODEL_PATH, MODELS_DIR, RANDOM_STATE
from src.data_loader import load_dataset
from src.database import log_model_evaluation
from src.model_evaluation import evaluate_classifier
from src.preprocessing import build_preprocessor, split_features_target


def get_candidate_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=RANDOM_STATE),
    }


def train_and_select_model(df=None) -> tuple[list[dict], str, dict]:
    """Train 3 classifiers, evaluate on stratified test set, select best by F1-score, and save."""
    if df is None:
        df = load_dataset()

    X_train, X_test, y_train, y_test = split_features_target(df)
    candidates = get_candidate_models()

    results = []
    trained_pipelines = {}

    for name, clf in candidates.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ])
        pipe.fit(X_train, y_train)
        metrics = evaluate_classifier(pipe, X_test, y_test, name)
        results.append(metrics)
        trained_pipelines[name] = pipe

    # Select best model by F1-score (balances precision and recall on imbalanced attrition data)
    best_result = max(results, key=lambda r: (r["f1_score"], r["roc_auc"]))
    best_name = best_result["model_name"]
    best_pipeline = trained_pipelines[best_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model_name": best_name, "pipeline": best_pipeline, "results": results}, BEST_MODEL_PATH)
    log_model_evaluation(results, best_name)
    return results, best_name, best_result
