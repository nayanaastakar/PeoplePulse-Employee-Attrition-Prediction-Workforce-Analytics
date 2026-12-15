# Phase 2: System Design Report (Design)

## 1. System Architecture
```mermaid
flowchart LR
    UI["Streamlit Single-Page BI Dashboard (app.py)"] --> EDA["src/eda.py & src/data_loader.py"]
    UI --> ML["src/model_training.py & src/prediction.py"]
    UI --> DB["src/database.py (SQLite: peoplepulse.db)"]
    ML --> PIPE["ColumnTransformer (Scaler + OneHot) -> Best Classifier (.joblib)"]
```

## 2. SQLite Schema (`data/peoplepulse.db`)
- `dataset_history(id, timestamp, source_name, row_count, attrition_rate)`
- `model_history(id, timestamp, model_name, accuracy, precision_score, recall_score, f1_score, roc_auc, is_selected)`
- `prediction_history(id, timestamp, department, job_role, monthly_income, overtime, predicted_attrition, probability)`

## 3. ML Workflow & Selection Rationale
Stratified `train_test_split` (80/20) is executed **before** fitting `ColumnTransformer` to prevent data leakage. Models are selected by **F1-score** (tie-broken by **ROC-AUC**) because attrition datasets are imbalanced.
