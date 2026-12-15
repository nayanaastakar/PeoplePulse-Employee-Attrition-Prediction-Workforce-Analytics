# Model Evaluation Report

## Evaluation Strategy
Because employee attrition datasets are typically imbalanced, **accuracy alone is misleading**. PeoplePulse evaluates **Logistic Regression**, **Random Forest**, and **Decision Tree** using:
- **Accuracy**, **Precision**, **Recall**, **F1-score**, **ROC-AUC**, and **Confusion Matrix**.
- **Model Selection**: Selects the model with the highest **F1-score** (tie-broken by **ROC-AUC**).
- **Leakage Prevention**: `train_test_split(..., stratify=y)` is performed *before* fitting `StandardScaler` and `OneHotEncoder`.

*(Run `pages/4_Model_Training.py` or `pytest` to view live metrics logged to `peoplepulse.db`.)*
