# Viva Questions & Answers (30 Q&As)

1. **What is PeoplePulse?** A Data Science & ML web app that analyzes workforce data and predicts employee attrition risk.
2. **Why use Streamlit?** It turns Python data/ML scripts into interactive web apps quickly without separate frontend code.
3. **What dataset does PeoplePulse use?** A clearly labeled synthetic HR dataset (350 rows) or any uploaded compatible CSV.
4. **Why not claim synthetic data is real?** Data integrity: synthetic data is for demonstration and testing, not real HR records.
5. **What is data leakage?** When test data information leaks into training (e.g., fitting a scaler before splitting).
6. **How do you prevent data leakage?** By calling `train_test_split` *before* fitting `ColumnTransformer` inside a `Pipeline`.
7. **Why use stratified splitting?** To preserve the same attrition (`Yes`/`No`) ratio in both train and test sets.
8. **Why not select a model by accuracy alone?** On imbalanced data, predicting "No" for everyone gives high accuracy but 0% recall.
9. **Which metric selects the best model?** F1-score (balancing Precision and Recall), tie-broken by ROC-AUC.
10. **What is Precision?** Out of predicted leavers, how many actually left.
11. **What is Recall?** Out of actual leavers, how many the model caught.
12. **What is F1-score?** The harmonic mean of Precision and Recall.
13. **What is ROC-AUC?** Area under the ROC curve, measuring class separation across thresholds.
14. **What is a Confusion Matrix?** A 2×2 table showing TP, FP, TN, and FN.
15. **Which 3 algorithms are compared?** Logistic Regression, Random Forest, and Decision Tree.
16. **Why use `class_weight="balanced"`?** To penalize mistakes on the minority (`Attrition = Yes`) class more heavily.
17. **What is `OneHotEncoder(handle_unknown="ignore")`?** Converts categories to binary columns and safely handles unseen categories.
18. **Why use `StandardScaler`?** Standardizes numeric features so Logistic Regression converges properly.
19. **How is the model saved?** Using `joblib.dump()` to `models/best_attrition_model.joblib`.
20. **Why use SQLite?** Lightweight, serverless local database for logging imports, training runs, and predictions.
21. **Does correlation in EDA prove causation?** No; EDA shows statistical associations, not causal proof.
22. **Are predictions automated HR decisions?** No; they are statistical estimates for human decision support.
23. **How do you handle missing values?** `SimpleImputer(strategy="median")` for numeric and `"most_frequent"` for categorical.
24. **How do you handle duplicate rows?** Dropped in `clean_dataset()` before splitting.
25. **What is Plotly used for?** Interactive, zoomable dark-theme charts in Streamlit.
26. **How do you run automated tests?** Using `pytest -v`.
27. **What if port 8501 is busy?** Run `streamlit run app.py --server.port 8502`.
28. **How is the project structured?** Modularly: `pages/` for UI, `src/` for logic, `tests/` for pytest, `data/` for CSV/SQLite.
29. **What is a limitation of this project?** Uses synthetic data by default and does not include SHAP explainability yet.
30. **What is the future scope?** Real HRIS integration, SHAP feature explanations, and scheduled retraining.
