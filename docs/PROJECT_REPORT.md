# Project Report: PeoplePulse

## Abstract
**PeoplePulse** is an end-to-end Data Science & Machine Learning web application designed to analyze employee workforce data, identify attrition patterns, and estimate employee attrition risk.

## Introduction & Problem Statement
Employee turnover is costly for organizations. HR teams need data-driven tools to monitor attrition drivers (such as overtime, compensation, and job satisfaction) and proactively support at-risk employees.

## Objectives
1. Build a modular Python Data Science pipeline (loading, cleaning, preprocessing, EDA, ML, evaluation, prediction).
2. Prevent data leakage using stratified train-test splitting before fitting transformers.
3. Compare Logistic Regression, Random Forest, and Decision Tree using F1-score and ROC-AUC.
4. Persist dataset imports, model evaluations, and prediction history in SQLite.
5. Deliver an interactive Streamlit dashboard.

## Architecture
- `app.py` + `pages/` (7 Streamlit pages)
- `src/` (`data_loader.py`, `preprocessing.py`, `eda.py`, `model_training.py`, `model_evaluation.py`, `prediction.py`, `database.py`)
- `data/` (CSV dataset + `peoplepulse.db` SQLite)
- `models/` (`best_attrition_model.joblib`)
- `tests/` (Pytest suite)
