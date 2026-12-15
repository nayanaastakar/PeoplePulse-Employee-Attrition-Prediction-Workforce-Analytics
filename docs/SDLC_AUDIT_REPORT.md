# SDLC Audit Report: PeoplePulse (8-Week Academic Timeline)

**Audit Date**: December 15, 2026 | **Demo**: December 18, 2026 | **Submission**: December 19, 2026

> **Timeline Transparency**: The 8-week plan below structures the project into standard academic Data Science phases. In practice, the codebase, ML models, tests, and ClickUp workspace were implemented and verified on December 15, 2026.

## 8-Week Project Timeline & Actual Status

| Week | Phase | Key Deliverables | Actual Status |
|---|---|---|---|
| **Week 1** | Problem Definition & Planning | Problem statement, objectives, scope, `REQUIREMENTS_SPECIFICATION.md`, ClickUp Backlog | **Complete** |
| **Week 2** | Data Collection & Understanding | 350-row synthetic HR dataset (`src/data_loader.py`), schema & quality checks | **Complete** |
| **Week 3** | Data Cleaning & Preprocessing | Duplicate removal, imputation, `ColumnTransformer` (`src/preprocessing.py`) | **Complete** |
| **Week 4** | EDA & Feature Engineering | Age/Salary bands (`src/eda.py`), department/overtime/satisfaction charts | **Complete** |
| **Week 5** | ML Model Development | Logistic Regression, Decision Tree, Random Forest (`src/model_training.py`) | **Complete** |
| **Week 6** | Model Evaluation & Dashboard | F1/ROC-AUC/Confusion Matrix, single-page Midnight Indigo BI dashboard (`app.py`) | **Complete** |
| **Week 7** | Integration, Testing & Deployment | `5/5 pytest` passing, `http://localhost:8501` live, `PeoplePulse.zip` | **Complete** |
| **Week 8** | Feedback, Improvements & Final Delivery | Dec 18 demo feedback, final verification, Dec 19 submission | **In Progress / Planned** |

## Phase-Wise Dependency Audit
1. **Planning (Week 1)** -> Prerequisite for Design: **PASS** (`REQUIREMENTS_SPECIFICATION.md` & ClickUp `Product Backlog` complete).
2. **Design (Weeks 2–3)** -> Prerequisite for Development: **PASS** (`SYSTEM_DESIGN_REPORT.md`, SQLite schema, & `ColumnTransformer` pipeline complete).
3. **Development (Weeks 3–6)** -> Prerequisite for Testing: **PASS** (`src/` modules, 3 ML models, `best_attrition_model.joblib`, and `app.py` single-page BI dashboard complete).
4. **Testing (Weeks 6–7)** -> Prerequisite for Deployment: **PASS** (`5/5 pytest` passing in `TESTING_REPORT.md`).
5. **Deployment (Week 7)** -> Depends on Testing: **PASS** (Streamlit live at `http://localhost:8501` and `PeoplePulse.zip` verified).
6. **Feedback & Maintenance (Week 8)** -> Depends on Deployment & Dec 18 Demo: **In Progress / To Do** (`[S2-04]` and `Sprint Retrospective` remain `To Do` in ClickUp until Dec 18–19).
