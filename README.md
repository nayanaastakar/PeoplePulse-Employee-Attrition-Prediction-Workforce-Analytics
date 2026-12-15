# PeoplePulse – Employee Attrition Prediction & Workforce Analytics

**PeoplePulse** is an end-to-end Data Science & Machine Learning web application built with **Python, Streamlit, Scikit-learn, Pandas, Plotly, and SQLite**. It analyzes employee workforce data, identifies attrition patterns, and estimates employee attrition risk through a single-page Midnight Indigo BI dashboard.

## ✨ Key Features
- **Single-Page BI Dashboard**: Fixed-viewport layout with 6 KPI cards and 5 interactive tabs (`Overview`, `Attrition Analysis`, `ML Intelligence`, `Prediction`, `Employee Explorer`).
- **Compact Workforce Filters**: Left sidebar with `st.popover` dropdowns (`Department`, `Job Role`, `Gender`, `OverTime`, `Business Travel`, `Job Satisfaction`) and `Age` / `Monthly Income` sliders.
- **Leakage-Free ML Pipeline**: Stratified 80/20 split *before* fitting `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`), comparing **Logistic Regression**, **Decision Tree**, and **Random Forest**.
- **SQLite Persistence**: Logs dataset imports, model evaluations, and prediction history in `data/peoplepulse.db`.
- **CSV Export & Automated Tests**: Download filtered employee records and verify the pipeline with `pytest`.

## 🛠️ Tech Stack
`Python 3.11` · `Streamlit` · `Scikit-learn` · `Pandas` · `NumPy` · `Plotly` · `Joblib` · `SQLite` · `Pytest`

## 🚀 Quick Start
```bash
git clone https://github.com/nayanaastakar/PeoplePulse-Employee-Attrition-Prediction-Workforce-Analytics.git
cd PeoplePulse-Employee-Attrition-Prediction-Workforce-Analytics
pip install -r requirements.txt
streamlit run app.py
```
Open **http://localhost:8501** (or `--server.port 8502` if port 8501 is busy).

## 📊 Model & Test Results
- **Selected Model**: `Decision Tree` (selected by F1-score: `0.6000`, ROC-AUC: `0.7160`, Accuracy: `71.43%`).
- **Automated Tests (`pytest -v`)**: **5 / 5 PASSED** (`test_data_processing.py`, `test_model.py`, `test_prediction.py`).
- **Dataset**: Clearly labeled 350-row synthetic HR dataset (`data/sample_employee_data.csv`) for demonstration.

## 📸 Project Screenshots
### 1. PeoplePulse – Overview Dashboard
![PeoplePulse Overview](pp_01_overview.png)

### 2. PeoplePulse – Attrition Analysis
![PeoplePulse Attrition Analysis](pp_02_attrition_analysis.png)

### 3. PeoplePulse – ML Intelligence & Model Comparison
![PeoplePulse ML Intelligence](pp_03_ml_intelligence.png)

### 4. PeoplePulse – Employee Attrition Prediction
![PeoplePulse Prediction](pp_04_prediction.png)

### 5. ClickUp – Sprint Retrospective
![ClickUp Sprint Retrospective](pp_05_sprint_retrospective.png)

### 6. ClickUp – IT Tickets
![ClickUp IT Tickets](pp_06_it_tickets.png)

### 7. ClickUp – Database Development Tasks
![ClickUp Database Tasks](pp_07_database_tasks.png)

## 📚 Documentation
- [Project Report](docs/PROJECT_REPORT.md)
- [Requirements Specification](docs/REQUIREMENTS_SPECIFICATION.md)
- [System Design Report](docs/SYSTEM_DESIGN_REPORT.md)
- [Model Evaluation Report](docs/MODEL_EVALUATION_REPORT.md)
- [SDLC Audit Report (8-Week Timeline)](docs/SDLC_AUDIT_REPORT.md)
- [Viva Questions (30 Q&As)](docs/VIVA_QUESTIONS.md)
