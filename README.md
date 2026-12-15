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

## 📸 Project & Agile Workspace Screenshots
### 1. EMS Lists & Agile Sprints
Organizes Software Development into 7 Lists and Agile Sprint Management (`Product Backlog`, `Sprint 01`, `Sprint 02`, `Sprint Retrospective`).
![EMS Lists and Sprints](01_ems_lists_and_sprints.png)

### 2. Bug Management & Production Incidents
Tracks 10 software bugs (`New Bugs`) and 6 production incidents (`Production Incidents`) with severity, priority, and resolution notes.
![Bugs and Incidents](02_bugs_and_incidents.png)

### 3. Executive Dashboard & Automated Workflow Test
Live ClickUp KPI cards (`Task List`, `Tasks by Status`, `Tasks by Priority`, `Open Bugs`) and ClickBot automation verification.
![Dashboard and Workflow Test](03_dashboard_and_workflow_test.png)

### 4. Gantt, Workload & Incident Resolution
Timeline dependencies, team capacity tracking, and verified incident resolution comments.
![Gantt, Workload, and Incident Resolution](04_gantt_workload_and_inc_resolution.png)

### 5. Balanced Two-Member Team Assignments
Verified ~50/50 task distribution across both project members.
![Team Assignments Verified](05_team_assignments_verified.png)

## 📚 Documentation
- [Project Report](docs/PROJECT_REPORT.md)
- [Requirements Specification](docs/REQUIREMENTS_SPECIFICATION.md)
- [System Design Report](docs/SYSTEM_DESIGN_REPORT.md)
- [Model Evaluation Report](docs/MODEL_EVALUATION_REPORT.md)
- [SDLC Audit Report (8-Week Timeline)](docs/SDLC_AUDIT_REPORT.md)
- [Viva Questions (30 Q&As)](docs/VIVA_QUESTIONS.md)
