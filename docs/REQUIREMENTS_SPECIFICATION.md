# Phase 1: Requirements Specification (Planning)

## 1. Problem Statement & Objectives
High employee turnover increases hiring costs and disrupts delivery. **PeoplePulse** analyzes workforce data, identifies attrition drivers, and estimates employee attrition risk using Machine Learning.

## 2. Functional Requirements
- **FR-01**: Load HR dataset (350-row synthetic CSV or user-uploaded CSV) and check data quality.
- **FR-02**: Interactive filtering by Department, Job Role, Age Range, Monthly Income, Gender, OverTime, Business Travel, Job Satisfaction.
- **FR-03**: Exploratory Data Analysis (EDA) across demographics, tenure, salary, and satisfaction.
- **FR-04**: Train & compare Logistic Regression, Random Forest, and Decision Tree without data leakage.
- **FR-05**: Single-employee attrition risk prediction with probability and SQLite logging.
- **FR-06**: Interactive Employee Explorer with search and CSV export.

## 3. Non-Functional & Feasibility
- **Usability**: Single-screen Midnight Indigo BI dashboard, non-scrollable at 1920×1080.
- **Feasibility**: Runs locally on Python 3.11.9 + SQLite with zero external cloud costs.

## 4. 8-Week Academic Schedule
- **Weeks 1–2**: Planning, Requirements, Dataset Collection & Understanding (**Complete**).
- **Weeks 3–4**: Data Cleaning, Preprocessing, EDA & Feature Engineering (**Complete**).
- **Weeks 5–6**: ML Model Development, Evaluation & Streamlit Dashboard (**Complete**).
- **Weeks 7–8**: Integration, Testing (`5/5 pytest`), Deployment (`localhost:8501`), Feedback & Final Delivery (**Week 7 Complete; Week 8 In Progress**).
