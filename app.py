import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st

from src.data_loader import load_dataset
from src.database import init_db, log_prediction
from src.eda import add_age_and_salary_bands, compute_kpis
from src.prediction import load_trained_bundle, predict_attrition

st.set_page_config(
    page_title="PeoplePulse – Employee Attrition & Workforce Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Midnight Indigo BI Theme & Compact No-Scroll Viewport CSS
st.markdown("""
<style>
    header[data-testid="stHeader"], footer { display: none !important; }
    .stApp { background-color: #0b0f19; color: #f1f5f9; }
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1e293b;
        width: 250px !important;
    }
    section[data-testid="stSidebar"] > div {
        padding-top: 0.6rem !important;
        padding-bottom: 0.4rem !important;
        overflow-y: hidden !important;
    }
    section[data-testid="stSidebar"] .stElementContainer {
        margin-bottom: 0.25rem !important;
    }
    section[data-testid="stSidebar"] button {
        padding: 0.25rem 0.6rem !important;
        min-height: 2rem !important;
        font-size: 12px !important;
    }
    .block-container {
        padding: 0.4rem 1rem 0.2rem 1rem !important;
        max-width: 100% !important;
    }
    .stMainBlockContainer .stElementContainer {
        margin-bottom: 0.2rem !important;
    }
    .kpi-card {
        background: #111827;
        border: 1px solid #1e293b;
        border-top: 3px solid #38bdf8;
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 6px;
    }
    .kpi-card.purple { border-top-color: #8b5cf6; }
    .kpi-card.rose { border-top-color: #f43f5e; }
    .kpi-card.emerald { border-top-color: #10b981; }
    .kpi-card.amber { border-top-color: #f59e0b; }
    .kpi-lbl { font-size: 11px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-val { font-size: 20px; font-weight: 700; color: #f8fafc; margin-top: 2px; }
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 600;
        background: #1e293b;
        border: 1px solid #334155;
        color: #38bdf8;
        margin-left: 6px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #111827;
        padding: 4px 8px;
        border-radius: 8px;
        border: 1px solid #1e293b;
    }
    .stTabs [data-baseweb="tab"] {
        height: 32px;
        font-size: 13px;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        color: #f8fafc !important;
        border-bottom-color: #38bdf8 !important;
    }
</style>
""", unsafe_allow_html=True)

init_db()
raw_df = add_age_and_salary_bands(load_dataset())
bundle = load_trained_bundle()
best_name = bundle["model_name"]
results = bundle["results"]
best_res = next(r for r in results if r["model_name"] == best_name)

# --- LEFT SIDEBAR: COMPACT BI FILTER SLICERS ---
def compact_filter(label: str, options: list, key_prefix: str) -> list:
    if f"{key_prefix}_sel" not in st.session_state:
        st.session_state[f"{key_prefix}_sel"] = list(options)
    current = st.session_state[f"{key_prefix}_sel"]
    count_lbl = "All" if len(current) == len(options) else f"{len(current)} selected"
    with st.popover(f"{label}  ·  {count_lbl}", use_container_width=True):
        all_checked = st.checkbox("Select All", value=(len(current) == len(options)), key=f"{key_prefix}_all")
        if all_checked and len(current) != len(options):
            st.session_state[f"{key_prefix}_sel"] = list(options)
            current = list(options)
        selected = []
        for opt in options:
            if st.checkbox(str(opt), value=(opt in current), key=f"{key_prefix}_{opt}"):
                selected.append(opt)
        st.session_state[f"{key_prefix}_sel"] = selected
    return st.session_state[f"{key_prefix}_sel"]


with st.sidebar:
    st.caption("WORKFORCE FILTERS")

    dept_sel = compact_filter("Department", sorted(raw_df["Department"].unique()), "dept")
    role_sel = compact_filter("Job Role", sorted(raw_df["JobRole"].unique()), "role")
    gen_sel = compact_filter("Gender", sorted(raw_df["Gender"].unique()), "gen")
    ot_sel = compact_filter("OverTime", sorted(raw_df["OverTime"].unique()), "ot")
    trv_sel = compact_filter("Business Travel", sorted(raw_df["BusinessTravel"].unique()), "trv")
    sat_sel = compact_filter("Job Satisfaction", sorted(raw_df["JobSatisfaction"].unique()), "sat")

    age_min, age_max = int(raw_df["Age"].min()), int(raw_df["Age"].max())
    age_rng = st.slider("Age Range", age_min, age_max, (age_min, age_max))

    sal_min, sal_max = int(raw_df["MonthlyIncome"].min()), int(raw_df["MonthlyIncome"].max())
    sal_rng = st.slider("Monthly Income (\$)", sal_min, sal_max, (sal_min, sal_max), step=500)

    if st.button("🔄 Reset All Filters", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

df = raw_df[
    raw_df["Department"].isin(dept_sel)
    & raw_df["JobRole"].isin(role_sel)
    & raw_df["Age"].between(age_rng[0], age_rng[1])
    & raw_df["MonthlyIncome"].between(sal_rng[0], sal_rng[1])
    & raw_df["Gender"].isin(gen_sel)
    & raw_df["OverTime"].isin(ot_sel)
    & raw_df["BusinessTravel"].isin(trv_sel)
    & raw_df["JobSatisfaction"].isin(sat_sel)
]

# --- TOP HEADER ---
h1, h2 = st.columns([3, 1.3])
with h1:
    st.markdown(
        "<div style='font-size:20px;font-weight:700;color:#f8fafc;'>PeoplePulse – Employee Attrition & Workforce Intelligence</div>"
        "<div style='font-size:12px;color:#94a3b8;'>Machine Learning Powered HR Analytics • Synthetic HR Dataset</div>",
        unsafe_allow_html=True,
    )
with h2:
    st.markdown(
        f"<div style='text-align:right;padding-top:6px;'>"
        f"<span class='badge'>● {len(df)}/{len(raw_df)} RECORDS</span>"
        f"<span class='badge'>MODEL: {best_name}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

if df.empty:
    st.warning("No records match the selected filters. Click 'Reset All Filters' in the sidebar.")
    st.stop()

# --- 6 HORIZONTAL KPI CARDS ---
kpis = compute_kpis(df)
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.markdown(f"<div class='kpi-card'><div class='kpi-lbl'>Total Employees</div><div class='kpi-val'>{kpis['total_employees']}</div></div>", unsafe_allow_html=True)
c2.markdown(f"<div class='kpi-card rose'><div class='kpi-lbl'>Employees Left</div><div class='kpi-val'>{kpis['employees_left']}</div></div>", unsafe_allow_html=True)
c3.markdown(f"<div class='kpi-card amber'><div class='kpi-lbl'>Attrition Rate</div><div class='kpi-val'>{kpis['attrition_rate']}%</div></div>", unsafe_allow_html=True)
c4.markdown(f"<div class='kpi-card purple'><div class='kpi-lbl'>Avg Monthly Income</div><div class='kpi-val'>\${kpis['avg_monthly_income']:,.0f}</div></div>", unsafe_allow_html=True)
c5.markdown(f"<div class='kpi-card emerald'><div class='kpi-lbl'>Avg Tenure</div><div class='kpi-val'>{kpis['avg_years_at_company']} yrs</div></div>", unsafe_allow_html=True)
c6.markdown(f"<div class='kpi-card'><div class='kpi-lbl'>Model F1-Score</div><div class='kpi-val'>{best_res['f1_score']:.2%}</div></div>", unsafe_allow_html=True)

# --- HORIZONTAL NAVIGATION STRIP (SINGLE-PAGE TABS) ---
tab_ov, tab_att, tab_ml, tab_pred, tab_exp = st.tabs([
    "📊 Overview", "🔍 Attrition Analysis", "🤖 ML Intelligence", "🔮 Prediction", "🗂️ Employee Explorer"
])

CHART_H = 215
LAYOUT_KW = dict(template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#111827", height=CHART_H, margin=dict(l=20, r=15, t=35, b=20))

with tab_ov:
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        d_attr = df.groupby(["Department", "Attrition"]).size().reset_index(name="Count")
        fig1 = px.bar(d_attr, x="Department", y="Count", color="Attrition", barmode="group", title="Employee Attrition by Department", color_discrete_map={"Yes": "#f43f5e", "No": "#38bdf8"})
        fig1.update_layout(**LAYOUT_KW)
        st.plotly_chart(fig1, use_container_width=True)
    with r1c2:
        role_cnt = df["JobRole"].value_counts().reset_index()
        role_cnt.columns = ["JobRole", "Count"]
        fig2 = px.bar(role_cnt.head(7), x="Count", y="JobRole", orientation="h", title="Employee Distribution by Job Role", color_discrete_sequence=["#8b5cf6"])
        fig2.update_layout(**LAYOUT_KW)
        st.plotly_chart(fig2, use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        age_df = df.groupby(["AgeGroup", "Attrition"], observed=False).size().reset_index(name="Count")
        fig3 = px.bar(age_df, x="AgeGroup", y="Count", color="Attrition", barmode="group", title="Attrition by Age Group", color_discrete_map={"Yes": "#f43f5e", "No": "#10b981"})
        fig3.update_layout(**LAYOUT_KW)
        st.plotly_chart(fig3, use_container_width=True)
    with r2c2:
        fig4 = px.box(df, x="Attrition", y="MonthlyIncome", color="Attrition", title="Monthly Income vs Attrition", color_discrete_map={"Yes": "#f43f5e", "No": "#38bdf8"})
        fig4.update_layout(**LAYOUT_KW)
        st.plotly_chart(fig4, use_container_width=True)

with tab_att:
    a1, a2 = st.columns(2)
    with a1:
        ot_df = df.groupby(["OverTime", "Attrition"]).size().reset_index(name="Count")
        fig5 = px.bar(ot_df, x="OverTime", y="Count", color="Attrition", barmode="group", title="Attrition by OverTime", color_discrete_map={"Yes": "#f43f5e", "No": "#38bdf8"})
        fig5.update_layout(**LAYOUT_KW)
        st.plotly_chart(fig5, use_container_width=True)
    with a2:
        sat_df = df.groupby(["JobSatisfaction", "Attrition"]).size().reset_index(name="Count")
        fig6 = px.bar(sat_df, x="JobSatisfaction", y="Count", color="Attrition", barmode="group", title="Job Satisfaction vs Attrition", color_discrete_map={"Yes": "#f43f5e", "No": "#8b5cf6"})
        fig6.update_layout(**LAYOUT_KW)
        st.plotly_chart(fig6, use_container_width=True)

    a3, a4 = st.columns(2)
    with a3:
        fig7 = px.histogram(df, x="YearsAtCompany", color="Attrition", barmode="overlay", nbins=12, title="Employee Tenure vs Attrition", color_discrete_map={"Yes": "#f43f5e", "No": "#10b981"})
        fig7.update_layout(**LAYOUT_KW)
        st.plotly_chart(fig7, use_container_width=True)
    with a4:
        sal_df = df.groupby(["SalaryBand", "Attrition"], observed=False).size().reset_index(name="Count")
        fig8 = px.bar(sal_df, x="SalaryBand", y="Count", color="Attrition", barmode="group", title="Salary Band vs Attrition", color_discrete_map={"Yes": "#f43f5e", "No": "#38bdf8"})
        fig8.update_layout(**LAYOUT_KW)
        st.plotly_chart(fig8, use_container_width=True)

with tab_ml:
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Accuracy", f"{best_res['accuracy']:.2%}")
    mc2.metric("Precision", f"{best_res['precision']:.2%}")
    mc3.metric("Recall", f"{best_res['recall']:.2%}")
    mc4.metric("F1-Score", f"{best_res['f1_score']:.2%}")
    mc5.metric("ROC-AUC", f"{best_res['roc_auc']:.2%}")

    ml1, ml2 = st.columns(2)
    with ml1:
        res_df = pd.DataFrame([{k: v for k, v in r.items() if k != "confusion_matrix"} for r in results])
        melted = res_df.melt(id_vars="model_name", value_vars=["accuracy", "precision", "recall", "f1_score", "roc_auc"], var_name="Metric", value_name="Score")
        fig_cmp = px.bar(melted, x="model_name", y="Score", color="Metric", barmode="group", title="Model Comparison (Test Set)")
        fig_cmp.update_layout(**LAYOUT_KW)
        st.plotly_chart(fig_cmp, use_container_width=True)
    with ml2:
        cm = best_res["confusion_matrix"]
        fig_cm = ff.create_annotated_heatmap(z=cm, x=["Pred No", "Pred Yes"], y=["Act No", "Act Yes"], colorscale="Purples", showscale=False)
        fig_cm.update_layout(title=f"Confusion Matrix – {best_name}", **LAYOUT_KW)
        st.plotly_chart(fig_cm, use_container_width=True)

with tab_pred:
    st.caption("Model estimates are for HR decision support only, not automated employment decisions.")
    with st.form("pred_form"):
        p1, p2, p3, p4, p5 = st.columns(5)
        p_age = p1.number_input("Age", 18, 70, 30)
        p_dept = p2.selectbox("Department", sorted(raw_df["Department"].unique()))
        p_role = p3.selectbox("Job Role", sorted(raw_df["JobRole"].unique()))
        p_inc = p4.number_input("Monthly Income (\$)", 1000, 50000, 4500, step=250)
        p_ot = p5.selectbox("OverTime", ["Yes", "No"])
        p6, p7, p8, p9, p10 = st.columns(5)
        p_yrs = p6.number_input("Years at Company", 0, 40, 3)
        p_sat = p7.slider("Job Satisfaction", 1, 4, 2)
        p_wlb = p8.slider("Work-Life Balance", 1, 4, 2)
        p_trv = p9.selectbox("Business Travel", sorted(raw_df["BusinessTravel"].unique()))
        p_gen = p10.selectbox("Gender", sorted(raw_df["Gender"].unique()))
        submitted = st.form_submit_button("🔮 Predict Attrition Risk", type="primary")
    if submitted:
        out = predict_attrition({
            "Age": int(p_age), "Department": p_dept, "JobRole": p_role, "Gender": p_gen,
            "MonthlyIncome": int(p_inc), "JobSatisfaction": int(p_sat), "YearsAtCompany": int(p_yrs),
            "WorkLifeBalance": int(p_wlb), "OverTime": p_ot, "BusinessTravel": p_trv,
        })
        log_prediction(p_dept, p_role, int(p_inc), p_ot, out["predicted_class"], out["attrition_probability"])
        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Class", out["predicted_class"])
        r2.metric("Estimated Probability", f"{out['attrition_probability']}%")
        r3.metric("Risk Level", out["risk_level"])

with tab_exp:
    e1, e2 = st.columns([3, 1])
    search = e1.text_input("Search by Job Role or Department", "")
    e2.download_button("⬇️ Download CSV", data=df.to_csv(index=False).encode("utf-8"), file_name="peoplepulse_filtered.csv", mime="text/csv")
    view_df = df[df["JobRole"].str.contains(search, case=False) | df["Department"].str.contains(search, case=False)] if search else df
    st.dataframe(view_df, height=320, use_container_width=True)
