import streamlit as st
import pandas as pd
import plotly.express as px

# Page Title
st.title("Employee Attrition Prediction & Risk Scoring Dashboard")

# Load Data
# Load Data
df = pd.read_csv("employee_attrition_risk_scores.csv")

# Department Filter
department = st.selectbox(
    "Select Department",
    ["All"] + list(df["Department"].unique())
)

if department != "All":
    df = df[df["Department"] == department]

# Job Role Filter
job_role = st.selectbox(
    "Select Job Role",
    ["All"] + sorted(df["JobRole"].dropna().unique().tolist())
)

if job_role != "All":
    df = df[df["JobRole"] == job_role]
    
# Risk Threshold Slider
risk_threshold = st.slider(
    "Minimum Attrition Risk (%)",
    min_value=0,
    max_value=100,
    value=0,
    step=5
)

# Filter employees by minimum risk probability
df = df[
    df["AttritionProbability"] >= risk_threshold / 100
]

# Risk Distribution
st.subheader("Risk Category Distribution")

risk_counts = df["RiskCategory"].value_counts()

fig = px.pie(
    values=risk_counts.values,
    names=risk_counts.index,
    title="Employee Risk Categories"
)

st.plotly_chart(fig)

# High Risk Employees
st.subheader("High Risk Employees")

high_risk = df[df["RiskCategory"] == "High Risk"]

st.write("Total High Risk Employees:", len(high_risk))

st.dataframe(high_risk.head(20))

# Department-wise Risk
st.subheader("Department-wise Risk")

dept_risk = pd.crosstab(
    df["Department"],
    df["RiskCategory"]
)

st.bar_chart(dept_risk)

# Risk Score Distribution
st.subheader("Attrition Probability Distribution")

fig2 = px.histogram(
    df,
    x="AttritionProbability",
    nbins=20
)

st.plotly_chart(fig2)

# Employee Risk Profile
st.subheader("Employee Risk Profile")

if df.empty:
    st.info("No employees match the selected filters.")

else:
    employee_index = st.selectbox(
        "Select Employee Record",
        df.index.tolist(),
        format_func=lambda x: f"Employee Record {x + 1}"
    )

    selected_employee = df.loc[employee_index]

    # Employee Information
    st.write("### Employee Information")

    if "EmployeeNumber" in df.columns:
        st.write(
            "Employee ID:",
            selected_employee["EmployeeNumber"]
        )
    else:
        st.write("Employee Record:", employee_index + 1)

    st.write("Department:", selected_employee["Department"])
    st.write("Job Role:", selected_employee["JobRole"])

    # Risk Information
    st.write("### Attrition Risk Assessment")

    probability = float(
        selected_employee["AttritionProbability"]
    )

    st.metric(
        "Attrition Probability",
        f"{probability * 100:.2f}%"
    )

    st.write(
        "Risk Category:",
        selected_employee["RiskCategory"]
    )

    # Potential Risk Indicators
    st.write("### Potential Risk Indicators")

    indicators = []

    if selected_employee["OverTime"] == "Yes":
        indicators.append("Employee works overtime")

    if selected_employee["JobSatisfaction"] <= 2:
        indicators.append("Low job satisfaction")

    if selected_employee["WorkLifeBalance"] <= 2:
        indicators.append("Low work-life balance")

    if selected_employee["PromotionDelay"] == 1:
        indicators.append("More than 3 years since last promotion")

    if indicators:
        for indicator in indicators:
            st.warning(indicator)
    else:
        st.success("None of the selected risk indicators are present.")

    st.caption(
        "These are descriptive risk indicators, "
        "not verified explanations of the model's prediction."
    )
    # Feature Importance Analysis
st.subheader("Feature Importance Analysis")

importance_df = pd.read_csv("feature_importance.csv")

top_features = importance_df.head(10)

fig3 = px.bar(
    top_features,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 10 Important Features"
)

fig3.update_layout(
    yaxis={"categoryorder": "total ascending"}
)

st.plotly_chart(fig3)