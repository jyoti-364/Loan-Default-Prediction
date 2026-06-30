import streamlit as st
import pandas as pd
import joblib

# ===========================
# Page Configuration
# ===========================
st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="💰",
    layout="centered"
)

# ===========================
# Load Model
# ===========================
model = joblib.load("models/xgboost_model.pkl")

# ===========================
# Load Preprocessing Values
# ===========================
preprocessing = joblib.load("models/preprocessing.pkl")

# ===========================
# Title
# ===========================
st.title("💰 Loan Default Prediction")

st.write(
    """
Predict whether a customer is likely to default on a loan
using an XGBoost Machine Learning model.
"""
)

st.caption("Built using XGBoost + Streamlit")

st.markdown("---")

# ===========================
# Customer Information
# ===========================
st.header("Customer Information")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=35
)

monthly_income = st.number_input(
    "Monthly Income",
    min_value=0.0,
    value=float(preprocessing["MonthlyIncome_median"])
)

debt_ratio = st.number_input(
    "Debt Ratio",
    min_value=0.0,
    value=0.50
)

credit_utilization = st.number_input(
    "Credit Utilization",
    min_value=0.0,
    value=0.50
)

dependents = st.number_input(
    "Number of Dependents",
    min_value=0,
    value=int(preprocessing["NumberOfDependents_median"])
)

late_30 = st.number_input(
    "30-59 Days Late",
    min_value=0,
    value=0
)

late_60 = st.number_input(
    "60-89 Days Late",
    min_value=0,
    value=0
)

late_90 = st.number_input(
    "90+ Days Late",
    min_value=0,
    value=0
)

credit_lines = st.number_input(
    "Open Credit Lines",
    min_value=0,
    value=5
)

real_estate = st.number_input(
    "Real Estate Loans",
    min_value=0,
    value=1
)

st.markdown("---")

# ===========================
# Prediction
# ===========================
if st.button("Predict Loan Default"):

    input_data = pd.DataFrame({

        "RevolvingUtilizationOfUnsecuredLines": [credit_utilization],
        "age": [age],
        "NumberOfTime30-59DaysPastDueNotWorse": [late_30],
        "DebtRatio": [debt_ratio],
        "MonthlyIncome": [monthly_income],
        "NumberOfOpenCreditLinesAndLoans": [credit_lines],
        "NumberOfTimes90DaysLate": [late_90],
        "NumberRealEstateLoansOrLines": [real_estate],
        "NumberOfTime60-89DaysPastDueNotWorse": [late_60],
        "NumberOfDependents": [dependents]

    })

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.error("🔴 High Risk of Loan Default")
    else:
        st.success("🟢 Low Risk of Loan Default")

    st.metric(
        label="Probability of Default",
        value=f"{probability:.2%}"
    )

    st.progress(float(probability))

    # Confidence Message
    if probability > 0.80:
        st.warning("⚠️ Very High Confidence Prediction")

    elif probability > 0.60:
        st.info("ℹ️ Moderate Confidence Prediction")

    else:
        st.success("✅ Low Confidence Prediction")