import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model and feature names
model = joblib.load('credit_risk_model.pkl')
feature_names = joblib.load('feature_names.pkl')

st.set_page_config(page_title="Credit Risk Prediction", page_icon="💰", layout="wide")

st.title("💰 Credit Risk Prediction Dashboard")
st.markdown("Predict the probability of loan default")

st.sidebar.header("Enter Customer Details")

# Input fields
person_age = st.sidebar.slider("Age", 18, 80, 30)
person_income = st.sidebar.number_input("Annual Income", min_value=0, value=50000, step=1000)
person_emp_length = st.sidebar.slider("Employment Length (years)", 0.0, 40.0, 5.0)
loan_amnt = st.sidebar.number_input("Loan Amount", min_value=500, value=10000, step=500)
loan_int_rate = st.sidebar.slider("Interest Rate (%)", 5.0, 25.0, 12.0)
loan_percent_income = st.sidebar.slider("Loan Percent of Income", 0.0, 0.8, 0.2)
cb_person_cred_hist_length = st.sidebar.slider("Credit History Length (years)", 0, 30, 5)

# Categorical inputs
home_ownership = st.sidebar.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
loan_intent = st.sidebar.selectbox("Loan Intent", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
loan_grade = st.sidebar.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
cb_default = st.sidebar.selectbox("Previous Default on File", ["Y", "N"])

# Create input dataframe
input_data = pd.DataFrame({
    'person_age': [person_age],
    'person_income': [person_income],
    'person_emp_length': [person_emp_length],
    'loan_amnt': [loan_amnt],
    'loan_int_rate': [loan_int_rate],
    'loan_percent_income': [loan_percent_income],
    'cb_person_cred_hist_length': [cb_person_cred_hist_length],
    'income_to_loan': [person_income / (loan_amnt + 1)]
})

# One-hot encode categorical features to match training
for col in feature_names:
    if col not in input_data.columns:
        input_data[col] = 0

# Set categorical values
if f'person_home_ownership_{home_ownership}' in input_data.columns:
    input_data[f'person_home_ownership_{home_ownership}'] = 1
if f'loan_intent_{loan_intent}' in input_data.columns:
    input_data[f'loan_intent_{loan_intent}'] = 1
if f'loan_grade_{loan_grade}' in input_data.columns:
    input_data[f'loan_grade_{loan_grade}'] = 1
if f'cb_person_default_on_file_{cb_default}' in input_data.columns:
    input_data[f'cb_person_default_on_file_{cb_default}'] = 1

# Reorder columns
input_data = input_data[feature_names]

# Prediction
if st.sidebar.button("Predict Default Risk"):
    probability = model.predict_proba(input_data)[0][1]
    prediction = model.predict(input_data)[0]
    
    # Convert to normal float to avoid Streamlit error
    probability = float(probability)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Default Probability", f"{probability:.2%}")
    
    with col2:
        if prediction == 1:
            st.error("⚠️ HIGH RISK - Likely to Default")
        else:
            st.success("✅ LOW RISK - Likely to Repay")
    
    # Risk gauge
    st.subheader("Risk Level")
    if probability < 0.3:
        st.progress(probability)
        st.info("Low Risk")
    elif probability < 0.6:
        st.progress(probability)
        st.warning("Medium Risk")
    else:
        st.progress(probability)
        st.error("High Risk")

st.markdown("---")
st.caption("Built by Prapti Kulkarni | Credit Risk Prediction Model")