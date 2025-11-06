import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ----------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------
st.set_page_config(page_title="🎯 EMI Eligibility Prediction", layout="wide")
st.title("🎯 EMI Eligibility Prediction (Classification)")

# ----------------------------------------------------
# MODEL PATHS
# ----------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODEL_DIR, "best_classifier.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.joblib")
TARGET_ENCODER_PATH = os.path.join(MODEL_DIR, "target_encoder.joblib")

# ----------------------------------------------------
# LOAD MODEL & ENCODERS SAFELY
# ----------------------------------------------------
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    loans_encoder = joblib.load(LABEL_ENCODER_PATH)
    target_encoder = joblib.load(TARGET_ENCODER_PATH)
    st.success("✅ Model & encoders loaded successfully.")
except Exception as e:
    st.error(f"❌ Failed to load model or encoder: {e}")
    st.stop()

# ----------------------------------------------------
# INPUT FORM
# ----------------------------------------------------
with st.form("emi_form"):
    st.subheader("📋 Enter Applicant Details")

    monthly_salary = st.number_input("Monthly Salary (₹)", min_value=0, step=1000)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=900, step=10)
    age = st.number_input("Age", min_value=18, max_value=100, step=1)
    existing_loans = st.selectbox("Existing Loans", ["Yes", "No"])
    loan_amount = st.number_input("Loan Amount (₹)", min_value=1000, step=1000)
    tenure_months = st.number_input("Loan Tenure (Months)", min_value=1, max_value=240, step=1)

    submitted = st.form_submit_button("🔍 Predict EMI Eligibility")

# ----------------------------------------------------
# PREDICTION LOGIC
# ----------------------------------------------------
if submitted:
    try:
        # Convert categorical values to numeric (using same encoder used during training)
        existing_loans_encoded = loans_encoder.transform([existing_loans])[0]

        # Prepare input dataframe
        input_data = pd.DataFrame([[
            monthly_salary, credit_score, age, existing_loans_encoded,
            loan_amount, tenure_months
        ]], columns=[
            "monthly_salary", "credit_score", "age", "existing_loans",
            "loan_amount", "tenure_months"
        ])

        # Scale numeric data
        input_scaled = scaler.transform(input_data)

        # Predict
        prediction = model.predict(input_scaled)
        result_label = target_encoder.inverse_transform(prediction)[0]

        st.success(f"🎯 Prediction Result: **{result_label}**")

        if result_label.lower() == "eligible":
            st.balloons()

    except Exception as e:
        st.error(f"⚠️ Prediction failed: {e}")
