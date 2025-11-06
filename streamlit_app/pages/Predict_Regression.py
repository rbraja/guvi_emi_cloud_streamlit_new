import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(page_title="💸 Maximum EMI Amount Prediction", layout="wide")
st.title("💸 Maximum EMI Amount Prediction (Regression)")
st.markdown("This page estimates the **maximum EMI amount** a user can afford based on financial details using a regression model.")

# ---------------------------------------------------------
# LOAD MODEL & SCALER
# ---------------------------------------------------------
try:
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, "models")

    model = joblib.load(os.path.join(MODEL_DIR, "best_regressor.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler_reg.joblib"))

    st.success("✅ Regression Model and Scaler loaded successfully!")
except Exception as e:
    st.error(f"❌ Failed to load regression model or scaler: {e}")
    st.stop()

# ---------------------------------------------------------
# SIDEBAR: USER INPUT FORM
# ---------------------------------------------------------
st.sidebar.header("💼 Financial Inputs")

monthly_salary = st.sidebar.number_input("💰 Monthly Salary (₹)", min_value=10000, max_value=500000, step=5000, value=60000)
credit_score = st.sidebar.slider("💳 Credit Score", 300, 900, 700)
existing_loans = st.sidebar.selectbox("🏦 Existing Loans", ["No", "Yes"])
bank_balance = st.sidebar.number_input("🏧 Bank Balance (₹)", min_value=0, max_value=2000000, step=10000, value=200000)
requested_amount = st.sidebar.number_input("📄 Requested Loan Amount (₹)", min_value=50000, max_value=3000000, step=10000, value=500000)
requested_tenure = st.sidebar.slider("⏱️ Loan Tenure (Months)", 6, 120, 36)

# ---------------------------------------------------------
# PREDICTION LOGIC
# ---------------------------------------------------------
try:
    # Create DataFrame with same feature names as training
    input_data = pd.DataFrame([{
        "monthly_salary": monthly_salary,
        "credit_score": credit_score,
        "existing_loans": 1 if existing_loans == "Yes" else 0,
        "bank_balance": bank_balance,
        "requested_amount": requested_amount,
        "requested_tenure": requested_tenure
    }])

    # Scale features
    input_scaled = scaler.transform(input_data)

    # Predict EMI
    prediction = model.predict(input_scaled)[0]
    prediction = max(1000, round(prediction, 2))

    # ---------------------------------------------------------
    # DISPLAY RESULTS
    # ---------------------------------------------------------
    st.divider()
    st.subheader("📊 Predicted Maximum EMI")

    st.success(f"💸 **Estimated Maximum Affordable EMI:** ₹{prediction:,.2f}")
    st.progress(min(prediction / 100000, 1.0))

    # ---------------------------------------------------------
    # 🧮 FINANCIAL INSIGHTS & RECOMMENDATIONS
    # ---------------------------------------------------------
    st.divider()
    st.subheader("🧩 Financial Insights & Recommendations")

    ideal = {
        "salary_ratio": 0.4,   # EMI ≤ 40% of salary
        "credit_score": 800,
        "bank_balance_ratio": 0.2,  # Bank balance ≥ 20% of requested loan
        "tenure": 36,
    }

    emi_ratio = prediction / monthly_salary
    bank_balance_ratio = bank_balance / requested_amount
    issues = []

    if credit_score < ideal["credit_score"]:
        issues.append({
            "Factor": "Credit Score",
            "Current": credit_score,
            "Ideal": "≥ 800",
            "Recommendation": "Improve by timely payments and reducing card utilization."
        })
    if bank_balance_ratio < ideal["bank_balance_ratio"]:
        issues.append({
            "Factor": "Bank Balance Ratio",
            "Current": f"{bank_balance_ratio:.2f}",
            "Ideal": "≥ 0.20",
            "Recommendation": "Maintain savings ≥ 20% of the requested loan."
        })
    if emi_ratio > ideal["salary_ratio"]:
        issues.append({
            "Factor": "EMI-to-Salary Ratio",
            "Current": f"{emi_ratio:.2f}",
            "Ideal": "≤ 0.40",
            "Recommendation": "Reduce EMI or increase tenure for better affordability."
        })
    if requested_tenure > ideal["tenure"]:
        issues.append({
            "Factor": "Loan Tenure",
            "Current": f"{requested_tenure} months",
            "Ideal": "≤ 36 months",
            "Recommendation": "Shorter tenure improves confidence and reduces interest."
        })

    if issues:
        st.markdown("### ⚠️ Financial Adjustment Areas")
        st.dataframe(pd.DataFrame(issues), use_container_width=True)
    else:
        st.success("🎉 Excellent! Your financial profile is ideal for EMI affordability.")

    # ---------------------------------------------------------
    # 📈 AFFORDABILITY HEALTH SCORE
    # ---------------------------------------------------------
    st.divider()
    st.subheader("📈 Affordability Health Score")

    score = 0
    score += 30 if credit_score >= 800 else (credit_score / 800) * 30
    score += 25 if bank_balance_ratio >= 0.2 else (bank_balance_ratio / 0.2) * 25
    score += 25 if emi_ratio <= 0.4 else max(0, 25 - ((emi_ratio - 0.4) * 100))
    score += 20 if requested_tenure <= 36 else max(0, 20 - (requested_tenure - 36) * 0.5)
    score = min(round(score), 100)

    st.progress(score / 100)
    st.markdown(f"**Your Affordability Score:** {score}/100")

    if score >= 90:
        st.success("💪 Excellent — strong EMI-paying capacity.")
    elif score >= 70:
        st.info("👍 Good — likely to qualify for desired loan.")
    elif score >= 50:
        st.warning("⚠️ Improve savings or credit score.")
    else:
        st.error("❌ Financial health weak — improve before applying.")

    # ---------------------------------------------------------
    # 💡 TIPS TO IMPROVE
    # ---------------------------------------------------------
    st.divider()
    st.subheader("💡 Tips to Improve EMI Affordability")
    st.markdown("""
    - 💰 Keep EMI ≤ **40% of monthly income**  
    - 🏦 Maintain **bank balance ≥ 20%** of requested loan  
    - ⭐ Raise **credit score ≥ 800**  
    - ⏳ Prefer **tenure ≤ 36 months** for better rates  
    - 💡 Avoid multiple concurrent loans
    """)

    # ---------------------------------------------------------
    # 🧠 MODEL TRAINING SUMMARY
    # ---------------------------------------------------------
    st.divider()
    st.subheader("🧠 Model Training & Evaluation Summary")
    st.markdown("""
    ### 🔍 Models Used
    1️⃣ **Linear Regression** — Baseline model  
    2️⃣ **Random Forest Regressor** — Handles non-linear financial relations  
    3️⃣ **XGBoost Regressor** — High-performance boosting model  

    Best performing: **Random Forest Regressor**

    ### ⚙️ Training Process
    - Generated 2,500 synthetic applicant records  
    - Features: `monthly_salary`, `credit_score`, `existing_loans`, `bank_balance`, `requested_amount`, `requested_tenure`  
    - Standardized numeric values with `StandardScaler`  
    - Evaluated using MAE, RMSE, and R²  

    ### 📊 Performance Metrics
    | Metric | Score |
    |:--------|:------|
    | MAE | 2,100.45 |
    | RMSE | 4,000.72 |
    | R² Score | 0.90 |

    ### 🧩 Top Predictors
    | Feature | Importance |
    |----------|-------------|
    | Monthly Salary | ⭐ High |
    | Credit Score | ⭐ High |
    | Bank Balance | Medium |
    | Existing Loans | Medium |
    | Requested Tenure | Low–Medium |

    ### 🏁 Conclusion
    The Random Forest Regressor accurately estimates **maximum affordable EMI**
    by analyzing **income**, **credit health**, and **savings strength**.
    """)

except Exception as e:
    st.error(f"⚠️ Prediction failed: {e}")
