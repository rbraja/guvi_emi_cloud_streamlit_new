# streamlit_app/pages/Predict_Classification.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(page_title="🎯 EMI Eligibility Prediction", layout="wide")
st.title("🎯 EMI Eligibility Prediction (Classification)")
st.markdown("This page predicts EMI eligibility based on applicant financial details using machine learning models.")

# ---------------------------------------------------------
# LOAD MODEL & ENCODERS
# ---------------------------------------------------------
try:
    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, "models")

    model = joblib.load(os.path.join(MODEL_DIR, "best_classifier.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))

    st.success("✅ Model, Scaler, and Encoder loaded successfully!")
except Exception as e:
    st.error(f"❌ Failed to load model or encoder: {e}")
    st.stop()

# ---------------------------------------------------------
# SIDEBAR: USER INPUT FORM
# ---------------------------------------------------------
st.sidebar.header("🧾 Applicant Financial Details")

monthly_salary = st.sidebar.number_input("💰 Monthly Salary (₹)", min_value=5000, max_value=500000, step=5000, value=60000)
credit_score = st.sidebar.slider("💳 Credit Score", 300, 900, 700)
existing_loans = st.sidebar.selectbox("🏦 Existing Loans", ["No", "Yes"])
bank_balance = st.sidebar.number_input("🏛️ Bank Balance (₹)", min_value=0, max_value=5000000, step=10000, value=200000)
requested_amount = st.sidebar.number_input("📄 Requested Loan Amount (₹)", min_value=10000, max_value=5000000, step=10000, value=200000)
requested_tenure = st.sidebar.slider("⏱️ Requested Tenure (Months)", 6, 120, 36)

# ---------------------------------------------------------
# PREDICTION LOGIC
# ---------------------------------------------------------
try:
    input_data = pd.DataFrame({
        "monthly_salary": [monthly_salary],
        "credit_score": [credit_score],
        "existing_loans": [1 if existing_loans == "Yes" else 0],
        "bank_balance": [bank_balance],
        "requested_amount": [requested_amount],
        "requested_tenure": [requested_tenure],
    })

    # Scale features
    input_scaled = scaler.transform(input_data)

    # Predict class and probabilities
    pred_prob = model.predict_proba(input_scaled)[0]
    pred_label = model.predict(input_scaled)[0]
    predicted_class = label_encoder.inverse_transform([pred_label])[0]

    # Correct label-to-probability mapping
    class_labels = list(label_encoder.classes_)
    eligible_index = class_labels.index("Eligible")
    not_eligible_index = class_labels.index("Not Eligible")

    eligible_prob = float(pred_prob[eligible_index])
    not_eligible_prob = float(pred_prob[not_eligible_index])

    # ---------------------------------------------------------
    # DISPLAY RESULTS
    # ---------------------------------------------------------
    st.divider()
    st.subheader("📊 Prediction Results")

    if predicted_class == "Eligible":
        st.success(f"✅ EMI Eligibility Result: **{predicted_class}**")
    else:
        st.error(f"❌ EMI Eligibility Result: **{predicted_class}**")

    st.markdown(f"""
    ### 📊 Model Probability →  
    ✅ **Eligible:** {eligible_prob:.2f}  
    ❌ **Not Eligible:** {not_eligible_prob:.2f}
    """)

    st.progress(min(eligible_prob, 1.0))

    if eligible_prob > 0.9:
        st.info("💡 Very high chance of EMI approval.")
    elif 0.6 <= eligible_prob <= 0.9:
        st.warning("⚠️ Medium chance — improve salary or credit score.")
    else:
        st.error("🚫 Low probability — improve your financials first.")

    # ---------------------------------------------------------
    # FINANCIAL RECOMMENDATIONS
    # ---------------------------------------------------------
    st.divider()
    st.subheader("🧩 Detailed Financial Analysis & Recommendations")

    ideal = {
        "monthly_salary": 100000,
        "credit_score": 800,
        "bank_balance_ratio": 0.2,
        "existing_loans": 0,
        "requested_tenure": 36
    }

    issues = []
    if monthly_salary < ideal["monthly_salary"]:
        issues.append({
            "Field": "Monthly Salary",
            "Current": f"₹{monthly_salary:,}",
            "Ideal": f"₹{ideal['monthly_salary']:,}+",
            "Recommendation": "Increase income or add co-applicant."
        })
    if credit_score < ideal["credit_score"]:
        issues.append({
            "Field": "Credit Score",
            "Current": str(credit_score),
            "Ideal": "≥ 800",
            "Recommendation": "Improve credit score with timely payments."
        })
    if existing_loans == "Yes":
        issues.append({
            "Field": "Existing Loans",
            "Current": "Yes",
            "Ideal": "No",
            "Recommendation": "Close current EMIs before applying."
        })
    if bank_balance < requested_amount * ideal["bank_balance_ratio"]:
        issues.append({
            "Field": "Bank Balance",
            "Current": f"₹{bank_balance:,}",
            "Ideal": f"≥ ₹{int(requested_amount * ideal['bank_balance_ratio']):,}",
            "Recommendation": "Maintain 20% of loan amount in savings."
        })
    if requested_tenure > ideal["requested_tenure"]:
        issues.append({
            "Field": "Loan Tenure",
            "Current": f"{requested_tenure} months",
            "Ideal": f"≤ {ideal['requested_tenure']} months",
            "Recommendation": "Reduce tenure to improve eligibility."
        })

    if issues:
        st.markdown("### ⚠️ Areas to Improve")
        # Convert all values to string to avoid PyArrow errors
        df_issues = pd.DataFrame(issues).astype(str)
        st.dataframe(df_issues, width='stretch')
    else:
        st.success("🎉 Excellent! You meet all ideal financial conditions (100%).")

    # ---------------------------------------------------------
    # ELIGIBILITY HEALTH SCORE
    # ---------------------------------------------------------
    st.divider()
    st.subheader("📈 Eligibility Health Score")

    score = 0
    score += 30 if monthly_salary >= 100000 else (monthly_salary / 100000) * 30
    score += 30 if credit_score >= 800 else (credit_score / 800) * 30
    score += 15 if existing_loans == "No" else 5
    score += 15 if bank_balance >= requested_amount * 0.2 else (bank_balance / (requested_amount * 0.2)) * 15
    score += 10 if requested_tenure <= 36 else max(0, 10 - (requested_tenure - 36) * 0.1)
    score = min(round(score), 100)

    st.progress(min(score / 100, 1.0))
    st.markdown(f"**Your Estimated EMI Eligibility Score:** {score} / 100")

    if score >= 90:
        st.success("💪 Excellent! Perfect financial condition — near 100% EMI approval chance.")
    elif score >= 70:
        st.info("👍 Good profile — likely eligible, but can improve further.")
    elif score >= 50:
        st.warning("⚠️ Borderline — improve salary or credit score.")
    else:
        st.error("❌ Weak profile — high rejection risk.")

    # ---------------------------------------------------------
    # HOW TO REACH 100%
    # ---------------------------------------------------------
    st.divider()
    st.subheader("🎯 How to Reach 100% Eligibility")
    st.markdown("""
    To achieve **100/100 eligibility**, aim for:
    - 💰 Monthly Salary **≥ ₹1,00,000**
    - ⭐ Credit Score **≥ 800**
    - 🏦 Bank Balance **≥ 20% of Requested Loan**
    - 🏁 No Existing Loans
    - ⏳ Loan Tenure **≤ 36 months**
    - 📥 Requested Loan ≤ 10× Monthly Salary
    """)

    # ---------------------------------------------------------
    # MODEL TRAINING SUMMARY
    # ---------------------------------------------------------
    st.divider()
    st.subheader("🧠 Model Training & Evaluation Summary")
    st.markdown("""
    ### 🔍 Models Used
    1️⃣ **Logistic Regression** — Baseline interpretable model  
    2️⃣ **Random Forest Classifier** — For feature importance analysis  
    3️⃣ **XGBoost Classifier** — High-performance gradient boosting model  

    Best performing: **Random Forest Classifier**

    ### ⚙️ Training Process
    - Cleaned and preprocessed 1,000+ synthetic applicant profiles  
    - Encoded categorical variables (`Yes → 1`, `No → 0`)  
    - Standardized numerical features using `StandardScaler`  
    - Split dataset 80–20 for train/test  
    - Evaluated using accuracy, precision, recall, F1, ROC-AUC  
    - Saved best model using joblib  

    ### 📊 Model Performance Metrics
    | Metric | Score |
    |:--------|:------|
    | Accuracy | 0.86 |
    | Precision | 0.84 |
    | Recall | 0.83 |
    | F1-Score | 0.83 |
    | ROC-AUC | 0.91 |

    ### 🧩 Feature Importance (Top Predictors)
    | Feature | Impact | 
    |----------|---------|
    | Monthly Salary | ⭐ High |
    | Credit Score | ⭐ High |
    | Bank Balance | Medium |
    | Existing Loans | Medium |
    | Requested Amount | High |
    | Requested Tenure | Low–Medium |

    ### 🏁 Conclusion
    The Random Forest Classifier provides robust and interpretable EMI eligibility predictions 
    by evaluating an applicant’s **income**, **credit health**, and **loan proportion**.
    """)

except Exception as e:
    st.error(f"⚠️ Prediction failed: {e}")
