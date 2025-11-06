# streamlit_app/app.py
import streamlit as st

st.set_page_config(
    page_title="💰 EMI Risk Assessment Platform",
    layout="wide"
)

st.title("💰 Financial Risk & EMI Prediction Platform")
st.markdown("""
### 🚀 Comprehensive Financial Risk Assessment
This interactive application allows you to:
- Explore EMI dataset insights  
- Predict EMI eligibility (Classification)  
- Estimate Maximum EMI amount (Regression)  
- Track MLflow model performance  
---
**Select a page from the sidebar** to continue.
""")
