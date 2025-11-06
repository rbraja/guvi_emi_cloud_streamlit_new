# streamlit_app/pages/1_EDA.py
import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="📊 EMI EDA", layout="wide")
st.title("📊 EMI Dataset EDA (Sample)")
st.markdown("Exploratory Data Analysis with chart details for numeric and categorical features including target analysis.")

# ----------------------------
# Load data
# ----------------------------
@st.cache_data
def load_data():
    path = os.path.join("data", "clean", "emi_cleaned.csv")
    return pd.read_csv(path)

df = load_data()

# Show sample data
if st.checkbox("Show sample data"):
    st.dataframe(df.head(10))

# ----------------------------
# Columns
# ----------------------------
numeric_cols = ['monthly_salary','credit_score','existing_loans','bank_balance','requested_amount','requested_tenure']
cat_cols = ['emi_eligible']

# ----------------------------
# 1️⃣ Univariate Analysis
# ----------------------------
st.subheader("1️⃣ Numeric Feature Distributions")
for col in numeric_cols:
    st.markdown(f"""
    **Chart Type:** Histogram  
    **Purpose:** Understand distribution of {col}  
    **X-axis:** {col} (Continuous)  
    **Y-axis:** Count (Continuous)  
    **Variable Type:** Univariate  
    **Story:** Observe spread, skewness, and outliers in {col}.
    """)
    fig = px.histogram(df, x=col, nbins=20, title=f"{col} Histogram")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("2️⃣ EMI Eligibility Distribution")
st.markdown("""
**Chart Type:** Pie Chart  
**Purpose:** Show proportion of users eligible vs not eligible for EMI  
**X-axis:** N/A  
**Y-axis:** Count  
**Variable Type:** Univariate (Categorical)  
**Story:** Understand class balance in the target variable.
""")
fig = px.pie(df, names='emi_eligible', title="EMI Eligible vs Not", hole=0.4)
st.plotly_chart(fig, use_container_width=True)

# ----------------------------
# 2️⃣ Bivariate Analysis
# ----------------------------
st.subheader("3️⃣ Numeric vs Numeric")
for i, col1 in enumerate(numeric_cols):
    for col2 in numeric_cols[i+1:]:
        st.markdown(f"""
        **Chart Type:** Scatter Plot  
        **Purpose:** Examine relationship between {col1} and {col2}  
        **X-axis:** {col1} (Continuous)  
        **Y-axis:** {col2} (Continuous)  
        **Variable Type:** Bivariate  
        **Story:** Identify correlation or trends between variables.
        """)
        fig = px.scatter(df, x=col1, y=col2, opacity=0.7, title=f"{col1} vs {col2}")
        st.plotly_chart(fig, use_container_width=True)

st.subheader("4️⃣ Numeric vs EMI Eligibility")
for col in numeric_cols:
    st.markdown(f"""
    **Chart Type:** Box Plot  
    **Purpose:** Compare {col} by EMI eligibility  
    **X-axis:** EMI Eligibility (Categorical)  
    **Y-axis:** {col} (Continuous)  
    **Variable Type:** Bivariate  
    **Story:** Understand how {col} differs between eligible and non-eligible users.
    """)
    fig = px.box(df, x='emi_eligible', y=col, points="all", title=f"{col} by EMI Eligibility")
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------
# 3️⃣ Multivariate Analysis
# ----------------------------
st.subheader("5️⃣ Correlation Heatmap")
st.markdown("""
**Chart Type:** Heatmap  
**Purpose:** Show correlation between numeric features  
**X-axis / Y-axis:** Numeric Features (Continuous)  
**Variable Type:** Multivariate  
**Story:** Identify highly correlated features for modeling decisions.
""")
corr = df[numeric_cols].corr()
fig, ax = plt.subplots(figsize=(8,5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
st.pyplot(fig)

# ----------------------------
# 4️⃣ Summary Statistics
# ----------------------------
st.subheader("6️⃣ Summary Statistics")
st.markdown("""
**Purpose:** Provide central tendency, spread, and outlier info for numeric features.  
**Variable Type:** Univariate / Numeric  
**Story:** Helps in feature understanding and data quality check.
""")
st.dataframe(df.describe())

# ----------------------------
# 5️⃣ Target Analysis
# ----------------------------
st.subheader("7️⃣ Target Analysis: EMI Eligibility")
st.markdown("""
**Chart Type:** Histogram / Pie  
**Purpose:** Explore distribution of target variable  
**X-axis:** EMI Eligibility (Categorical)  
**Y-axis:** Count (Continuous)  
**Variable Type:** Univariate / Categorical  
**Story:** Class balance check for EMI eligibility (1 = Eligible, 0 = Not Eligible)
""")
fig = px.histogram(df, x='emi_eligible', title="EMI Eligible Count")
st.plotly_chart(fig, use_container_width=True)
