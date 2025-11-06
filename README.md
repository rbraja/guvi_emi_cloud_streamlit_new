EMI_ML_PROJECT
💡 Overview

EMI_ML_PROJECT is an end-to-end machine learning and data analytics platform built using Streamlit for web interaction and Scikit-learn for model training.
It helps analyze customer financial data, clean datasets, train ML models, and predict:

Maximum EMI amount a person can afford (Regression)

EMI eligibility (Classification)

Additionally, it integrates MLflow for model monitoring and performance tracking.


⚙️ Features

✅ Data Cleaning – Handle missing values, outliers, encoding, and scaling.
✅ Feature Engineering – Transform raw data into model-ready features.
✅ Model Training – Train classification and regression models separately.
✅ MLflow Integration – Track experiments and model performance.
✅ Interactive Streamlit Dashboard –

Upload and clean data

Explore EDA charts

Predict EMI eligibility or amount
✅ Admin Tools – Manage datasets and models from a single interface.

🧠 Machine Learning Components
Module	Description
train_regression.py	Trains regression model to predict EMI amount
train_classification.py	Trains classification model for eligibility
utils.py	Helper utilities (logging, saving models, metrics, etc.)
feature_engineering.py	Feature selection and transformation
data_preprocessing.py	Handles missing data, scaling, and encoding
🌐 Streamlit Application Pages
Page	Function
1_Data_Cleaning.py	Upload & clean datasets interactively
EDA.py	Visualize key insights and trends
Predict_Classification.py	Predict EMI approval eligibility
Predict_Regression.py	Predict maximum EMI amount
MLflow_Monitor.py	View experiment results via MLflow
Admin_Data_Manager.py	Manage datasets and model versions
