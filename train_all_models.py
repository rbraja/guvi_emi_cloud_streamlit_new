# train_all_models.py
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# Regression models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor


# -------------------------------------------------------------
# 📁 Create models folder
# -------------------------------------------------------------
MODEL_DIR = os.path.join("streamlit_app", "models")
os.makedirs(MODEL_DIR, exist_ok=True)


# -------------------------------------------------------------
# 🧩 Generate synthetic dataset
# -------------------------------------------------------------
def generate_synthetic_dataset(n=2000):
    np.random.seed(42)
    df = pd.DataFrame({
        "monthly_salary": np.random.randint(10000, 200000, n),
        "credit_score": np.random.randint(300, 900, n),
        "existing_loans": np.random.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        "bank_balance": np.random.randint(1000, 2000000, n),
        "requested_amount": np.random.randint(50000, 2000000, n),
        "requested_tenure": np.random.randint(6, 120, n)
    })

    # Classification target
    df["EMI_Eligibility"] = np.where(
        (df["monthly_salary"] > 50000)
        & (df["credit_score"] > 650)
        & (df["existing_loans"] == "No")
        & (df["bank_balance"] > df["requested_amount"] * 0.1)
        & (df["requested_tenure"] <= 60),
        "Eligible", "Not Eligible"
    )

    # Regression target
    df["Max_EMI_Amount"] = (
        (df["monthly_salary"] * 0.4)
        - (np.random.randint(5000, 15000, n))
        + (df["credit_score"] - 500) * 10
        - (df["existing_loans"].map({"Yes": 1, "No": 0}) * 5000)
    ).clip(lower=2000)

    return df


print("✅ Generating synthetic dataset...")
df = generate_synthetic_dataset(2500)
print(f"✅ Dataset created with {len(df)} records\n")


# =============================================================
# 🎯 CLASSIFICATION MODEL TRAINING
# =============================================================
print("🎯 Training Classification Models...")

# Encode target and categorical variables
label_encoder = LabelEncoder()
df["EMI_Eligibility"] = label_encoder.fit_transform(df["EMI_Eligibility"])
df["existing_loans"] = df["existing_loans"].map({"Yes": 1, "No": 0})

# Features and target
X_cls = df[["monthly_salary", "credit_score", "existing_loans",
            "bank_balance", "requested_amount", "requested_tenure"]]
y_cls = df["EMI_Eligibility"]

# Scale
scaler_cls = StandardScaler()
X_cls_scaled = scaler_cls.fit_transform(X_cls)

# Split
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_cls_scaled, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)

# Models
cls_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "SVC": SVC(probability=True, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss")
}

results_cls = []
for name, model in cls_models.items():
    model.fit(Xc_train, yc_train)
    y_pred = model.predict(Xc_test)
    y_proba = model.predict_proba(Xc_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": round(accuracy_score(yc_test, y_pred), 3),
        "Precision": round(precision_score(yc_test, y_pred), 3),
        "Recall": round(recall_score(yc_test, y_pred), 3),
        "F1": round(f1_score(yc_test, y_pred), 3),
        "ROC-AUC": round(roc_auc_score(yc_test, y_proba), 3)
    }
    results_cls.append(metrics)
    print(f"✅ Trained {name}")

df_cls_results = pd.DataFrame(results_cls).sort_values(by="ROC-AUC", ascending=False)
best_cls_name = df_cls_results.iloc[0]["Model"]
best_cls_model = cls_models[best_cls_name]

# Save classification artifacts
joblib.dump(best_cls_model, os.path.join(MODEL_DIR, "best_classifier.joblib"))
joblib.dump(scaler_cls, os.path.join(MODEL_DIR, "scaler.joblib"))
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.joblib"))
df_cls_results.to_csv(os.path.join(MODEL_DIR, "classification_metrics.csv"), index=False)

print(f"\n🏁 Best Classification Model: {best_cls_name}")
print(df_cls_results.to_string(index=False))


# =============================================================
# 💸 REGRESSION MODEL TRAINING
# =============================================================
print("\n💸 Training Regression Models...")

X_reg = X_cls
y_reg = df["Max_EMI_Amount"]

scaler_reg = StandardScaler()
X_reg_scaled = scaler_reg.fit_transform(X_reg)

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg_scaled, y_reg, test_size=0.2, random_state=42
)

reg_models = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(random_state=42),
    "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
    "XGBoost Regressor": XGBRegressor(random_state=42, objective="reg:squarederror")
}

results_reg = []
for name, model in reg_models.items():
    model.fit(Xr_train, yr_train)
    y_pred = model.predict(Xr_test)
    metrics = {
        "Model": name,
        "MAE": round(mean_absolute_error(yr_test, y_pred), 2),
        "RMSE": round(np.sqrt(mean_squared_error(yr_test, y_pred)), 2),
        "R2": round(r2_score(yr_test, y_pred), 3)
    }
    results_reg.append(metrics)
    print(f"✅ Trained {name}")

df_reg_results = pd.DataFrame(results_reg).sort_values(by="R2", ascending=False)
best_reg_name = df_reg_results.iloc[0]["Model"]
best_reg_model = reg_models[best_reg_name]

# Save regression artifacts
joblib.dump(best_reg_model, os.path.join(MODEL_DIR, "best_regressor.joblib"))
joblib.dump(scaler_reg, os.path.join(MODEL_DIR, "scaler_reg.joblib"))
df_reg_results.to_csv(os.path.join(MODEL_DIR, "regression_metrics.csv"), index=False)

print(f"\n🏁 Best Regression Model: {best_reg_name}")
print(df_reg_results.to_string(index=False))


# =============================================================
# ✅ Final Summary
# =============================================================
print("\n✅✅ All models trained and saved successfully!\n")

print("📁 Files saved in:", os.path.abspath(MODEL_DIR))
print("\n📦 Saved Artifacts:")
for f in os.listdir(MODEL_DIR):
    print(" -", f)

print("\n🎯 You can now run:")
print("   ➤ Predict_Classification.py  (for eligibility prediction)")
print("   ➤ Predict_Regression.py      (for maximum EMI prediction)")
