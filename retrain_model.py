import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

# ✅ Import ML models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

# -----------------------------------------------------
# 🗂️ CREATE MODELS FOLDER
# -----------------------------------------------------
MODEL_DIR = os.path.join("streamlit_app", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------------------------------
# 🧩 GENERATE SYNTHETIC DATA (REALISTIC LOGIC)
# -----------------------------------------------------
def generate_synthetic_data(n=2000):
    np.random.seed(42)
    df = pd.DataFrame({
        "monthly_salary": np.random.randint(10000, 200000, n),
        "credit_score": np.random.randint(300, 900, n),
        "existing_loans": np.random.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        "bank_balance": np.random.randint(1000, 2000000, n),
        "requested_amount": np.random.randint(50000, 2000000, n),
        "requested_tenure": np.random.randint(6, 120, n)
    })

    # Create target based on realistic financial conditions
    df["EMI_Eligibility"] = np.where(
        (df["monthly_salary"] > 50000)
        & (df["credit_score"] > 650)
        & (df["existing_loans"] == "No")
        & (df["bank_balance"] > df["requested_amount"] * 0.1)
        & (df["requested_tenure"] <= 60),
        "Eligible", "Not Eligible"
    )

    return df


print("✅ Generating synthetic dataset...")
df = generate_synthetic_data(1500)
print(f"✅ Dataset created with {len(df)} records\n")

# -----------------------------------------------------
# 🎯 PREPROCESSING
# -----------------------------------------------------
print("✅ Preprocessing data...")

# Encode target label
label_encoder = LabelEncoder()
df["EMI_Eligibility"] = label_encoder.fit_transform(df["EMI_Eligibility"])

# Encode categorical field
df["existing_loans"] = df["existing_loans"].map({"Yes": 1, "No": 0})

X = df.drop("EMI_Eligibility", axis=1)
y = df["EMI_Eligibility"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------------------------------
# 🧠 DEFINE MODELS
# -----------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss"),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "SVC": SVC(probability=True, random_state=42)
}

# -----------------------------------------------------
# 📈 TRAIN & EVALUATE MODELS
# -----------------------------------------------------
results = []
print("\n📊 Training and evaluating models...\n")

for name, clf in models.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 3),
        "Precision": round(precision_score(y_test, y_pred), 3),
        "Recall": round(recall_score(y_test, y_pred), 3),
        "F1-Score": round(f1_score(y_test, y_pred), 3),
        "ROC-AUC": round(roc_auc_score(y_test, y_proba), 3),
    }
    results.append(metrics)
    print(f"✅ {name} trained successfully")

results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
print("\n🏁 Model Evaluation Summary:\n")
print(results_df.to_string(index=False))

# -----------------------------------------------------
# 🥇 SELECT BEST MODEL
# -----------------------------------------------------
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]
print(f"\n🎯 Best Model Selected: {best_model_name}")

# -----------------------------------------------------
# 💾 SAVE MODEL & ENCODERS
# -----------------------------------------------------
joblib.dump(best_model, os.path.join(MODEL_DIR, "best_classifier.joblib"))
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.joblib"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))

print(f"\n💾 Model saved to: {os.path.join(MODEL_DIR, 'best_classifier.joblib')}")
print(f"💾 Encoder saved to: {os.path.join(MODEL_DIR, 'label_encoder.joblib')}")
print(f"💾 Scaler saved to: {os.path.join(MODEL_DIR, 'scaler.joblib')}")

# -----------------------------------------------------
# 📊 SUMMARY TABLE
# -----------------------------------------------------
print("\n📊 Final Model Comparison Table:\n")
print(results_df.to_string(index=False))

# Save results to CSV (optional for analysis)
results_df.to_csv(os.path.join(MODEL_DIR, "model_comparison.csv"), index=False)
print(f"\n📁 Model comparison saved as model_comparison.csv")
