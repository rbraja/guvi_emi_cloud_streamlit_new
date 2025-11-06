# retrain_model.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import os

# -------------------------------
# Paths
# -------------------------------
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "data", "emi_prediction_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "streamlit_app", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv(DATA_PATH)

# Encode target
target_encoder = LabelEncoder()
df["EMI_Eligibility"] = target_encoder.fit_transform(df["EMI_Eligibility"])

# Encode existing_loans
loans_encoder = LabelEncoder()
df["existing_loans"] = loans_encoder.fit_transform(df["existing_loans"])

# -------------------------------
# Split Features/Target
# -------------------------------
X = df.drop(columns=["EMI_Eligibility"])
y = df["EMI_Eligibility"]

# Scale numeric columns
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------
# Train Random Forest
# -------------------------------
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_scaled, y)

# -------------------------------
# Save All Files
# -------------------------------
joblib.dump(model, os.path.join(MODEL_DIR, "best_classifier.joblib"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
joblib.dump(loans_encoder, os.path.join(MODEL_DIR, "label_encoder.joblib"))
joblib.dump(target_encoder, os.path.join(MODEL_DIR, "target_encoder.joblib"))

print("✅ Model and encoders retrained and saved successfully!")
