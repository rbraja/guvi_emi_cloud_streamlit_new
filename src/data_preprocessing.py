import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

RAW_PATH = os.path.join(DATA_DIR, "emi_prediction_dataset.csv")
CLEAN_PATH = os.path.join(DATA_DIR, "emi_cleaned.csv")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoders.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")

def load_and_clean_data():
    df = pd.read_csv(RAW_PATH, low_memory=False)
    print(f"✅ Loaded {df.shape}")

    # Drop duplicates
    df.drop_duplicates(inplace=True)
    df.replace(r'^\s*$', np.nan, regex=True, inplace=True)

    # Fill missing values
    cat_cols = df.select_dtypes(include=['object']).columns
    num_cols = df.select_dtypes(include=[np.number]).columns

    for col in cat_cols:
        df[col].fillna("Unknown", inplace=True)
    for col in num_cols:
        df[col].fillna(df[col].median(), inplace=True)

    # Encode categorical
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # Scale numeric
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    # Save
    joblib.dump(encoders, ENCODER_PATH)
    joblib.dump(scaler, SCALER_PATH)
    df.to_csv(CLEAN_PATH, index=False)

    print(f"💾 Cleaned data saved: {CLEAN_PATH}")
    print(f"💾 Encoders saved: {ENCODER_PATH}")
    print(f"💾 Scaler saved: {SCALER_PATH}")

if __name__ == "__main__":
    load_and_clean_data()
