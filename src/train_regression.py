# src/train_regression.py
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Paths
DATA_PATH = "data/emi_features.csv"
MODEL_DIR = "models/"
os.makedirs(MODEL_DIR, exist_ok=True)

# 1️⃣ Load dataset
df = pd.read_csv(DATA_PATH)
print("✅ Loaded dataset:", df.shape)

# 2️⃣ Prepare data
target_col = "max_monthly_emi"
y = df[target_col]
X = df.drop(columns=[target_col, "emi_eligibility"], errors="ignore")

# Encode categorical
cat_cols = X.select_dtypes(include="object").columns
X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale numeric
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3️⃣ Train models
models = {
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(n_estimators=150, random_state=42),
    "XGBoostRegressor": XGBRegressor(n_estimators=150, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    results[name] = {
        "rmse": np.sqrt(mean_squared_error(y_test, preds)),
        "mae": mean_absolute_error(y_test, preds),
        "r2": r2_score(y_test, preds)
    }

# 4️⃣ Save best model
best_model_name = min(results, key=lambda k: results[k]["rmse"])
best_model = models[best_model_name]
joblib.dump(best_model, f"{MODEL_DIR}/best_regressor.joblib")
joblib.dump(scaler, f"{MODEL_DIR}/scaler_reg.joblib")

print("\n🏆 Best Model:", best_model_name)
print(pd.DataFrame(results).T)

# 5️⃣ Save report
pd.DataFrame(results).T.to_json("reports/reg_results.json", orient="index", indent=4)
print("📁 Regression report saved to reports/reg_results.json")
