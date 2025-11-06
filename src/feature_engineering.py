# src/feature_engineering.py

import pandas as pd
import numpy as np

def add_financial_features(df):
    """
    Adds engineered financial and demographic features:
    - DTI (Debt-to-Income Ratio)
    - EMI-to-Income Ratio
    - Savings Ratio
    - Affordability Index
    - Family Dependency Index
    """
    df = df.copy()

    # Avoid divide-by-zero
    df["monthly_salary"] = df["monthly_salary"].replace(0, np.nan)

    # 1️⃣ Debt-to-Income Ratio (DTI)
    df["dti_ratio"] = df["current_emi_amount"] / df["monthly_salary"]

    # 2️⃣ EMI-to-Income Ratio (Existing EMI burden)
    df["emi_to_income"] = (df["current_emi_amount"] + 1) / (df["monthly_salary"] + 1)

    # 3️⃣ Savings Ratio (After all expenses)
    total_expenses = (
        df["monthly_rent"]
        + df["travel_expenses"]
        + df["groceries_utilities"]
        + df["other_monthly_expenses"]
        + df["school_fees"]
        + df["college_fees"]
    )
    df["savings_ratio"] = (df["monthly_salary"] - total_expenses) / df["monthly_salary"]

    # 4️⃣ Affordability Index (Income + Balance + Fund vs Expenses)
    df["affordability_index"] = (
        (df["monthly_salary"] + df["bank_balance"] + df["emergency_fund"])
        / (total_expenses + 1)
    )

    # 5️⃣ Family Dependency Index (Dependents relative to family size)
    df["dependency_index"] = df["dependents"] / (df["family_size"] + 1)

    # Replace infinite or NaN with median
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)

    print("✅ Feature engineering completed successfully.")
    return df


if __name__ == "__main__":
    # Load cleaned dataset
    input_path = "data/emi_cleaned.csv"
    df = pd.read_csv(input_path)
    print(f"📂 Loaded cleaned data: {df.shape}")

    # Add engineered features
    df_features = add_financial_features(df)

    # Save enhanced dataset
    output_path = "data/emi_features.csv"
    df_features.to_csv(output_path, index=False)
    print(f"💾 Enhanced dataset saved to {output_path}")
