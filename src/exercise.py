"""
==============================================================================
DAY 2: INTERN HANDS-ON EXERCISE — FULL ML LIFECYCLE ON HOUSING DATASET
==============================================================================
Now it's your turn! Having seen the Titanic ML lifecycle demonstration, 
your task is to implement the end-to-end ML lifecycle on the Housing dataset (`data/housing.csv`).

Task: Regression (Predicting house price in USD)

Instructions:
-------------
1. Complete all `# TODO` markers below using simple Pandas and Scikit-Learn.
2. Run this script using: python days/day-2/src/exercise.py
"""

import os
import joblib
import pandas as pd
import numpy as np

# Import scikit-learn helper functions
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def main():
    print("=" * 70)
    print("  DAY 2 HANDS-ON EXERCISE: ML LIFECYCLE ON HOUSING DATASET")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # TODO 1: Load Dataset
    # -------------------------------------------------------------------------
    print("\n--- STAGE 1: Load Data & Inspect ---")
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "housing.csv")
    
    # --- YOUR CODE HERE ---

    df = pd.read_csv(data_path)
    # ----------------------

    if df is None:
        raise NotImplementedError("TODO 1: Load dataset using pd.read_csv(data_path)!")

    print(f"Data Loaded: {df.shape[0]} rows, {df.shape[1]} columns.")
    print("First 5 rows:")
    print(df.head())

    # -------------------------------------------------------------------------
    # TODO 2: Exploratory Data Analysis & Fill Missing Values
    # -------------------------------------------------------------------------
    print("\n--- STAGE 2: EDA & Missing Values ---")
    print("Missing values count:")
    print(df.isnull().sum())

    df['age'] = df['age'].fillna(df['age'].median())
    

    # -------------------------------------------------------------------------
    # TODO 3: One-Hot Encoding & Train/Test Split
    # -------------------------------------------------------------------------
    print("\n--- STAGE 3: Encoding & Train/Test Split ---")
    # Convert text column 'location' into numeric 0/1 columns using pd.get_dummies
    # --- YOUR CODE HERE ---
    df_encoded = pd.get_dummies(df, columns=['location'], dtype=int)
    # ----------------------

    if df_encoded is None:
        raise NotImplementedError("TODO 3: Encode location using pd.get_dummies!")

    # Separate X (all features except 'price') and y ('price')
    # --- YOUR CODE HERE ---
    X = df_encoded.drop(columns=['price'])
    y = df_encoded['price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # ----------------------

    if X_train is None:
        raise NotImplementedError("TODO 3: Separate X and y, and call train_test_split!")

    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    # -------------------------------------------------------------------------
    # TODO 4: Train Linear Regression Model
    # -------------------------------------------------------------------------
    print("\n--- STAGE 4: Model Training ---")
    # --- YOUR CODE HERE ---
    model = LinearRegression()
    # Fit the model on training data:
    model.fit(X_train, y_train)
    # ----------------------

    if model is None:
        raise NotImplementedError("TODO 4: Build and fit LinearRegression model!")

    # -------------------------------------------------------------------------
    # TODO 5: Evaluate Model Metrics (MAE, RMSE, R2)
    # -------------------------------------------------------------------------
    print("\n--- STAGE 5: Evaluation ---")
    # --- YOUR CODE HERE ---
    preds = model.predict(X_test)
    # ----------------------

    if preds is None:
        raise NotImplementedError("TODO 5: Generate predictions using model.predict(X_test)!")

    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"Linear Regression MAE:  ${mae:,.2f}")
    print(f"Linear Regression RMSE: ${rmse:,.2f}")
    print(f"Linear Regression R²:   {r2:.4f}")

    # -------------------------------------------------------------------------
    # TODO 6: Save Model & Predict on New House Sample
    # -------------------------------------------------------------------------
    print("\n--- STAGE 6: Model Persistence & Inference ---")
    model_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, "my_housing_model.joblib")

    # --- YOUR CODE HERE ---
    # Save trained model to save_path:
    joblib.dump(model, save_path)
    loaded_model = joblib.load(save_path)
    # ----------------------

    # Take a sample house from X_test to test inference
    sample_house = X_test.iloc[[0]]

    # Once loaded_model is ready:
    predicted_price = loaded_model.predict(sample_house)[0]
    actual_price = y_test.iloc[0]
    print(f"Predicted Price: ${predicted_price:,.2f} (Actual Price: ${actual_price:,.2f})")

    print("\n" + "=" * 70)
    print("CONGRATULATIONS: You successfully ran the simple ML cycle!")
    print("=" * 70)


if __name__ == "__main__":
    main()
