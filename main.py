"""
===========================================
Project: Linear Regression-Employee Salary Prediction Pipeline
Author : Dikshit Sharma
===========================================

This project demonstrates a complete
Machine Learning preprocessing pipeline:

1. Missing Value Handling
2. Label Encoding
3. Feature Scaling
4. Train-Test Split
5. Linear Regression Model
6. Prediction
7. Model Evaluation
8. Visualization

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# Create Dataset
# ==========================================

data = {
    "gender": [
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female",
        "Male",
        "Female"
    ],

    "experience": [
        1,
        2,
        np.nan,
        4,
        5,
        6,
        7,
        8
    ],

    "salary": [
        25000,
        30000,
        35000,
        45000,
        55000,
        65000,
        75000,
        85000
    ]
}

df = pd.DataFrame(data)

print("\nOriginal Dataset")
print(df)

# ==========================================
# Missing Value Handling
# ==========================================

df["experience"] = df["experience"].fillna(
    df["experience"].mean()
)

# ==========================================
# Label Encoding
# ==========================================

encoder = LabelEncoder()

df["gender"] = encoder.fit_transform(
    df["gender"]
)

# ==========================================
# Features and Target
# ==========================================

X = df[["gender", "experience"]]

y = df["salary"]

# ==========================================
# Feature Scaling
# ==========================================

scaler = StandardScaler()

X = scaler.fit_transform(X)

# ==========================================
# Train Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Model Training
# ==========================================

model = LinearRegression()

model.fit(X_train, y_train)

# ==========================================
# Prediction
# ==========================================

predictions = model.predict(X_test)

print("\nActual Salaries")
print(y_test.values)

print("\nPredicted Salaries")
print(predictions)

# ==========================================
# Evaluation
# ==========================================

mae = mean_absolute_error(
    y_test,
    predictions
)

mse = mean_squared_error(
    y_test,
    predictions
)

r2 = r2_score(
    y_test,
    predictions
)

print("\nModel Evaluation")

print("MAE :", mae)
print("MSE :", mse)
print("R2 Score :", r2)

# ==========================================
# Visualization
# ==========================================

plt.figure(figsize=(6,4))

plt.scatter(
    y_test,
    predictions
)

plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")

plt.title(
    "Actual vs Predicted Salary"
)

plt.show()
