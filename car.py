# ---------- IMPORT LIBRARIES ----------
import pandas as pd
import numpy as np  

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

import matplotlib.pyplot as plt


# ---------- LOAD DATASET ----------
# Make sure this Excel file is in SAME folder as car.py
data = pd.read_excel("car_dataset_with_added_features.xlsx")

print("\n Original Dataset:")
print(data.head())


# ---------- FEATURE ENGINEERING ----------
# Create new column Car Age
current_year = 2026
data["Car_Age"] = current_year - data["Year"]

# Drop Year column
data.drop("Year", axis=1, inplace=True)

print("\n After Feature Engineering:")
print(data.head())


# ---------- DROP UNNECESSARY COLUMN ----------
# Car name is not useful for regression
data.drop("Car_Name", axis=1, inplace=True)


# ---------- ENCODING CATEGORICAL DATA ----------
# Convert text columns into numbers
data = pd.get_dummies(data, drop_first=True)

print("\n After Encoding:")
print(data.head())


# ---------- SCALING NUMERICAL FEATURES ----------
scaler = StandardScaler()

num_cols = data.drop("Selling_Price", axis=1).columns
data[num_cols] = scaler.fit_transform(data[num_cols])

print("\n After Scaling:")
print(data.head())


# ---------- DEFINE FEATURES AND TARGET ----------
X = data.drop("Selling_Price", axis=1)
y = data["Selling_Price"]


# ---------- SPLIT DATA ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n Data Split Completed")


# ---------- TRAIN MODEL ----------
model = LinearRegression()
model.fit(X_train, y_train)

print("\n Model Training Completed")


# ---------- PREDICTION ----------
y_pred = model.predict(X_test)


# ---------- MODEL EVALUATION ----------
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n Model Evaluation Results:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)


# ---------- SAMPLE PREDICTION ----------
print("\n Sample Predictions:")
print(y_pred[:5])


errors = y_test - y_pred

plt.figure()
plt.hist(errors)

plt.title("Prediction Error Distribution")
plt.xlabel("Error")
plt.ylabel("Frequency")

plt.show()
