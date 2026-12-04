
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Dataset
df = pd.read_csv("dataset/car data.csv")

# 2. Display First Five Rows
print("First Five Rows:")
print(df.head())

# 3. Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# 4. Dataset Information
print("\nDataset Information:")
df.info()

# 5. Statistical Description
print("\nStatistical Description:")
print(df.describe())

# 6. Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# 7. Check Duplicate Records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 8. Remove Duplicate Records
df = df.drop_duplicates()

print("\nShape After Removing Duplicates:")
print(df.shape)

# 9. Check Data Types
print("\nData Types:")
print(df.dtypes)

# 10. Check Categorical Values
print("\nFuel Types:")
print(df["Fuel_Type"].unique())

print("\nSelling Types:")
print(df["Selling_type"].unique())

print("\nTransmission Types:")
print(df["Transmission"].unique())

# 11. Display Final Dataset
print("\nFinal Dataset:")
print(df.head())

print("\nData Cleaning Completed Successfully!")


# STEP 3: EXPLORATORY DATA ANALYSIS

# 1. Selling Price Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Selling_Price"], kde=True)
plt.title("Distribution of Selling Price")
plt.xlabel("Selling Price")
plt.ylabel("Frequency")
plt.show()

# 2. Present Price vs Selling Price
plt.figure(figsize=(8, 5))
sns.scatterplot(x="Present_Price", y="Selling_Price", data=df)
plt.title("Present Price vs Selling Price")
plt.xlabel("Present Price")
plt.ylabel("Selling Price")
plt.show()

# 3. Year vs Selling Price
plt.figure(figsize=(8, 5))
sns.scatterplot(x="Year", y="Selling_Price", data=df)
plt.title("Year vs Selling Price")
plt.xlabel("Manufacturing Year")
plt.ylabel("Selling Price")
plt.show()

# 4. Fuel Type vs Selling Price
plt.figure(figsize=(8, 5))
sns.boxplot(x="Fuel_Type", y="Selling_Price", data=df)
plt.title("Fuel Type vs Selling Price")
plt.show()

# 5. Transmission vs Selling Price
plt.figure(figsize=(8, 5))
sns.boxplot(x="Transmission", y="Selling_Price", data=df)
plt.title("Transmission vs Selling Price")
plt.show()

# 6. Correlation Heatmap
plt.figure(figsize=(9, 6))
sns.heatmap(df.corr(numeric_only=True),
            annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

print("EDA Completed Successfully!")


# STEP 4: DATA PREPROCESSING

# 1. Create Car Age Feature
df["Car_Age"] = pd.Timestamp.now().year - df["Year"]

# 2. Remove Unnecessary Columns
df = df.drop(["Car_Name", "Year"], axis=1)

# 3. Separate Input and Output Features
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# 4. Convert Categorical Data into Numerical Data
X = pd.get_dummies(X, drop_first=True, dtype=int)

# 5. Display Processed Data
print("\nProcessed Input Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nInput Shape:", X.shape)
print("Output Shape:", y.shape)

print("\nData Preprocessing Completed!")


# STEP 5: TRAIN TEST SPLIT

from sklearn.model_selection import train_test_split

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Display Dataset Size
print("\nTraining and Testing Data:")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

print("\nTrain Test Split Completed!")


# STEP 6: LINEAR REGRESSION MODEL

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Create Model
lr_model = LinearRegression()

# Train Model
lr_model.fit(X_train, y_train)

# Make Predictions
lr_pred = lr_model.predict(X_test)

# Evaluate Model
print("\nLINEAR REGRESSION RESULTS")

print("R2 Score:", r2_score(y_test, lr_pred))

print("MAE:", mean_absolute_error(y_test, lr_pred))

print("MSE:", mean_squared_error(y_test, lr_pred))

print("RMSE:", np.sqrt(mean_squared_error(y_test, lr_pred)))


# STEP 7: RANDOM FOREST REGRESSION

from sklearn.ensemble import RandomForestRegressor

# Create Model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

# Train Model
rf_model.fit(X_train, y_train)

# Make Predictions
rf_pred = rf_model.predict(X_test)

# Evaluate Model
print("\nRANDOM FOREST RESULTS")

print("R2 Score:", r2_score(y_test, rf_pred))

print("MAE:", mean_absolute_error(y_test, rf_pred))

print("MSE:", mean_squared_error(y_test, rf_pred))

print("RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))


# STEP 8: MODEL COMPARISON

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "R2 Score": [
        r2_score(y_test, lr_pred),
        r2_score(y_test, rf_pred)
    ],
    "MAE": [
        mean_absolute_error(y_test, lr_pred),
        mean_absolute_error(y_test, rf_pred)
    ]
})

print("\nMODEL COMPARISON")
print(results) 


# STEP 9: SELECT BEST MODEL

# Calculate Model Scores
lr_score = r2_score(y_test, lr_pred)
rf_score = r2_score(y_test, rf_pred)

# Select Best Model
if rf_score > lr_score:
    best_model = rf_model
    best_name = "Random Forest"
else:
    best_model = lr_model
    best_name = "Linear Regression"

print("\nBEST MODEL:", best_name)

# STEP 10: SAVE BEST MODEL

import joblib

model_data = {
    "model": best_model,
    "feature_columns": list(X.columns)
}

joblib.dump(model_data, "best_car_price_model.pkl")

print("\nBest Model Saved Successfully!")
