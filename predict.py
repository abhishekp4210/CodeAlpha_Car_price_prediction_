
import pandas as pd
import joblib

# Load Saved Model
model_data = joblib.load("best_car_price_model.pkl")

model = model_data["model"]
columns = model_data["feature_columns"]

print("CAR PRICE PREDICTION SYSTEM")

# Take User Input
year = int(input("Enter manufacturing year: "))
present_price = float(input("Enter present price (in lakhs): "))
kms = int(input("Enter kilometers driven: "))

fuel = input("Enter fuel type (Petrol/Diesel/CNG): ")
seller = input("Enter seller type (Dealer/Individual): ")
transmission = input("Enter transmission (Manual/Automatic): ")
owner = int(input("Enter number of previous owners: "))

# Calculate Car Age
car_age = pd.Timestamp.now().year - year

# Prepare Input Data
data = {
    "Present_Price": [present_price],
    "Driven_kms": [kms],
    "Owner": [owner],
    "Car_Age": [car_age],
    "Fuel_Type_Diesel": [1 if fuel.lower() == "diesel" else 0],
    "Fuel_Type_Petrol": [1 if fuel.lower() == "petrol" else 0],
    "Selling_type_Individual": [1 if seller.lower() == "individual" else 0],
    "Transmission_Manual": [1 if transmission.lower() == "manual" else 0]
}

input_df = pd.DataFrame(data)

# Match Training Features
input_df = input_df.reindex(columns=columns, fill_value=0)

# Predict Price
prediction = model.predict(input_df)

print("\nPredicted Car Selling Price:")
print("Rs.", round(prediction[0], 2), "Lakhs")
