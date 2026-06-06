import joblib
import numpy as np

# Load saved model
model = joblib.load("california_housing_model.pkl")

print("California House Price Predictor")

MedInc = float(input("Median Income: "))
HouseAge = float(input("House Age: "))
AveRooms = float(input("Average Rooms: "))
AveBedrms = float(input("Average Bedrooms: "))
Population = float(input("Population: "))
AveOccup = float(input("Average Occupancy: "))
Latitude = float(input("Latitude: "))
Longitude = float(input("Longitude: "))

data = np.array([[
    MedInc,
    HouseAge,
    AveRooms,
    AveBedrms,
    Population,
    AveOccup,
    Latitude,
    Longitude
]])

prediction = model.predict(data)

print("\nPredicted House Value:")
print(f"{prediction[0]:.3f} ($100,000 units)")