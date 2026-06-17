# houseprice_prediction.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
# Make sure the CSV file is in the same folder as this script
df = pd.read_csv("house.csv")

print("Sample data:")
print(df.head())

# -----------------------------
# 2. Features and Target
# -----------------------------
X = df[["area", "bedrooms", "bathrooms", "stories", "parking"]]
y = df["price"]

# -----------------------------
# 3. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Train Model
# -----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------------
# 5. Test Prediction
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# 6. Evaluation
# -----------------------------
print("\nModel Evaluation:")
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# -----------------------------
# 7. User Input Prediction
# -----------------------------
print("\nEnter details to predict house price:")

area = int(input("Area (sq ft): "))
bedrooms = int(input("Bedrooms: "))
bathrooms = int(input("Bathrooms: "))
stories = int(input("Stories: "))
parking = int(input("Parking: "))

# Create DataFrame with feature names (IMPORTANT)
input_data = pd.DataFrame(
    [[area, bedrooms, bathrooms, stories, parking]],
    columns=["area", "bedrooms", "bathrooms", "stories", "parking"]
)

predicted_price = model.predict(input_data)

print(f"\nPredicted House Price: ₹ {int(predicted_price[0])}")

