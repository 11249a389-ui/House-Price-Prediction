
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Read CSV file
data = pd.read_csv("house_data.csv")

# Inputs (features)
X = data[['area', 'bedrooms', 'bathrooms', 'age']]

# Output (target)
y = data['price']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# New house details
new_house = [[1800, 3, 2, 4]]

# Predict price
predicted_price = model.predict(new_house)

print("Predicted House Price =", predicted_price[0])
from sklearn.metrics import r2_score

# Predict on test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = r2_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
area = int(input("Enter area: "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))
age = int(input("Enter house age: "))

new_house = [[area, bedrooms, bathrooms, age]]

predicted_price = model.predict(new_house)

print("Predicted House Price = ₹", round(predicted_price[0]))
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Read CSV file
data = pd.read_csv("house_data.csv")

# Features and target
X = data[['area', 'bedrooms', 'bathrooms', 'age']]
y = data['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save the model
pickle.dump(model, open('house_model.pkl', 'wb'))

print("Model saved successfully!")