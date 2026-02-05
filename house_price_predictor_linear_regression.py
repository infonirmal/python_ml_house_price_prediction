import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np

# Step 1: Create dataset with multiple features
data = {
    'area_sqft': [800, 900, 1000, 1200, 1500, 1800, 2000, 1600, 1300, 1700],
    'bedrooms': [2, 2, 2, 3, 4, 3, 5, 3, 3, 4],
    'bathrooms': [1, 1, 2, 2, 3, 2, 4, 2, 2, 3],
    'age': [20, 25, 30, 10, 5, 12, 3, 8, 15, 7],
    'price': [140000, 160000, 200000, 300000, 400000, 320000, 600000, 350000, 280000, 420000]
}

df = pd.DataFrame(data)

# Step 2: Features & Target
X = df[['area_sqft', 'bedrooms', 'bathrooms', 'age']]
y = df['price']

# Step 3: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 4: Train Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Step 5: Predict on Test Set
y_pred = lr_model.predict(X_test)

# Step 6: Visualize Actual vs Predicted Prices
plt.figure(figsize=(10,6))
plt.scatter(range(len(y_test)), y_test, color='blue', label='Actual Price')
plt.scatter(range(len(y_test)), y_pred, color='red', label='Predicted Price')

# Draw vertical lines for prediction errors
for i in range(len(y_test)):
    plt.plot([i, i], [y_test.iloc[i], y_pred[i]], color='green', linestyle='--', alpha=0.6)

plt.xlabel("House Index")
plt.ylabel("Price ($)")
plt.title("Linear Regression Predictions vs Actual Prices (Multiple Features)")
plt.legend()
plt.show()

# Step 7: Print model coefficients
coeff_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': lr_model.coef_
})
print("Model Coefficients:")
print(coeff_df)
print("Intercept:", lr_model.intercept_)
