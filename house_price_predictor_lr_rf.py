import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Step 1: Create dataset with multiple features
data = {
    'area_sqft': [800, 900, 1000, 1200, 1500, 1800, 2000, 1600, 1300, 1700],
    'bedrooms': [2, 2, 2, 3, 4, 3, 5, 3, 3, 4],
    'bathrooms': [1, 1, 2, 2, 3, 2, 4, 2, 2, 3],
    'age': [20, 25, 30, 10, 5, 12, 3, 8, 15, 7],
    'price': [140000, 160000, 200000, 300000, 400000, 320000, 600000, 350000, 280000, 420000]
}
df = pd.DataFrame(data)

# Step 2: Features & target
X = df[['area_sqft', 'bedrooms', 'bathrooms', 'age']]
y = df['price']

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Step 4: Train Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

# Step 5: Train Random Forest
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# Step 6: Evaluate Models
mae_lr = mean_absolute_error(y_test, y_pred_lr)
mse_lr = mean_squared_error(y_test, y_pred_lr)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
mse_rf = mean_squared_error(y_test, y_pred_rf)

print("Linear Regression - MAE:", mae_lr, "MSE:", mse_lr)
print("Random Forest - MAE:", mae_rf, "MSE:", mse_rf)

# Step 7: Visualize Actual vs Predicted Prices
plt.figure(figsize=(12,6))
plt.scatter(range(len(y_test)), y_test, color='blue', label='Actual Price')

# Linear Regression predictions
plt.scatter(range(len(y_test)), y_pred_lr, color='red', label='LR Predicted Price')
# Random Forest predictions
plt.scatter(range(len(y_test)), y_pred_rf, color='green', label='RF Predicted Price')

# Draw error lines for LR (red) and RF (green)
for i in range(len(y_test)):
    plt.plot([i, i], [y_test.iloc[i], y_pred_lr[i]], color='red', linestyle='--', alpha=0.5)
    plt.plot([i, i], [y_test.iloc[i], y_pred_rf[i]], color='green', linestyle='--', alpha=0.5)

plt.xlabel("House Index")
plt.ylabel("Price ($)")
plt.title("Linear Regression vs Random Forest Predictions (Multi-feature)")
plt.legend()
plt.show()

# Step 8: Predict a new house
new_house = pd.DataFrame([{
    'area_sqft': 1400,
    'bedrooms': 3,
    'bathrooms': 2,
    'age': 8
}])

pred_lr = lr_model.predict(new_house)
pred_rf = rf_model.predict(new_house)

print("Predicted Price (Linear Regression):", pred_lr[0])
print("Predicted Price (Random Forest):", pred_rf[0])
