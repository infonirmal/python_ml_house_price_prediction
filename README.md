# python_ml_house_price_prediction
House Price Prediction using Linear Regression &amp; Random Forest
# 🏠 House Price Prediction using Machine Learning

## 📌 Project Overview
This project focuses on predicting house prices using Machine Learning regression techniques.
Two models are implemented and compared:

- **Linear Regression**
- **Random Forest Regressor**

The goal is to understand how different ML models perform on structured housing data and
to evaluate them using standard regression metrics.

---

## 📊 Dataset
The dataset contains housing-related features that influence house prices.

### Features
- **area_sqft** – Size of the house in square feet  
- **bedrooms** – Number of bedrooms  
- **bathrooms** – Number of bathrooms  
- **age** – Age of the house (years)

### Target
- **price** – House price

The dataset is cleaned and preprocessed before training the models.

---

## 🧠 Machine Learning Models Used

### 1️⃣ Linear Regression
- Assumes a linear relationship between features and house price
- Easy to interpret
- Acts as a baseline model

### 2️⃣ Random Forest Regressor
- Ensemble model built using multiple decision trees
- Handles non-linear relationships
- Reduces overfitting compared to a single decision tree

---

## ⚙️ ML Workflow

1. Load and explore the dataset  
2. Perform feature selection  
3. Split data into training and testing sets  
4. Train models (Linear Regression & Random Forest)  
5. Evaluate performance using error metrics  
6. Compare predictions visually and numerically  

---

## 📈 Evaluation Metrics

The models are evaluated using:

- **Mean Absolute Error (MAE)**  
  Measures the average absolute difference between predicted and actual prices.

- **Mean Squared Error (MSE)**  
  Penalizes larger errors more heavily by squaring them.

Lower MAE and MSE indicate better model performance.

---

## 🔍 Results & Observations

- Linear Regression performs reasonably well but struggles with complex patterns.
- Random Forest captures non-linear relationships more effectively.
- Random Forest achieves **lower MAE and MSE**, making it the better model for this dataset.

---

## 📊 Visualizations

- Actual vs Predicted house prices  
- Error comparison between models  
- Feature importance from Random Forest  

These plots help in understanding model behavior and performance.

---

## 🛠 Tech Stack

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **Matplotlib**

---

## 📁 Project Structure

