import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Title
st.title("Salary Prediction Model")

# Load dataset
df = pd.read_csv("data/Salary_dataset.csv")

# Dataset preview
st.subheader("Dataset Preview")
st.write(df.head())

# Features and target
X = df[['YearsExperience']]
y = df['Salary']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Mean Squared Error
mse = mean_squared_error(y_test, y_pred)

st.subheader("Mean Squared Error")
st.write(mse)

# Visualization
st.subheader("Salary Prediction Graph")

fig, ax = plt.subplots(figsize=(8,6))

ax.scatter(X_test, y_test)

ax.plot(X_test, y_pred)

ax.set_xlabel("Years of Experience")
ax.set_ylabel("Salary")

st.pyplot(fig)

# Predict salary section
st.subheader("Predict Salary")

experience = st.slider(
    "Select Years of Experience",
    0.0,
    20.0,
    1.0
)

predicted_salary = model.predict([[experience]])

st.write(f"Predicted Salary: ₹ {predicted_salary[0]:,.2f}")

st.success("Salary Prediction Model Completed Successfully!")