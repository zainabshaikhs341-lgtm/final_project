import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏠 California Housing Price Prediction")

# Load saved models
model = joblib.load("linear_regression_pca.pkl")
pca = joblib.load("pca_transformer.pkl")
scaler = joblib.load("scaler.pkl")

st.subheader("Enter House Features")

MedInc = st.slider("Median Income", 0.0, 15.0, 3.0)
HouseAge = st.slider("House Age", 1.0, 60.0, 20.0)
AveRooms = st.slider("Average Rooms", 1.0, 10.0, 5.0)
AveBedrms = st.slider("Average Bedrooms", 0.5, 5.0, 1.0)
Population = st.slider("Population", 1.0, 5000.0, 1000.0)
AveOccup = st.slider("Average Occupancy", 1.0, 6.0, 3.0)
Latitude = st.slider("Latitude", 32.0, 42.0, 36.0)
Longitude = st.slider("Longitude", -124.0, -114.0, -119.0)

# Prediction button
if st.button("Predict House Price"):
    input_data = np.array([[MedInc, HouseAge, AveRooms, AveBedrms,
                            Population, AveOccup, Latitude, Longitude]])

    input_scaled = scaler.transform(input_data)
    input_pca = pca.transform(input_scaled)
    prediction = model.predict(input_pca)

    st.success(f"🏡 Predicted Median House Value: ${prediction[0]*100000:,.0f}")
