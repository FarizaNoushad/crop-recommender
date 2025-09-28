# app.py
import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title="Crop Recommendation", layout="centered")

st.title("Crop Recommendation System 🌱")
st.write("Enter soil & weather parameters and get crop recommendation.")

# Load model and label encoder
model = joblib.load("crop_model.joblib")
le = joblib.load("label_encoder.joblib")

# Create input widgets (default values are examples)
N = st.number_input("Nitrogen (N)", min_value=0, max_value=140, value=90)
P = st.number_input("Phosphorus (P)", min_value=0, max_value=140, value=42)
K = st.number_input("Potassium (K)", min_value=0, max_value=140, value=43)
temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0)
humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=80.0)
ph = st.number_input("pH value", min_value=0.0, max_value=14.0, value=6.5)
rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=5000.0, value=200.0)

if st.button("Recommend Crop"):
    sample = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    pred_code = model.predict(sample)[0]
    pred_crop = le.inverse_transform([pred_code])[0]
    st.success(f"Recommended Crop: **{pred_crop}**")

    # Show probabilities for each class if model supports predict_proba
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(sample)[0]
        classes = le.classes_
        df = pd.DataFrame({"Crop": classes, "Probability": probs})
        df = df.sort_values(by="Probability", ascending=False).reset_index(drop=True)
        st.write("Predicted probabilities:")
        st.dataframe(df)
