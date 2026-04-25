import streamlit as st
import pickle
import numpy as np

# Load model & scaler
model = pickle.load(open("kmeans_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Human Activity Cluster Prediction")

st.write("Enter sensor values (or use default values):")

# 561 features (HAR dataset)
values = []
for i in range(561):
    val = st.number_input(f"Feature {i+1}", value=0.0)
    values.append(val)

# Predict button
if st.button("Predict Cluster"):
    data = np.array(values).reshape(1, -1)
    data_scaled = scaler.transform(data)
    result = model.predict(data_scaled)

    st.success(f"Predicted Cluster: {result[0]}")
