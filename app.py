import streamlit as st
import pickle
import numpy as np

# Load the trained KMeans model
with open("kmeans.pkl", "rb") as file:
    model = pickle.load(file)

st.title("KMeans Clustering Prediction")

st.write("Enter the value to predict its cluster:")

# User input
input_value = st.number_input("Enter a number:", value=0.0)

# Prepare input data (2D array as required by scikit-learn)
input_data = np.array([[input_value]])

# Predict the cluster
cluster = model.predict(input_data)[0]

st.success(f"The predicted cluster is: {cluster}")
