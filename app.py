import streamlit as st
import pickle
import numpy as np

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    MODEL_PATH = "kmeans.pkl"   # your uploaded file name
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

st.title("K-Means Clustering Prediction App")
st.write("This app predicts the cluster for the given input values.")

# -----------------------------
# User Inputs
# -----------------------------
st.subheader("Enter Feature Values")

# You MUST enter the SAME number of features used in training
# Change these fields based on your dataset columns

f1 = st.number_input("Feature 1", value=0.0)
f2 = st.number_input("Feature 2", value=0.0)
f3 = st.number_input("Feature 3", value=0.0)
f4 = st.number_input("Feature 4", value=0.0)

# Combine features into array
input_data = np.array([[f1, f2, f3, f4]])

# -----------------------------
# Predict Cluster
# -----------------------------
if st.button("Predict Cluster"):
    cluster = model.predict(input_data)[0]
    st.success(f"Predicted Cluster: {cluster}")
