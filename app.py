import os
import streamlit as st
import pandas as pd
import joblib

# Load model path
BASE_DIR = os.path.dirname(__file__)
model_path = os.path.join(BASE_DIR, "model", "decision_tree_model.pkl")

# Load saved model, features, and encoders
model, feature_columns, label_encoders = joblib.load(model_path)

# App title
st.title("Titanic Survival Prediction - using Decision Tree")

# Collect inputs from user
user_input = {}
for col in feature_columns:
    if col in label_encoders:
        options = list(label_encoders[col].classes_)
        value = st.selectbox(f"Select {col}:", options)
        user_input[col] = label_encoders[col].transform([value])[0]
    else:
        value = st.number_input(f"Enter {col}:", value=0.0)
        user_input[col] = value

# Convert inputs to DataFrame
input_df = pd.DataFrame([user_input])

# Predict button
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    result = "Survived" if prediction == 1 else "Did Not Survive"
    st.success(f"Prediction: {result}")

    # Show probabilities
    probs = model.predict_proba(input_df)[0]
    st.write("Survival Probability:", probs[1])
    st.write("Not Surviving Probability:", probs[0])
