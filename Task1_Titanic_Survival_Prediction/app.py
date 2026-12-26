
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

# Load trained model
MODEL_PATH = Path(__file__).parent / "src" / "titanic_model.pkl"
model = joblib.load(MODEL_PATH)

# Application heading
st.title("🚢 Titanic Survival Prediction")
st.write(
    "Enter passenger information to predict "
    "whether the passenger would have survived."
)

# Passenger information form
st.header("Passenger Details")

with st.form("passenger_form"):

    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3]
    )

    sex = st.selectbox(
        "Gender",
        ["female", "male"]
    )

    age = st.number_input(
        "Age",
        min_value=0.0,
        max_value=100.0,
        value=25.0
    )

    sibsp = st.number_input(
        "Number of Siblings/Spouses",
        min_value=0,
        max_value=10,
        value=0
    )

    parch = st.number_input(
        "Number of Parents/Children",
        min_value=0,
        max_value=10,
        value=0
    )

    fare = st.number_input(
        "Ticket Fare",
        min_value=0.0,
        value=50.0
    )

    embarked = st.selectbox(
        "Port of Embarkation",
        ["S", "C", "Q"]
    )

    submitted = st.form_submit_button(
        "Predict Survival"
    )

# Make prediction
if submitted:

    passenger = pd.DataFrame({
        "Pclass": [pclass],
        "Age": [age],
        "SibSp": [sibsp],
        "Parch": [parch],
        "Fare": [fare],
        "Sex": [sex],
        "Embarked": [embarked]
    })

    prediction = model.predict(passenger)[0]

    probability = model.predict_proba(passenger)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("The model predicts: Passenger Survived! 🎉")
    else:
        st.error("The model predicts: Passenger Did Not Survive.")

    st.write(
        f"Estimated survival probability: {probability:.2%}"
    )

st.caption(
    "This application demonstrates a machine learning prediction. "
    "It does not guarantee historical outcomes."
)
