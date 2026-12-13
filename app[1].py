
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("titanic_model.pkl")

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

st.title("Titanic Survival Prediction App")

st.write(
    "Enter passenger details to predict the passenger's survival."
)

st.divider()

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

age = st.slider(
    "Passenger Age",
    1,
    80,
    25
)

fare = st.slider(
    "Ticket Fare",
    0.0,
    513.0,
    30.0
)

sex = 1 if gender == "Female" else 0

if st.button("Predict Survival", use_container_width=True):

    input_data = pd.DataFrame({
        "pclass": [pclass],
        "sex": [sex],
        "age": [age],
        "fare": [fare]
    })

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Prediction: Survived")
    else:
        st.error("Prediction: Did not survive")

    st.metric(
        "Predicted Survival Probability",
        f"{probability * 100:.2f}%"
    )

st.divider()

st.caption(
    "Educational machine learning demonstration. "
    "Predictions are not historical facts or guarantees."
)
