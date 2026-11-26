
import joblib
import streamlit as st
import pandas as pd

# Load saved files
model = joblib.load("KNN.pkl")
scaler = joblib.load("scaler_heart.pkl")
e_C = joblib.load("columns.pkl")

st.title("Heart Disease Prediction")
st.markdown("Provide the following details")

# User inputs
age = st.slider("Age", 18, 100, 40)

sex = st.selectbox("Sex", ["Male", "Female"])

chest_pain = st.selectbox(
    "Chest Pain Type", ["ATA", "NAP", "TA", "ASY"]
)

resting_bp = st.number_input(
    "Resting Blood Pressure (mm Hg)", 80, 200, 140
)

cholesterol = st.number_input(
    "Cholesterol (mg/dl)", 100, 600, 200
)

resting_ecg = st.selectbox(
    "Resting ECG", ["Normal", "ST", "LVH"]
)

fasting_bs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl", [0, 1]
)

max_hr = st.slider("Maximum Heart Rate", 60, 220, 150)

exercise_angina = st.selectbox(
    "Exercise-Induced Angina", ["Yes", "No"]
)

oldpeak = st.slider(
    "Oldpeak (ST Depression)", 0.0, 6.0, 1.0
)

st_slope = st.selectbox(
    "ST Slope", ["Up", "Flat", "Down"]
)

if st.button("Predict"):

    # Convert user selections into training categories
    sex_value = "M" if sex == "Male" else "F"

    angina_value = "Y" if exercise_angina == "Yes" else "N"

    # Create input dictionary
    r_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,

        "Sex_" + sex_value: 1,

        "ChestPainType_" + chest_pain: 1,

        "RestingECG_" + resting_ecg: 1,

        "ExerciseAngina_" + angina_value: 1,

        "ST_Slope_" + st_slope: 1
    }

    # Convert dictionary into DataFrame
    input_df = pd.DataFrame([r_input])

    # Add missing dummy columns
    for col in e_C:
        if col not in input_df.columns:
            input_df[col] = 0

    # Arrange columns in training order
    input_df = input_df[e_C]

    # Scale ONLY numerical columns
    num_cols = [
        "Age",
        "RestingBP",
        "Cholesterol",
        "FastingBS",
        "MaxHR",
        "Oldpeak"
    ]

    input_df[num_cols] = scaler.transform(
        input_df[num_cols]
    )

    # Predict using all 20 features
    prediction = model.predict(input_df)[0]

    # Display result
    if prediction == 1:
        st.error("High Risk Of Heart Disease")
    else:
        st.success("Low Risk Of Heart Disease")
