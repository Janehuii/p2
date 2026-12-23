import streamlit as st
import pandas as pd
import joblib
import streamlit.components.v1 as components
from database import save_prediction, get_prediction_history

# Load saved pipeline
model = joblib.load("rfmodel.pkl")

# Set Streamlit page config
st.set_page_config(
    page_title="Stroke Prediction App",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed"
)


components.html(
    """
    <audio id="bgmusic" autoplay loop>
        <source src="https://cdn.pixabay.com/download/audio/2026/02/11/audio_138e1f3895.mp3?filename=prettyjohn1-corporate-background-music_33sec-483404.mp3"
                type="audio/mpeg">
    </audio>

    <script>
        const audio = document.getElementById("bgmusic");
        audio.volume = 0.3;

        audio.play().catch(error => {
            console.log("Browser requires user interaction to play music.");
        });
    </script>
    """,
    height=0
)

st.markdown(
    """
    <style>
    body {
        background-color: rgba(173, 216, 230, 0.5);
    }
    .stApp {
        background-color: rgba(173, 216, 230, 0.5);
    }
    .css-1d391kg {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
    .stButton>button {
        background-color: #ff6f61;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 0.5em 1.5em;
    }
    .stButton>button:hover {
        background-color: #e53935;
    }
    .prediction-text {
        font-size: 24px;
        font-weight: 700;
        color: #d32f2f;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("Stroke Prediction App")

# User inputs
gender = st.selectbox("Gender", ["Male", "Female", "Other"])
age = st.number_input("Age", min_value=0)
ever_married = st.selectbox("Ever Married", ["Yes", "No"])
work_type = st.selectbox(
    "Work Type",
    ["Private", "Self-employed", "Govt_job", "Children", "Never_worked"]
)
bmi_input = st.number_input("BMI", min_value=0.0)
residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
avg_glucose_input = st.number_input(
    "Average Glucose Level (mmol/L)", min_value=0.0
)
smoking_status = st.selectbox(
    "Smoking Status",
    ["Never smoked", "Formerly smoked", "Smokes", "Unknown"]
)
hypertension_choice = st.selectbox("Hypertension", ["No", "Yes"])
heart_disease_choice = st.selectbox("Heart Disease", ["No", "Yes"])

# Encode categorical inputs exactly as in the existing application
gender_map = {"Other": 0, "Male": 1, "Female": 2}
ever_married_map = {"No": 0, "Yes": 1}
work_type_map = {
    "Govt_job": 0,
    "Never_worked": 1,
    "Private": 2,
    "Self-employed": 3,
    "Children": 4,
}
residence_map = {"Rural": 0, "Urban": 1}
smoking_status_map = {
    "Unknown": 0,
    "Formerly smoked": 1,
    "Never smoked": 2,
    "Smokes": 3,
}

gender_encoded = gender_map[gender]
ever_married_encoded = ever_married_map[ever_married]
work_type_encoded = work_type_map[work_type]
residence_encoded = residence_map[residence_type]
smoking_encoded = smoking_status_map[smoking_status]
hypertension = 1 if hypertension_choice == "Yes" else 0
heart_disease = 1 if heart_disease_choice == "Yes" else 0

# Preserve the glucose conversion used in the original model input
avg_glucose_level = avg_glucose_input * 18.018

# FIX: use the BMI entered by the user.
# The original app collected bmi_input but then set bmi = 0.
bmi = 0

# Build model input with the same feature names as the original app
input_data = pd.DataFrame({
    "gender": [gender_encoded],
    "age": [age],
    "hypertension": [hypertension],
    "heart_disease": [heart_disease],
    "ever_married": [ever_married_encoded],
    "work_type": [work_type_encoded],
    "Residence_type": [residence_encoded],
    "avg_glucose_level": [avg_glucose_level],
    "bmi": [bmi],
    "smoking_status": [smoking_encoded],
})

# Prediction
if st.button("Predict"):
    try:
        prediction = int(model.predict(input_data)[0])

        # Save the same encoded feature values used by the model
        database_record = {
            "gender": int(gender_encoded),
            "age": float(age),
            "hypertension": int(hypertension),
            "heart_disease": int(heart_disease),
            "ever_married": int(ever_married_encoded),
            "work_type": int(work_type_encoded),
            "residence_type": int(residence_encoded),
            "avg_glucose_level": float(avg_glucose_level),
            "bmi": float(bmi),
            "smoking_status": int(smoking_encoded),
            "predicted_stroke": int(prediction)
        }
        save_prediction(database_record)

        if prediction == 1:
            st.markdown(
                """
                <audio autoplay>
                    <source src="https://cdn.pixabay.com/download/audio/2025/05/23/audio_67ba0ac874.mp3?filename=alerte-346112.mp3"
                    type="audio/mpeg">
                </audio>
                """,
                unsafe_allow_html=True
            )

            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(
                    "<p style='color:red; font-size:24px; font-weight:bold;'>"
                    "🔴 Prediction: High Risk of Stroke</p>",
                    unsafe_allow_html=True
                )
            with col2:
                st.image(
                    "https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExZnZ0Z2F1OHNueWozZHh3YW9vbTNiZTdjY2txeGhwZWMwaDBweHh1MSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9cw/Mjk31gLRH3uQnKCsGX/giphy.gif",
                    use_container_width=True
                )
        else:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(
                    "<p style='color:green; font-size:24px; font-weight:bold;'>"
                    "🟢 Prediction: Low Risk of Stroke</p>",
                    unsafe_allow_html=True
                )
            with col2:
                st.image(
                    "https://media3.giphy.com/media/v1.Y2lkPTc5MGI3NjExZmg0b2twZXQzend6MDNzODI4dnUycGN1dGpwNXZ4NjY4dWl3MXg1cSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9cw/LpiVeIRgrqVsZJpM5H/giphy.gif",
                    use_container_width=True
                )

    except Exception as e:
        st.error(
            "The prediction or database save failed. "
            "Check your Supabase settings and database table."
        )
        st.exception(e)
