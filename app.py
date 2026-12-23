
import streamlit as st
import pandas as pd
import joblib

from database import save_prediction


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="StrokeGuard AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("rfmodel.pkl")


model = load_model()


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

.stApp {
    background: linear-gradient(135deg, #eef5fb 0%, #f8fbff 50%, #e8f5f4 100%);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer {
    visibility: hidden;
}

.hero {
    background: linear-gradient(120deg, #102b4e, #176b78);
    padding: 42px 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 12px 35px rgba(16,43,78,0.16);
}

.hero-label {
    color: #80e3d4;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 42px;
    font-weight: 700;
    margin: 0;
    color: white;
}

.hero-subtitle {
    color: #d8e9f2;
    font-size: 15px;
    margin-top: 12px;
    line-height: 1.7;
}

.section-title {
    color: #173653;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #718096;
    font-size: 13px;
    margin-bottom: 20px;
}

.stButton > button {
    background: linear-gradient(100deg, #087e83, #13a89a);
    color: white;
    border: none;
    border-radius: 12px;
    height: 52px;
    font-weight: 700;
    font-size: 16px;
    width: 100%;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #06666c, #0d9187);
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 7px 18px rgba(8,126,131,0.2);
}

.result-card {
    padding: 25px;
    border-radius: 18px;
    margin-top: 22px;
    text-align: center;
}

.high-risk {
    background: #fff0ef;
    border: 1px solid #ffc7c2;
    color: #a83232;
}

.low-risk {
    background: #eaf8f3;
    border: 1px solid #b6e6d2;
    color: #16734d;
}

.result-title {
    font-size: 25px;
    font-weight: 700;
    margin-bottom: 8px;
}

.result-description {
    font-size: 14px;
    line-height: 1.7;
}

.disclaimer {
    background: #fff8e8;
    border-left: 4px solid #e9ae42;
    padding: 15px 18px;
    border-radius: 8px;
    color: #745c2d;
    font-size: 13px;
    line-height: 1.7;
    margin-top: 25px;
}

.footer {
    text-align: center;
    color: #8191a3;
    font-size: 12px;
    padding-top: 35px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. HERO HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-label">AI-POWERED HEALTHCARE</div>
    <div class="hero-title">StrokeGuard AI 🧠</div>
    <div class="hero-subtitle">
        Intelligent Stroke Risk Prediction System<br>
        Understand your health indicators through machine learning.
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 5. PATIENT INFORMATION
# ==========================================

st.markdown("""
<div class="section-title">Patient Assessment</div>
<div class="section-subtitle">
Enter your information below to perform a stroke risk prediction.
</div>
""", unsafe_allow_html=True)


with st.container(border=True):

    st.markdown("### 👤 Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=30
        )

        ever_married = st.selectbox(
            "Marital Status",
            ["Yes", "No"]
        )

    with col2:
        work_type = st.selectbox(
            "Work Type",
            [
                "Private",
                "Self-employed",
                "Govt_job",
                "children",
                "Never_worked"
            ]
        )

        residence_type = st.selectbox(
            "Residence Type",
            ["Urban", "Rural"]
        )

    st.divider()

    st.markdown("### ❤️ Health Information")

    col3, col4 = st.columns(2)

    with col3:
        bmi_input = st.number_input(
            "BMI",
            min_value=10.0,
            max_value=80.0,
            value=25.0,
            step=0.1
        )

        avg_glucose_input = st.number_input(
            "Average Glucose Level (mmol/L)",
            min_value=0.1,
            max_value=40.0,
            value=5.5,
            step=0.1
        )

        hypertension = st.selectbox(
            "Hypertension",
            ["No", "Yes"]
        )

    with col4:
        heart_disease = st.selectbox(
            "Heart Disease",
            ["No", "Yes"]
        )

        smoking_status = st.selectbox(
            "Smoking Status",
            [
                "never smoked",
                "formerly smoked",
                "smokes",
                "Unknown"
            ]
        )


# ==========================================
# 6. ENCODE INPUT DATA
# ==========================================

gender_encoded = 1 if gender == "Male" else 0

ever_married_encoded = 1 if ever_married == "Yes" else 0

work_type_mapping = {
    "Private": 2,
    "Self-employed": 3,
    "Govt_job": 0,
    "children": 4,
    "Never_worked": 1
}

residence_encoded = 1 if residence_type == "Urban" else 0

hypertension_encoded = 1 if hypertension == "Yes" else 0

heart_disease_encoded = 1 if heart_disease == "Yes" else 0

smoking_mapping = {
    "never smoked": 2,
    "formerly smoked": 1,
    "smokes": 3,
    "Unknown": 0
}

work_type_encoded = work_type_mapping[work_type]

smoking_encoded = smoking_mapping[smoking_status]

# Convert mmol/L to mg/dL if the model was trained
# using glucose values in mg/dL.
avg_glucose_level = avg_glucose_input * 18.018

bmi = bmi_input


# ==========================================
# 7. PREDICTION BUTTON
# ==========================================

st.markdown("<br>", unsafe_allow_html=True)

predict_button = st.button(
    "🧠 Predict Stroke Risk",
    use_container_width=True
)


# ==========================================
# 8. PREDICTION AND RESULT
# ==========================================

if predict_button:

    if bmi <= 0 or avg_glucose_input <= 0:
        st.error("Please enter valid health information.")

    else:

        input_data = pd.DataFrame([{
            "gender": gender_encoded,
            "age": age,
            "hypertension": hypertension_encoded,
            "heart_disease": heart_disease_encoded,
            "ever_married": ever_married_encoded,
            "work_type": work_type_encoded,
            "Residence_type": residence_encoded,
            "avg_glucose_level": avg_glucose_level,
            "bmi": bmi,
            "smoking_status": smoking_encoded
        }])

        try:

            prediction = model.predict(input_data)[0]

            # Save prediction to Supabase
            database_record = {
                "gender": gender_encoded,
                "age": age,
                "hypertension": hypertension_encoded,
                "heart_disease": heart_disease_encoded,
                "ever_married": ever_married_encoded,
                "work_type": work_type_encoded,
                "Residence_type": residence_encoded,
                "avg_glucose_level": avg_glucose_level,
                "bmi": bmi,
                "smoking_status": smoking_encoded,
                "predicted_stroke": int(prediction)
            }

            try:
                save_prediction(database_record)
                st.success("Prediction saved successfully.")

            except Exception as db_error:
                st.warning(
                    "Prediction completed, but saving to the database failed."
                )
                st.caption(str(db_error))

            st.markdown("<br>", unsafe_allow_html=True)

            if prediction == 1:

                st.markdown("""
                <div class="result-card high-risk">
                    <div class="result-title">
                        ⚠️ Higher-Risk Prediction
                    </div>
                    <div class="result-description">
                        The machine learning model has classified this
                        assessment as a higher stroke-risk prediction.
                        Please seek medical advice for a proper assessment.
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.image(
                    "https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExZnZ0Z2F1OHNueWozZHh3YW9vbTNiZTdjY2txeGhwZWMwaDBweHh1MSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9cw/Mjk31gLRH3uQnKCsGX/giphy.gif",
                    use_container_width=True
                )

            else:

                st.markdown("""
                <div class="result-card low-risk">
                    <div class="result-title">
                        ✅ Lower-Risk Prediction
                    </div>
                    <div class="result-description">
                        The machine learning model has classified this
                        assessment as a lower stroke-risk prediction.
                        Continue maintaining healthy lifestyle habits.
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.image(
                    "https://media3.giphy.com/media/v1.Y2lkPTc5MGI3NjExZmg0b2twZXQzend6MDNzODI4dnUycGN1dGpwNXZ4NjY4dWl3MXg1cSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9cw/LpiVeIRgrqVsZJpM5H/giphy.gif",
                    use_container_width=True
                )

        except Exception as e:
            st.error("An error occurred during prediction.")
            st.exception(e)


# ==========================================
# 9. MEDICAL DISCLAIMER
# ==========================================

st.markdown("""
<div class="disclaimer">
    <b>Medical Disclaimer</b><br>
    This application is developed for educational and research purposes.
    Predictions are generated by a machine learning model and should not
    be considered a medical diagnosis. A lower-risk prediction does not
    guarantee that a person will not experience a stroke. Please consult
    a qualified healthcare professional for medical advice.
</div>
""", unsafe_allow_html=True)


# ==========================================
# 10. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    StrokeGuard AI · Machine Learning Healthcare Project<br>
    Designed for educational and research purposes.
</div>
""", unsafe_allow_html=True)


