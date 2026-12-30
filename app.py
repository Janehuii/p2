
import streamlit as st
import pandas as pd
import joblib
import streamlit.components.v1 as components
from database import save_prediction


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="StrokeGuardian",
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
components.html("""
<div style="text-align:center;">
    <audio id="bgmusic" loop>
        <source src="https://cs1.mp3.pm/download/191549805/RlZYcy9kc2FWWWZsQnUyUmNMRFN6Q0IyTGlsallGTmlqNXNKemNDUHhVWDNZRWcyS1BibUZjQXRqVWNrN2pmV1BwYkUxVmsvSGdCUldoMjJGdWNCemtnTkExVHZqL2tqaTlhbFQvMy9aaU1ndjFQZytkdkNrTFdZUWlDR2E0MW8/Shin_Giwon_Piano_-_Viva_La_Vida_(mp3.pm).mp3"
        type="audio/mpeg">
    </audio>

    <button onclick="toggleMusic()" id="musicBtn"
    style="background:#D4AF37;color:#172033;
    border:none;padding:10px 22px;border-radius:25px;
    font-weight:bold;cursor:pointer;">
        ▶ Play Music
    </button>
</div>

<script>
const audio = document.getElementById("bgmusic");
audio.volume = 0.15;

function toggleMusic() {
    const btn = document.getElementById("musicBtn");

    if (audio.paused) {
        audio.play().then(() => {
            btn.innerHTML = "⏸ Pause Music";
        }).catch(error => {
            btn.innerHTML = "Unable to play music";
        });
    } else {
        audio.pause();
        btn.innerHTML = "▶ Play Music";
    }
}
</script>
""", height=0)
# ==========================================
# 3. CUSTOM CSS
# ==========================================


st.markdown("""
<style>
#MainMenu {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    display: none !important;
}

footer {
    display: none !important;
}

.stAppDeployButton {
    display: none !important;
}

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

/* PATIENT INFORMATION WHITE CONTAINER */
.st-key-patient_info {
    background-color: #ffffff !important;
    border: 1px solid #dce5ed !important;
    border-radius: 18px !important;
    padding: 25px !important;
    box-shadow: 0 5px 18px rgba(16, 43, 78, 0.08);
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
    font-size: 20px;
    margin-top: 12px;
    line-height: 1.7;
}

.section-title {
    color: #173653;
    font-size: 24px;
    font-weight: 700;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #718096;
    font-size: 18px;
    font-weight: 400;
    margin-bottom: 20px;
}
/* =================================
   INPUT VARIABLE LABELS - BOLD
================================= */

/* MAKE ALL INPUT LABELS BIGGER AND BOLDER */

.stSelectbox [data-testid="stWidgetLabel"] p,
.stNumberInput [data-testid="stWidgetLabel"] p,
.stTextInput [data-testid="stWidgetLabel"] p,
.stDateInput [data-testid="stWidgetLabel"] p,
.stRadio [data-testid="stWidgetLabel"] p,
.stSlider [data-testid="stWidgetLabel"] p {

    font-size: 20px !important;
    font-weight: 600 !important;
    color: #102b4e !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* =================================
   DROPDOWN ANSWERS - NORMAL
================================= */

.stSelectbox div[data-baseweb="select"] span {
    font-size: 18px !important;
    font-weight: 400 !important;
    color: #173653 !important;
}

/* =================================
   NUMBER INPUT ANSWERS - NORMAL
================================= */

.stNumberInput input {
    font-size: 18px !important;
    font-weight: 400 !important;
    color: #173653 !important;
}

/* =================================
   TEXT INPUT ANSWERS - NORMAL
================================= */

.stTextInput input {
    font-size: 18px !important;
    font-weight: 400 !important;
}

/* =================================
   RADIO OPTIONS - NORMAL
================================= */

.stRadio div[role="radiogroup"] label p {
    font-size: 18px !important;
    font-weight: 400 !important;
    color: #173653 !important;
}

div[data-testid="stButton"] > button {
    background-color: #16a34a !important;
    background-image: linear-gradient(100deg, #16a34a, #22c55e) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    height: 75px !important;
    min-height: 75px !important;
    width: 100% !important;
}

div[data-testid="stButton"] > button p {
    font-size: 24px !important;
    font-weight: 900 !important;
    color: #ffffff !important;
}
}

/* Hover effect */
.stButton > button:hover {
    background: linear-gradient(100deg, #15803d, #16a34a) !important;
    color: #ffffff !important;
    transform: translateY(-2px);
    box-shadow: 0 7px 18px rgba(22,163,74,0.25);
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
    <div class="hero-label">HEALTHCARE APP</div>
    <div class="hero-title">StrokeGuardian 🧠</div>
    <div class="hero-subtitle">
        Stroke Risk Prediction System<br>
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


with st.container(border=True, key="patient_info"):
  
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

gender_map = {
    "Male": 1,
    "Female": 2
}

ever_married_map = {
    "No": 0,
    "Yes": 1
}

work_type_map = {
    "Govt_job": 0,
    "Never_worked": 1,
    "Private": 2,
    "Self-employed": 3,
    "children": 4
}

residence_map = {
    "Rural": 0,
    "Urban": 1
}

smoking_status_map = {
    "Unknown": 0,
    "formerly smoked": 1,
    "never smoked": 2,
    "smokes": 3
}

gender_encoded = gender_map[gender]
ever_married_encoded = ever_married_map[ever_married]
work_type_encoded = work_type_map[work_type]
residence_encoded = residence_map[residence_type]
smoking_encoded = smoking_status_map[smoking_status]

hypertension_encoded = 1 if hypertension == "Yes" else 0
heart_disease_encoded = 1 if heart_disease == "Yes" else 0

bmi = 0

# Convert glucose only if the model expects mg/dL
avg_glucose_level = avg_glucose_input * 18.018


# ==========================================
# 7. PREDICTION BUTTON
# ==========================================

st.markdown("<br>", unsafe_allow_html=True)

predict_button = st.button(
    "🧠 Predict",
    use_container_width=True
)


# ==========================================
# 8. PREDICTION AND RESULT
# ==========================================


if predict_button:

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

        # Make prediction
        prediction = int(model.predict(input_data)[0])

        # Calculate prediction probability
        probability = model.predict_proba(input_data)[0][1] * 100

        # Prepare database record
        database_record = {
            "gender": gender_encoded,
            "age": age,
            "hypertension": hypertension_encoded,
            "heart_disease": heart_disease_encoded,
            "ever_married": ever_married_encoded,
            "work_type": work_type_encoded,
            "residence_type": residence_encoded,
            "avg_glucose_level": avg_glucose_level,
            "bmi": bmi,
            "smoking_status": smoking_encoded,
            "predicted_stroke": prediction
        }

        # Save to Supabase
        try:
            save_prediction(database_record)

        except Exception as db_error:
            st.warning(
                "Prediction completed, but database saving failed."
            )
            st.exception(db_error)

        # =================================
        # HIGH-RISK PREDICTION
        # =================================

        if prediction == 1:

            st.markdown(f"""
            <div class="result-card high-risk">
                <div class="result-title">
                    🔴 Higher-Risk Prediction
                </div>
                <div class="result-description">
                    The model has classified this assessment
                    as higher risk. Please seek medical advice.
                </div>
                
            </div>

            <audio autoplay>
                <source src="https://cdn.pixabay.com/download/audio/2025/05/23/audio_67ba0ac874.mp3?filename=alerte-346112.mp3"
                type="audio/mpeg">
            </audio>
            """, unsafe_allow_html=True)

            # Center high-risk GIF
            col1, col2, col3 = st.columns([1, 2, 1])

            with col2:
                st.image(
                    "https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExZnZ0Z2F1OHNueWozZHh3YW9vbTNiZTdjY2txeGhwZWMwaDBweHh1MSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9cw/Mjk31gLRH3uQnKCsGX/giphy.gif",
                    width=150
                )

        # =================================
        # LOW-RISK PREDICTION
        # =================================

        else:

            st.markdown(f"""
            <div class="result-card low-risk">
                <div class="result-title">
                    🟢 Lower-Risk Prediction
                </div>
                <div class="result-description">
                    The model has classified this assessment
                    as lower risk. Continue maintaining healthy habits.
                </div>
                
            </div>
            """, unsafe_allow_html=True)

            # Center low-risk GIF
            col1, col2, col3 = st.columns([1, 2, 1])

            with col2:
                st.image(
                    "https://media3.giphy.com/media/v1.Y2lkPTc5MGI3NjExZmg0b2twZXQzend6MDNzODI4dnUycGN1dGpwNXZ4NjY4dWl3MXg1cSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9cw/LpiVeIRgrqVsZJpM5H/giphy.gif",
                    width=150
                )

    except Exception as e:

        st.error(f"An error occurred during prediction: {e}")


# ==========================================
# 10. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    StrokeGuardian <br>
    Designed for educational and research purposes. @Qian Hui 2025
</div>
""", unsafe_allow_html=True)


