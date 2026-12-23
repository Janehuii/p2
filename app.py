
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import joblib

from database import save_prediction, get_prediction_history


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="StrokeGuard AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# 2. LOAD MACHINE LEARNING MODEL
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load("rfmodel.pkl")


model = load_model()


# =========================================================
# 3. CUSTOM CSS DESIGN
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #F0F7FC, #EAF2F8);
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings */

h1, h2, h3 {
    color: #142D4E !important;
    font-weight: 800 !important;
}

/* Header */

.hero {
    background: linear-gradient(120deg, #142D4E, #234F70);
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(20,45,78,0.13);
}

.hero-label {
    color: #5EEAD4;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin-top: 8px;
}

.hero-subtitle {
    color: #D6E6F2;
    font-size: 15px;
    margin-top: 8px;
}

/* Section cards */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border: 1px solid #E2EAF1;
    border-radius: 16px;
    box-shadow: 0 4px 15px rgba(20,45,78,0.04);
}

/* Input labels */

label {
    color: #334155 !important;
    font-weight: 600 !important;
}

/* Buttons */

.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #0D9488, #14B8A6);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 13px 20px;
    font-weight: 700;
    font-size: 16px;
    transition: 0.25s;
}

.stButton > button:hover {
    background: #0F766E;
    color: white;
    border: none;
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(13,148,136,0.2);
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 15px;
    background: transparent;
}

.stTabs [data-baseweb="tab"] {
    background: white;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: 600;
    color: #334155;
}

.stTabs [aria-selected="true"] {
    color: #0D9488 !important;
}

/* Divider */

hr {
    border-color: #DCE7EF;
}

/* Footer */

.footer {
    text-align: center;
    padding: 25px;
    margin-top: 40px;
    border-top: 1px solid #DCE7EF;
    color: #64748B;
    font-size: 12px;
}

/* Hide default branding */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. APPLICATION HEADER
# =========================================================

st.markdown("""
<div class="hero">

    <div class="hero-label">
        AI-POWERED HEALTHCARE
    </div>

    <div class="hero-title">
        🧠 StrokeGuard AI
    </div>

    <div class="hero-subtitle">
        Intelligent Stroke Risk Prediction System
    </div>

    <div style="color:#CBD5E1;font-size:13px;margin-top:18px;">
        Machine Learning • Health Assessment • Data Analytics
    </div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 5. NAVIGATION TABS
# =========================================================

tab1, tab2, tab3 = st.tabs([
    "🧠 Risk Prediction",
    "📊 Analytics Dashboard",
    "📋 Prediction History"
])


# =========================================================
# 6. PREDICTION PAGE
# =========================================================

with tab1:

    st.subheader("Patient Assessment")

    st.caption(
        "Enter the patient's information to perform "
        "a machine-learning-based stroke assessment."
    )

    # ---------------------------------------------
    # PERSONAL INFORMATION
    # ---------------------------------------------

    with st.container(border=True):

        st.markdown("### 👤 Personal Information")

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female", "Other"]
            )

            age = st.number_input(
                "Age",
                min_value=0,
                max_value=120,
                value=28
            )

            ever_married = st.selectbox(
                "Ever Married",
                ["Yes", "No"]
            )

        with col2:

            work_type = st.selectbox(
                "Work Type",
                [
                    "Private",
                    "Self-employed",
                    "Govt_job",
                    "Children",
                    "Never_worked"
                ]
            )

            residence_type = st.selectbox(
                "Residence Type",
                ["Urban", "Rural"]
            )

    st.write("")

    # ---------------------------------------------
    # HEALTH INFORMATION
    # ---------------------------------------------

    with st.container(border=True):

        st.markdown("### ❤️ Health Information")

        col3, col4 = st.columns(2)

        with col3:

            bmi_input = st.number_input(
                "Body Mass Index (BMI)",
                min_value=0.0,
                max_value=100.0,
                value=25.0,
                step=0.1
            )

            avg_glucose_input = st.number_input(
                "Average Glucose Level (mmol/L)",
                min_value=0.0,
                value=5.5,
                step=0.1
            )

            hypertension_choice = st.selectbox(
                "Hypertension",
                ["No", "Yes"]
            )

        with col4:

            heart_disease_choice = st.selectbox(
                "Heart Disease",
                ["No", "Yes"]
            )

            smoking_status = st.selectbox(
                "Smoking Status",
                [
                    "Never smoked",
                    "Formerly smoked",
                    "Smokes",
                    "Unknown"
                ]
            )

    st.write("")

    # ---------------------------------------------
    # ENCODING
    # ---------------------------------------------

    gender_map = {
        "Other": 0,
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
        "Children": 4
    }

    residence_map = {
        "Rural": 0,
        "Urban": 1
    }

    smoking_status_map = {
        "Unknown": 0,
        "Formerly smoked": 1,
        "Never smoked": 2,
        "Smokes": 3
    }

    gender_encoded = gender_map[gender]
    ever_married_encoded = ever_married_map[ever_married]
    work_type_encoded = work_type_map[work_type]
    residence_encoded = residence_map[residence_type]
    smoking_encoded = smoking_status_map[smoking_status]

    hypertension = 1 if hypertension_choice == "Yes" else 0
    heart_disease = 1 if heart_disease_choice == "Yes" else 0

    # Use actual BMI entered by user
    bmi = bmi_input

    # Convert mmol/L to mg/dL
    # Assumes original model was trained using mg/dL
    avg_glucose_level = avg_glucose_input * 18.018

    # ---------------------------------------------
    # MODEL INPUT
    # ---------------------------------------------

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
        "smoking_status": [smoking_encoded]

    })

    # ---------------------------------------------
    # PREDICTION BUTTON
    # ---------------------------------------------

    st.write("")

    left, center, right = st.columns([1, 2, 1])

    with center:

        predict_button = st.button(
            "🔍 Assess Stroke Risk",
            use_container_width=True
        )

    if predict_button:

        try:

            if bmi_input <= 0 or avg_glucose_input <= 0:
                st.error("Please enter valid BMI and glucose values.")

            else:

                with st.spinner("Analyzing patient information..."):

                    prediction = int(model.predict(input_data)[0])

                    # Save prediction to Supabase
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

                st.divider()

                st.subheader("Assessment Result")

                if prediction == 1:

                    st.markdown("""
                    <div style="
                        background:#FFF1F2;
                        border:1px solid #FECDD3;
                        border-radius:18px;
                        padding:25px;
                        text-align:center;
                    ">
                        <div style="font-size:45px;">⚠️</div>

                        <h2 style="color:#BE123C !important;">
                            Higher Predicted Risk
                        </h2>

                        <p style="color:#881337;">
                            The machine learning model classified
                            this assessment as stroke-positive.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    st.image(
                        "https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExZnZ0Z2F1OHNueWozZHh3YW9vbTNiZTdjY2txeGhwZWMwaDBweHh1MSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9cw/Mjk31gLRH3uQnKCsGX/giphy.gif",
                        width=180
                    )

                    st.warning(
                        "Please seek assessment from a qualified "
                        "healthcare professional. This result is not "
                        "a medical diagnosis."
                    )

                else:

                    st.markdown("""
                    <div style="
                        background:#ECFDF5;
                        border:1px solid #A7F3D0;
                        border-radius:18px;
                        padding:25px;
                        text-align:center;
                    ">
                        <div style="font-size:45px;">✓</div>

                        <h2 style="color:#047857 !important;">
                            Lower Predicted Risk
                        </h2>

                        <p style="color:#065F46;">
                            The machine learning model classified
                            this assessment as stroke-negative.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    st.image(
                        "https://media3.giphy.com/media/v1.Y2lkPTc5MGI3NjExZmg0b2twZXQzend6MDNzODI4dnUycGN1dGpwNXZ4NjY4dWl3MXg1cSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9cw/LpiVeIRgrqVsZJpM5H/giphy.gif",
                        width=180
                    )

                    st.info(
                        "Continue maintaining healthy lifestyle habits "
                        "and attend routine health assessments."
                    )

                st.success("Prediction successfully saved.")

        except Exception as e:

            st.error(
                "Prediction or database saving failed. "
                "Please check your model and Supabase settings."
            )

            st.exception(e)


# =========================================================
# 7. ANALYTICS DASHBOARD
# =========================================================

with tab2:

    st.subheader("📊 Prediction Analytics")

    st.caption(
        "Overview of prediction records stored in your database."
    )

    try:

        history = get_prediction_history()

        if history is None:
            df = pd.DataFrame()
        elif isinstance(history, pd.DataFrame):
            df = history.copy()
        else:
            df = pd.DataFrame(history)

        if df.empty:

            st.info("No prediction records available yet.")

        else:

            if "predicted_stroke" in df.columns:

                total = len(df)

                high_risk = (
                    pd.to_numeric(
                        df["predicted_stroke"],
                        errors="coerce"
                    ) == 1
                ).sum()

                low_risk = (
                    pd.to_numeric(
                        df["predicted_stroke"],
                        errors="coerce"
                    ) == 0
                ).sum()

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Predictions",
                    total
                )

                col2.metric(
                    "Higher Predicted Risk",
                    int(high_risk)
                )

                col3.metric(
                    "Lower Predicted Risk",
                    int(low_risk)
                )

                st.divider()

                st.markdown("### Prediction Distribution")

                chart_data = pd.DataFrame({
                    "Category": [
                        "Higher Predicted Risk",
                        "Lower Predicted Risk"
                    ],
                    "Count": [
                        int(high_risk),
                        int(low_risk)
                    ]
                })

                st.bar_chart(
                    chart_data.set_index("Category")
                )

                if "age" in df.columns:

                    st.markdown("### Age Distribution")

                    age_data = pd.to_numeric(
                        df["age"],
                        errors="coerce"
                    ).dropna()

                    if not age_data.empty:

                        st.bar_chart(
                            age_data.value_counts(
                                bins=10
                            ).sort_index()
                        )

            else:

                st.warning(
                    "The database records do not contain "
                    "the predicted_stroke column."
                )

    except Exception as e:

        st.error("Unable to load dashboard data.")
        st.exception(e)


# =========================================================
# 8. PREDICTION HISTORY
# =========================================================

with tab3:

    st.subheader("📋 Prediction History")

    st.caption(
        "Review previously submitted prediction records."
    )

    try:

        history = get_prediction_history()

        if history is None:
            history_df = pd.DataFrame()
        elif isinstance(history, pd.DataFrame):
            history_df = history.copy()
        else:
            history_df = pd.DataFrame(history)

        if history_df.empty:

            st.info("No prediction history found.")

        else:

            st.success(
                f"{len(history_df)} prediction records retrieved."
            )

            # Display records
            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True
            )

            # Download records
            csv = history_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="⬇️ Download Prediction History",
                data=csv,
                file_name="stroke_prediction_history.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error("Unable to retrieve prediction history.")
        st.exception(e)


# =========================================================
# 9. FOOTER
# =========================================================

st.markdown("""
<div class="footer">

    <div style="
        color:#142D4E;
        font-size:17px;
        font-weight:800;
    ">
        🧠 StrokeGuard AI
    </div>

    <div style="margin-top:8px;">
        Machine Learning-Based Stroke Risk Assessment
    </div>

    <div style="margin-top:10px;color:#94A3B8;">
        For educational and preliminary assessment purposes only.
        Not a substitute for professional medical diagnosis.
    </div>

</div>
""", unsafe_allow_html=True)
