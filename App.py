import streamlit as st
import pandas as pd
import pickle
import numpy as np

# -----------------------------
# Load Model
# -----------------------------
# model = pickle.load(open("Logistic_model.pkl", "rb"))
import joblib
model = joblib.load("Logistic_model.pkl")

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Custom CSS (for unique UI)
# -----------------------------
st.markdown("""
<style>
.main {
    background-color: #0f172a;
}
h1, h2, h3, h4 {
    color: #38bdf8;
}
.stButton>button {
    background: linear-gradient(90deg, #06b6d4, #3b82f6);
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
}
.stSidebar {
    background-color: #020617;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.title("📊 Customer Churn Prediction App")
st.write("Predict whether a customer will leave or stay 🚀")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("🔧 Input Customer Details")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.selectbox("Senior Citizen", [0, 1])
partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly = st.sidebar.slider("Monthly Charges", 10.0, 150.0, 50.0)
total = st.sidebar.number_input("Total Charges", 0.0, 10000.0, 1000.0)

contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment = st.sidebar.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])

# -----------------------------
# Convert Input to DataFrame
# -----------------------------
input_dict = {
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "InternetService": internet,
    "Contract": contract,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}

input_df = pd.DataFrame([input_dict])

# NOTE: You must match preprocessing used during training
# (You may need encoding here if model expects it)

# -----------------------------
# Prediction Section
# -----------------------------
st.subheader("🔍 Prediction Result")

if st.button("Predict Churn"):

    try:
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1 or prediction == "Yes":
                st.error("⚠️ Customer is likely to CHURN")
            else:
                st.success("✅ Customer will STAY")

        with col2:
            st.metric("Churn Probability", f"{probability*100:.2f}%")

        # Progress Bar
        st.progress(int(probability * 100))

    except Exception as e:
        st.warning("⚠️ Model input mismatch. Please check preprocessing.")
        st.text(str(e))

# -----------------------------
# Data Visualization Section
# -----------------------------
st.subheader("📈 Sample Data Insights")

data = pd.read_csv("customer_churn_prediction_dataset.csv")

col1, col2 = st.columns(2)

with col1:
    st.write("### Churn Distribution")
    st.bar_chart(data["Churn"].value_counts())

with col2:
    st.write("### Monthly Charges Distribution")
    st.line_chart(data["MonthlyCharges"])

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.write("Made with ❤️ using Streamlit")