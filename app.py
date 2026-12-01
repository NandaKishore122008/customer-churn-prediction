import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊"
)

MODEL_PATH = Path(__file__).parent / "customer_churn_model.pkl"


@st.cache_resource
def load_model():
    package = joblib.load(MODEL_PATH)

    return (
        package["model"],
        package["feature_columns"],
        package.get("model_name", "Customer Churn Model"),
        package.get("monthly_charge_median", 70.35)
    )


if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Put customer_churn_model.pkl "
        "in the same folder as app.py."
    )
    st.stop()

model, feature_columns, model_name, charge_median = load_model()

st.title("📊 Customer Churn Prediction System")
st.write("Enter customer details to predict churn.")

with st.form("churn_form"):
    tenure = st.number_input(
        "Tenure in Months",
        min_value=0,
        max_value=72,
        value=12
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0
    )

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["No", "Yes"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["No", "Yes"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    predict_button = st.form_submit_button(
        "Predict Customer Churn"
    )


if predict_button:
    customer_data = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": tech_support,
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": contract,
        "PaperlessBilling": "Yes",
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    if internet_service == "No":
        customer_data["OnlineSecurity"] = "No internet service"
        customer_data["OnlineBackup"] = "No internet service"
        customer_data["DeviceProtection"] = "No internet service"
        customer_data["TechSupport"] = "No internet service"
        customer_data["StreamingTV"] = "No internet service"
        customer_data["StreamingMovies"] = "No internet service"

    input_data = pd.DataFrame([customer_data])

    input_data["AverageChargesPerMonth"] = np.where(
        input_data["tenure"] > 0,
        input_data["TotalCharges"] / input_data["tenure"],
        input_data["MonthlyCharges"]
    )

    input_data["IsNewCustomer"] = (
        input_data["tenure"] <= 12
    ).astype(int)

    input_data["HighMonthlyCharge"] = (
        input_data["MonthlyCharges"] > charge_median
    ).astype(int)

    support_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport"
    ]

    input_data["SupportServicesCount"] = (
        input_data[support_columns] == "Yes"
    ).sum(axis=1)

    streaming_columns = [
        "StreamingTV",
        "StreamingMovies"
    ]

    input_data["StreamingServicesCount"] = (
        input_data[streaming_columns] == "Yes"
    ).sum(axis=1)

    encoded_data = pd.get_dummies(
        input_data,
        dtype=int
    )

    encoded_data = encoded_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = model.predict(encoded_data)[0]
    probability = model.predict_proba(encoded_data)[0][1]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Customer is likely to churn.")
    else:
        st.success("Customer is likely to stay.")

    st.metric(
        "Churn Probability",
        f"{probability * 100:.2f}%"
    )