import streamlit as st

import joblib
import pandas as pd

# Load saved machine learning files
model = joblib.load("churn_model.pkl")
scaler = joblib.load("churn_scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

st.write("Machine Learning Model Loaded Successfully!")


st.title("Customer Churn Prediction Dashboard")
st.subheader("AI-Powered Customer Retention Analysis")

st.write(
    "This application uses Machine Learning to predict "
    "whether a telecom customer is likely to leave the company."
)

st.divider()
st.header("Customer Information")

tenure = st.number_input(
    "Customer Tenure (Months)",
    min_value=0,
    max_value=100,
    value=12
)

st.write("Selected Tenure:", tenure, "months")

monthly_charges = st.number_input(
    "Monthly Charges ($)",
    min_value=0.0,
    max_value=200.0,
    value=70.0
)

st.write("Monthly Charges:", monthly_charges)

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

st.write("Selected Contract:", contract)

internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

st.write("Internet Service:", internet_service)


payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

st.write("Payment Method:", payment_method)


senior_citizen = st.selectbox(
    "Is the customer a Senior Citizen?",
    ["No", "Yes"]
)

st.write("Senior Citizen:", senior_citizen)


partner = st.selectbox(
    "Does the customer have a Partner?",
    ["Yes", "No"]
)

st.write("Partner:", partner)


dependents = st.selectbox(
    "Does the customer have Dependents?",
    ["Yes", "No"]
)

st.write("Dependents:", dependents)


phone_service = st.selectbox(
    "Does the customer have Phone Service?",
    ["Yes", "No"]
)

st.write("Phone Service:", phone_service)


multiple_lines = st.selectbox(
    "Does the customer have Multiple Lines?",
    ["No phone service", "No", "Yes"]
)

st.write("Multiple Lines:", multiple_lines)


online_security = st.selectbox(
    "Does the customer have Online Security?",
    ["Yes", "No", "No internet service"]
)

st.write("Online Security:", online_security)


online_backup = st.selectbox(
    "Does the customer have Online Backup?",
    ["Yes", "No", "No internet service"]
)

st.write("Online Backup:", online_backup)


device_protection = st.selectbox(
    "Does the customer have Device Protection?",
    ["Yes", "No", "No internet service"]
)

st.write("Device Protection:", device_protection)


tech_support = st.selectbox(
    "Does the customer have Tech Support?",
    ["Yes", "No", "No internet service"]
)

st.write("Tech Support:", tech_support)


streaming_tv = st.selectbox(
    "Does the customer have Streaming TV?",
    ["Yes", "No", "No internet service"]
)

st.write("Streaming TV:", streaming_tv)


streaming_movies = st.selectbox(
    "Does the customer have Streaming Movies?",
    ["Yes", "No", "No internet service"]
)

st.write("Streaming Movies:", streaming_movies)


gender = st.selectbox(
    "Customer Gender",
    ["Male", "Female"]
)

st.write("Gender:", gender)


paperless_billing = st.selectbox(
    "Does the customer use Paperless Billing?",
    ["Yes", "No"]
)

st.write("Paperless Billing:", paperless_billing)


total_charges = st.number_input(
    "Total Charges ($)",
    min_value=0.0,
    max_value=10000.0,
    value=1000.0
)

st.write("Total Charges:", total_charges)


if st.button("Predict Customer Churn"):

    customer_data = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    input_df = pd.DataFrame([customer_data])
    # Convert categorical data into numerical data
    input_encoded = pd.get_dummies(
    input_df,
    drop_first=False,
    dtype=int
)

# Match the 30 features used during model training
    input_encoded = input_encoded.reindex(
    columns=feature_names,
    fill_value=0
)
    st.write("Customer data prepared successfully!")
    st.write("Customer information collected successfully!")
    st.dataframe(input_df)

    input_scaled = scaler.transform(input_encoded)

    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error("Prediction: Customer may leave the company.")
    else:
        st.success("Prediction: Customer is likely to stay.")

    st.divider()
    st.subheader("Prediction Results")

    st.metric(
    label="Customer Churn Probability",
    value=f"{probability:.2%}"
    )
    st.progress(probability)
    if probability < 0.30:
        st.success("Customer Risk Level: LOW")
    elif probability < 0.60:
        st.warning("Customer Risk Level: MEDIUM")
    else:
        st.error("Customer Risk Level: HIGH")
        st.divider()

    st.caption("Customer Churn Prediction Project | Built using Python, Machine Learning and Streamlit")