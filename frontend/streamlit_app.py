import os

import requests
import streamlit as st

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📊", layout="centered")

api_url = os.getenv("API_URL")

if not api_url:
    try:
        api_url = st.secrets["API_URL"]
    except Exception:
        api_url = "http://127.0.0.1:8000"

api_url = api_url.strip().rstrip("/")

st.title("Telco Customer Churn Predictor")
st.write(
    "Enter a customer's tenure, charges, and contract details to estimate "
    "the likelihood of churn."
)

with st.sidebar:
    st.header("API connection")
    st.code(api_url)
    if st.button("Check backend health"):
        try:
            health_response = requests.get(f"{api_url}/health", timeout=10)
            health_response.raise_for_status()
            st.success(f"Backend is reachable: {health_response.json()}")
        except requests.RequestException as exc:
            st.error(f"Backend health check failed: {exc}")

with st.form("prediction_form"):
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=1000, value=2, step=1)
    monthly = st.number_input("Monthly charges", min_value=0.0, value=70.5, step=1.0)
    total = st.number_input("Total charges", min_value=0.0, value=141.0, step=1.0)
    missing_total = st.checkbox("Total charges unavailable")
    contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    submitted = st.form_submit_button("Predict churn", type="primary")

if submitted:
    payload = {
        "tenure": int(tenure),
        "MonthlyCharges": float(monthly),
        "TotalCharges": None if missing_total else float(total),
        "Contract": contract,
    }
    try:
        with st.spinner("Getting prediction from the backend..."):
            response = requests.post(
                f"{api_url}/predict", json=payload, timeout=30
            )
            response.raise_for_status()
            result = response.json()

        probability = float(result["churn_probability"])
        st.subheader("Prediction result")
        st.metric("Estimated churn probability", f"{probability:.1%}")
        if result["prediction"] == "Yes":
            st.warning("Model prediction: customer is likely to churn.")
        else:
            st.success("Model prediction: customer is not predicted to churn.")
        st.progress(max(0.0, min(1.0, probability)))
        st.caption(
            "This is a classroom machine-learning model, not a guarantee of "
            "customer behaviour."
        )
    except requests.exceptions.ConnectionError:
        st.error(
            "Could not connect to the backend. Confirm that the Render API is "
            "running and that API_URL is set to its base URL."
        )
    except requests.exceptions.Timeout:
        st.error("The backend request timed out. Please try again.")
    except requests.exceptions.HTTPError as exc:
        st.error(f"Backend returned an error: {exc.response.text}")
    except (requests.RequestException, ValueError, KeyError) as exc:
        st.error(f"Prediction failed: {exc}")
