import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "artifacts" / "model.joblib"

st.set_page_config(page_title="Churn prediction", page_icon="📉", layout="wide")


@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL)
    return artifact["pipeline"], artifact["threshold"]


def optional_float(text: str, name: str):
    text = text.strip()
    if text == "":
        return np.nan
    try:
        value = float(text)
    except ValueError:
        st.error(f"{name} must be a number or left blank.")
        st.stop()
    if value < 0:
        st.error(f"{name} can't be negative.")
        st.stop()
    return value

PIPELINE, THRESHOLD = load_model()

st.title("Customer churn predictor")
st.caption("Enter a customer's details and get the model's churn probability.")

left, right = st.columns(2, gap="large")
 
with left:
    with st.form("customer"):
        a, b = st.columns(2)
        tenure = a.text_input("Tenure (months), optional", "15")
        warehouse = b.text_input("Warehouse to home, optional", "29")
 
        a, b = st.columns(2)
        last_order = a.text_input("Days since last order, optional", "4")
        cashback = b.number_input("Cashback amount", min_value=0.0, value=163.34, step=1.0)
 
        a, b = st.columns(2)
        devices = a.number_input("Devices registered", min_value=1, value=4, step=1)
        addresses = b.number_input("Addresses", min_value=1, value=3, step=1)
 
        a, b = st.columns(2)
        satisfaction = a.number_input("Satisfaction (1 to 5)", min_value=1, max_value=5, value=3, step=1)
        complain = b.selectbox("Complained last month", [0, 1], format_func=lambda v: "Yes" if v else "No")
 
        category = st.selectbox(
            "Preferred order category",
            ["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"],
        )
        marital = st.selectbox("Marital status", ["Single", "Married", "Divorced"])
 
        submitted = st.form_submit_button("Predict churn", type="primary", use_container_width=True)
 
with right:
    if not submitted:
        st.info("The prediction will appear here.")
    else:
        row = {
            "Tenure": optional_float(tenure, "Tenure"),
            "WarehouseToHome": optional_float(warehouse, "Warehouse to home"),
            "NumberOfDeviceRegistered": int(devices),
            "SatisfactionScore": int(satisfaction),
            "NumberOfAddress": int(addresses),
            "DaySinceLastOrder": optional_float(last_order, "Days since last order"),
            "CashbackAmount": float(cashback),
            "PreferedOrderCat": category,
            "MaritalStatus": marital,
            "Complain": int(complain),
        }
        df = pd.DataFrame([row])
 
        try:
            prob = float(PIPELINE.predict_proba(df)[0, 1])
        except Exception as e:
            st.error("The model couldn't score this input.")
            st.exception(e)
            st.stop()
 
        if prob >= THRESHOLD:
            st.error("Likely to churn")
        else:
            st.success("Likely to stay")
        st.metric("Churn probability", f"{prob * 100:.1f}%")
        st.progress(min(max(prob, 0.0), 1.0))
