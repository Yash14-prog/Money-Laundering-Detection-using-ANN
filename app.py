import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Money Laundering Prediction", layout="centered")

@st.cache_resource
def load_ann_model():
    return load_model("ann_model.keras")

@st.cache_resource
def load_preprocessor():
    with open("preprocessor.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv("LI-Small_Trans_new.csv")

ann_model    = load_ann_model()
preprocessor = load_preprocessor()
df           = load_data()

st.title("💰 Money Laundering Prediction")

try:
    st.image("image.png", use_container_width=True)
except:
    pass

st.markdown("---")

from_bank_options = sorted(df["From Bank"].astype(str).dropna().unique().tolist())
to_bank_options   = sorted(df["To Bank"].astype(str).dropna().unique().tolist())
currency_options  = sorted(df["Payment Currency"].dropna().unique().tolist())
format_options    = sorted(df["Payment Format"].dropna().unique().tolist())

from_bank        = st.selectbox("From Bank",       from_bank_options)
to_bank          = st.selectbox("To Bank",          to_bank_options)
amount_paid      = st.number_input("Amount Paid",   min_value=0.01, step=1.0, value=1000.0)
payment_currency = st.selectbox("Payment Currency", currency_options)
payment_format   = st.selectbox("Payment Format",   format_options)

st.markdown("---")

def predict_laundering():
    input_df = pd.DataFrame([{
        "From Bank":        from_bank,
        "To Bank":          to_bank,
        "Amount Paid":      amount_paid,
        "Payment Currency": payment_currency,
        "Payment Format":   payment_format,
    }])
    processed   = preprocessor.transform(input_df)
    probability = float(ann_model.predict(processed, verbose=0)[0][0])
    return probability

if st.button("Predict"):
    result = predict_laundering()
    st.write(f"Prediction Score: {result:.4f}")

    if result > 0.5:
        st.warning("⚠️ Money Laundering Transaction Detected")
    else:
        st.success("✅ Normal Transaction")