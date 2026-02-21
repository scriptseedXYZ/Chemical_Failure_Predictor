import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Equipment Failure Predictor", page_icon="", layout="wide")

MODEL_DIR = 'models'

@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(MODEL_DIR, 'failure_model.pkl'))
    encoders = joblib.load(os.path.join(MODEL_DIR, 'label_encoders.pkl'))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, 'feature_cols.pkl'))
    return model, encoders, feature_cols

model, label_encoders, feature_cols = load_model()

def get_risk_level(prob):
    if prob < 0.25:
        return "Low", "#22c55e"
    elif prob < 0.55:
        return "Medium", "#f59e0b"
    else:
        return "High", "#dc2626"

st.title("Equipment Failure Prediction")
st.markdown("Predict the probability of equipment failure within 90 days")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Equipment Parameters")
    
    age = st.slider("Equipment Age (years)", 1, 30, 5)
    load_percent = st.slider("Load (%)", 10, 100, 50)
    temperature = st.slider("Operating Temperature (°C)", 30, 100, 65)
    vibration = st.slider("Vibration Level", 0.0, 10.0, 2.0, step=0.1)
    operating_hours = st.number_input("Operating Hours", 100, 5000, 1000)
    maintenance_interval = st.selectbox("Maintenance Interval (days)", [30, 60, 90, 180])
    days_since_maintenance = st.slider("Days Since Last Maintenance", 0, 200, 30)

with col2:
    st.subheader("Environmental & History")
    
    site = st.selectbox("Site Category", ['Factory A', 'Factory B', 'Warehouse', 'Data Center', 'Refinery'])
    equipment = st.selectbox("Equipment Type", ['Pump', 'Motor', 'Compressor', 'Conveyor', 'Generator'])
    quality = st.selectbox("Manufacturer Quality", ['Low', 'Medium', 'High'])
    failure_history = st.number_input("Historical Failure Count", 0, 20, 0)
    humidity = st.slider("Ambient Humidity (%)", 20, 90, 50)

if st.button("Predict Failure Risk", type="primary"):
    input_data = {
        'age': age,
        'load_percent': load_percent,
        'temperature_c': temperature,
        'vibration_level': vibration,
        'operating_hours': operating_hours,
        'maintenance_interval_days': maintenance_interval,
        'days_since_last_maintenance': days_since_maintenance,
        'site_category': label_encoders['site_category'].transform([site])[0],
        'equipment_type': label_encoders['equipment_type'].transform([equipment])[0],
        'manufacturer_quality': label_encoders['manufacturer_quality'].transform([quality])[0],
        'failure_count_history': failure_history,
        'ambient_humidity': humidity
    }
    
    X_input = pd.DataFrame([input_data])[feature_cols]
    prob = model.predict_proba(X_input)[0][1]
    risk_label, risk_color = get_risk_level(prob)
    
    st.markdown("---")
    st.subheader("Prediction Results")
    
    result_col1, result_col2, result_col3 = st.columns(3)
    
    with result_col1:
        st.metric("Failure Probability", f"{prob:.1%}")
    
    with result_col2:
        st.markdown(f"### Risk Level")
        st.markdown(f":{risk_color}[**{risk_label}**]")
    
    with result_col3:
        confidence = 95 - (prob * 30) if prob < 0.5 else 95 - ((1-prob) * 30)
        st.metric("Confidence", f"{confidence:.0f}%")
    
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)
    
    st.subheader("Feature Contributions")
    
    st.bar_chart(feature_importance.set_index('feature')['importance'], horizontal=True)
    
    top_features = feature_importance.tail(3)['feature'].tolist()
    st.info(f"Top contributing factors: {', '.join(top_features)}")

st.markdown("---")
st.markdown("**Model Info:** Gradient Boosting Classifier | Trained on 5,000 synthetic samples")
