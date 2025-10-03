import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("random_forest_best.joblib")
scaler = joblib.load("scaler.joblib")

# Define columns in the exact training order
cols = [
    'age', 'gender', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc',
    'smoke', 'alco', 'active', 'age_years', 'bmi',
    'age_group_26-35', 'age_group_36-45', 'age_group_46-55',
    'age_group_56-65', 'age_group_66+'
]

# Separate numeric vs categorical (for scaling)
numeric_cols = ['age', 'ap_hi', 'ap_lo', 'age_years', 'bmi']
categorical_cols = [c for c in cols if c not in numeric_cols]

# ---- Streamlit UI ----
st.title("❤️ Heart Disease Prediction App")

age = st.number_input("Age (days)", min_value=1000, max_value=30000, step=1000)
gender = st.selectbox("Gender", [1, 2])  # 1=Female, 2=Male
ap_hi = st.number_input("Systolic BP (ap_hi)", min_value=50, max_value=250, step=1)
ap_lo = st.number_input("Diastolic BP (ap_lo)", min_value=30, max_value=200, step=1)
cholesterol = st.selectbox("Cholesterol", [1, 2, 3])
gluc = st.selectbox("Glucose", [1, 2, 3])
smoke = st.selectbox("Smokes?", [0, 1])
alco = st.selectbox("Consumes Alcohol?", [0, 1])
active = st.selectbox("Physically Active?", [0, 1])

# Derived features
age_years = age // 365
bmi = ap_hi / ((ap_lo/100) ** 2) if ap_lo > 0 else 0  # Example BMI proxy

# Age group one-hot encoding
age_group_26_35 = 1 if 26 <= age_years <= 35 else 0
age_group_36_45 = 1 if 36 <= age_years <= 45 else 0
age_group_46_55 = 1 if 46 <= age_years <= 55 else 0
age_group_56_65 = 1 if 56 <= age_years <= 65 else 0
age_group_66plus = 1 if age_years >= 66 else 0

# ---- Build input row ----
X = pd.DataFrame([[age, gender, ap_hi, ap_lo, cholesterol, gluc,
                   smoke, alco, active, age_years, bmi,
                   age_group_26_35, age_group_36_45, age_group_46_55,
                   age_group_56_65, age_group_66plus]],
                 columns=cols)

# ---- Scale numeric features ----
X_scaled_numeric = scaler.transform(X[numeric_cols])
X_scaled_numeric = pd.DataFrame(X_scaled_numeric, columns=numeric_cols)

# Replace numeric columns with scaled versions
X_final = X.copy()
X_final[numeric_cols] = X_scaled_numeric

# Reorder to exact training order
X_final = X_final[cols]

# Convert to numpy
X_scaled = X_final.values

# ---- Prediction ----
pred = model.predict(X_scaled)[0]
proba = model.predict_proba(X_scaled)[0, 1]

# ---- Output ----
st.subheader("Prediction Results")
if pred == 1:
    st.error(f"⚠️ High Risk of Heart Disease (probability: {proba:.2f})")
else:
    st.success(f"✅ Low Risk of Heart Disease (probability: {proba:.2f})")
