import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")  # saved model + scaler + columns, no retraining


saved = load_model()
model = saved["model"]

st.title("❤️ Heart Disease Predictor")
st.write(
    "Enter a patient's medical test results to predict whether they have heart disease. "

)

CP = {"1 - Typical angina": 1, "2 - Atypical angina": 2,
      "3 - Non-heart pain": 3, "4 - No pain (asymptomatic)": 4}
ECG = {"0 - Normal": 0, "1 - ST-T wave abnormality": 1, "2 - Left ventricular hypertrophy": 2}
SLOPE = {"1 - Up": 1, "2 - Flat": 2, "3 - Down": 3}
THAL = {"3 - Normal": 3.0, "6 - Fixed defect": 6.0, "7 - Reversible defect": 7.0}
YES_NO = {"No": 0, "Yes": 1}

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age (years)", 20, 80, 55)
    sex = st.selectbox("Sex", ["Man", "Woman"])
    cp = st.selectbox("Chest pain type", list(CP))
    trestbps = st.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
    chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 240)
    fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", list(YES_NO))
    restecg = st.selectbox("Resting ECG result", list(ECG))
with col2:
    thalach = st.slider("Max heart rate during exercise (bpm)", 60, 220, 150)
    exang = st.selectbox("Chest pain caused by exercise", list(YES_NO))
    oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 6.5, 1.0, step=0.1)
    slope = st.selectbox("Slope of ST segment at peak exercise", list(SLOPE))
    ca = st.selectbox("Major vessels seen in X-ray (0-3)", [0, 1, 2, 3])
    thal = st.selectbox("Heart scan result (thal)", list(THAL))

if st.button("Predict", type="primary"):
    patient = {
        "age": age, "sex": 1 if sex == "Man" else 0, "cp": CP[cp],
        "trestbps": trestbps, "chol": chol, "fbs": YES_NO[fbs],
        "restecg": ECG[restecg], "thalach": thalach, "exang": YES_NO[exang],
        "oldpeak": oldpeak, "slope": SLOPE[slope], "ca": float(ca), "thal": THAL[thal],
    }
    # same preprocessing as train_model.py: log(1+oldpeak), one-hot, scaling
    df = pd.DataFrame([patient])
    df["oldpeak_log"] = np.log1p(df["oldpeak"])
    df = df.drop(columns=["oldpeak"])
    df = pd.get_dummies(df, columns=["cp", "restecg", "slope", "thal"], dtype=int)
    X = df.reindex(columns=saved["columns"], fill_value=0)  # same columns as training
    X[saved["num_cols"]] = saved["scaler"].transform(X[saved["num_cols"]])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]
    if pred == 1:
        st.error(f"Prediction: Heart disease  (probability {prob:.0%})")
    else:
        st.success(f"Prediction: No heart disease  (probability of disease {prob:.0%})")
    st.caption("Student project for learning only. Not a medical diagnosis.")
