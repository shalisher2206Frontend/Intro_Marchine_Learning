# Team 6 - Heart Disease Predictor (Streamlit app)

Predicts whether a patient has heart disease from 13 medical test results.
Model: Logistic Regression (our best model from Week 3/4), saved as a scikit-learn
Pipeline in `model.joblib`, so the app gives it raw values and the pipeline does the
log(1+oldpeak), scaling and one-hot encoding itself. The app only loads the model; it never retrains.

## Files
| File | What it is |
|---|---|
| `app.py` | The Streamlit app (title, inputs, Predict button, result) |
| `model.joblib` | The trained model (created by `train_model.py`) |
| `requirements.txt` | Exact library versions used to train the model |
| `train_model.py` | Trains the model once with the same steps as our notebook |

## 1. Train and save the model (once)
```
pip install ucimlrepo scikit-learn streamlit pandas joblib
python train_model.py
```
It prints test accuracy (should be about 0.85) and writes `model.joblib`.

## 2. Run locally (this is also the backup for exam day)
```
streamlit run app.py
```

## 3. Deploy (Streamlit Community Cloud, free)
1. Create a **public** GitHub repo, upload `app.py`, `model.joblib`, `requirements.txt` (and this README).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**,
   pick the repo, branch `main`, main file `app.py`. In Advanced settings choose Python 3.12. Click **Deploy**.
3. Open the link on your phone, then submit it.
4. On exam day open the link 15-30 minutes before the demo to wake it up.

## Demo script (3 minutes)
- **Problem (30s):** We predict heart disease (yes/no) from 13 test results. Data: UCI Heart Disease, Cleveland, 303 patients.
- **Model (30s):** Logistic Regression. 85.2% test accuracy, 83.5% in 5-fold CV, found 25 of 28 sick test patients.
  We chose it over KNN/SVM because they dropped about 13 points in cross-validation.
- **Live demo (1 min):**
  - Example 1 (healthy-looking): age 45, woman, chest pain 3 - non-heart pain, BP 120, chol 210,
    max heart rate 170, no exercise pain, oldpeak 0.0, slope 1 - up, vessels 0, thal 3 - normal → expect **No heart disease**.
  - Example 2 (sick-looking): age 62, man, chest pain 4 - no pain (asymptomatic), BP 140, chol 270,
    max heart rate 110, exercise pain yes, oldpeak 2.5, slope 2 - flat, vessels 2, thal 7 - reversible defect → expect **Heart disease**.
  - Explain: low max heart rate, exercise pain and high oldpeak push risk up (our Week 2 hypothesis).
- **Wrap up (1 min):** Strength: simple, stable model (test and CV agree). Limitation: only 303 patients from one
  1988 clinic, and it still misses some sick patients, so it is a helper, not a diagnosis.

## Input guide
| Input | Meaning |
|---|---|
| cp | 1 typical angina, 2 atypical angina, 3 non-heart pain, 4 no pain |
| restecg | 0 normal, 1 ST-T abnormality, 2 left ventricular hypertrophy |
| oldpeak | ST depression during exercise (bigger = heart struggles more) |
| slope | 1 up, 2 flat, 3 down |
| ca | number of major vessels seen in X-ray (0-3) |
| thal | 3 normal, 6 fixed defect, 7 reversible defect |
