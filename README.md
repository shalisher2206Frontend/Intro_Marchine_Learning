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

## Input guide
| Input | Meaning |
|---|---|
| cp | 1 typical angina, 2 atypical angina, 3 non-heart pain, 4 no pain |
| restecg | 0 normal, 1 ST-T abnormality, 2 left ventricular hypertrophy |
| oldpeak | ST depression during exercise (bigger = heart struggles more) |
| slope | 1 up, 2 flat, 3 down |
| ca | number of major vessels seen in X-ray (0-3) |
| thal | 3 normal, 6 fixed defect, 7 reversible defect |
