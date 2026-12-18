import joblib 
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# 1. Load the data
heart_disease = fetch_ucirepo(id=45)
df = pd.concat([heart_disease.data.features, heart_disease.data.targets], axis=1)

# binary target: 0 = healthy, 1 = heart disease
df['target'] = (df['num'] > 0).astype(int)

# 2. Missing values: fill with the mode
df['ca'] = df['ca'].fillna(df['ca'].mode()[0])
df['thal'] = df['thal'].fillna(df['thal'].mode()[0])

# 3. Feature engineering & encoding
# log-transform right-skewed 'oldpeak'
df['oldpeak_log'] = np.log1p(df['oldpeak'])

# drop original 'num' (replaced by 'target') and raw 'oldpeak'
df_processed = df.drop(columns=['num', 'oldpeak'])

# one-hot encode nominal categorical columns
categorical_cols = ['cp', 'restecg', 'slope', 'thal']
df_processed = pd.get_dummies(df_processed, columns=categorical_cols, drop_first=True, dtype=int)

print("Processed shape:", df_processed.shape)
print("Missing values:", df_processed.isnull().sum().sum())

# 4. Train/Test split
X = df_processed.drop(columns=['target'])
y = df_processed['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Train:", X_train.shape)
print("Test: ", X_test.shape)

# 5. Scaling
num_cols = ['age', 'trestbps', 'chol', 'thalach', 'ca', 'oldpeak_log']

scaler = StandardScaler()
X_train = X_train.copy()
X_test = X_test.copy()

X_train[num_cols] = scaler.fit_transform(X_train[num_cols])  # fit on training data only
X_test[num_cols] = scaler.transform(X_test[num_cols])        # same scaler applied to test data

# 6. Model: Logistic Regression (our best model)
lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

print(classification_report(y_test, lr_pred))
print("Test accuracy:", round(accuracy_score(y_test, lr_pred), 3))

lr_cv = cross_val_score(lr, X_train, y_train, cv=5)
print("5-fold CV accuracy:", round(lr_cv.mean(), 3), "±", round(lr_cv.std(), 3))

# 7. Save the model + the scaler + the column order
#    (the app needs the same scaler and columns to prepare a new patient)
joblib.dump({"model": lr, "scaler": scaler, "columns": list(X.columns), "num_cols": num_cols},
            "model.joblib")

