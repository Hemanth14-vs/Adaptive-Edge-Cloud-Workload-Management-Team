
import pandas as pd
import numpy as np
import re
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# 1. Load dataset
train = pd.read_csv("ml_model/data/train.csv")
test = pd.read_csv("ml_model/data/test.csv")

# 2. Extract temperature and humidity
def extract_sensor_data(df):
    df["Temperature"] = df["Sensor_Data"].str.extract(
        r"Temp:\s*([\d.]+)"
    ).astype(float)

    df["Humidity"] = df["Sensor_Data"].str.extract(
        r"Humidity:\s*([\d.]+)"
    ).astype(float)

    return df

train = extract_sensor_data(train)
test = extract_sensor_data(test)

# 3. Select features
features = [
    "Workload_Type",
    "CPU_Usage(%)",
    "Memory_Usage(MB)",
    "Network_Latency(ms)",
    "Jitter(ms)",
    "Temperature",
    "Humidity"
]

X_train = train[features].copy()
X_test = test[features].copy()



# Handle missing values correctly

categorical_features = ["Workload_Type"]

numeric_features = [
    "CPU_Usage(%)",
    "Memory_Usage(MB)",
    "Network_Latency(ms)",
    "Jitter(ms)",
    "Temperature",
    "Humidity"
]

# Convert numerical columns to numeric format
for col in numeric_features:
    X_train[col] = pd.to_numeric(X_train[col], errors="coerce")
    X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

    median_value = X_train[col].median()

    X_train[col] = X_train[col].fillna(median_value)
    X_test[col] = X_test[col].fillna(median_value)

# Handle categorical column
for col in categorical_features:
    X_train[col] = X_train[col].fillna("Unknown").astype(str)
    X_test[col] = X_test[col].fillna("Unknown").astype(str)

# 4. Convert target labels
mapping = {"Device": 0, "Edge": 0, "Cloud": 1}

y_train = train["Processing_Tier"].map(mapping)
y_test = test["Processing_Tier"].map(mapping)

# 5. Train CatBoost
model = CatBoostClassifier(
    iterations=500,
    depth=5,
    learning_rate=0.03,
    loss_function="Logloss",
    eval_metric="Recall",
    auto_class_weights="Balanced",
    random_seed=42,
    verbose=False,
    allow_writing_files=False
)

model.fit(
    X_train,
    y_train,
    cat_features=["Workload_Type"]
)

# 6. Predict probabilities
probabilities = model.predict_proba(X_test)

predictions = model.predict(X_test).astype(int).flatten()

# Confidence = probability of the predicted class
confidence = np.max(probabilities, axis=1)

# 7. Display results
print("\nMODEL PERFORMANCE")
print("-------------------------")
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Device/Edge", "Cloud"]
))

# 8. Confidence analysis
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions,
    "Device_Edge_Probability": probabilities[:, 0],
    "Cloud_Probability": probabilities[:, 1],
    "Confidence": confidence
})

print("\nFIRST 15 CONFIDENCE PREDICTIONS")
print(results.head(15).to_string(index=False))

# 9. Save results and model
results.to_csv(
    "ml_model/confidence_results.csv",
    index=False
)

model.save_model("ml_model/catboost_model.cbm")

print("\nConfidence results saved successfully!")
print("CatBoost model saved successfully!")
