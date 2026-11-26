
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "train.csv"

MODEL_PATH = BASE_DIR / "catboost_confidence_model.cbm"
RESULT_PATH = BASE_DIR / "confidence_threshold_results.csv"

# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ============================================================
# 3. EXTRACT TEMPERATURE AND HUMIDITY
# ============================================================

def extract_sensor_value(value, pattern):
    if pd.isna(value):
        return np.nan

    match = re.search(pattern, str(value), re.IGNORECASE)

    if match:
        return float(match.group(1))

    return np.nan


df["Temperature"] = df["Sensor_Data"].apply(
    lambda x: extract_sensor_value(x, r"Temp:\s*([\d.]+)")
)

df["Humidity"] = df["Sensor_Data"].apply(
    lambda x: extract_sensor_value(x, r"Humidity:\s*([\d.]+)")
)

# ============================================================
# 4. CREATE TARGET VARIABLE
# ============================================================

# Device = 0
# Edge = 0
# Cloud = 1

df["Target"] = df["Processing_Tier"].astype(str).str.strip().str.lower().map({
    "device": 0,
    "edge": 0,
    "cloud": 1
})

df = df.dropna(subset=["Target"]).copy()
df["Target"] = df["Target"].astype(int)

# ============================================================
# 5. SELECT FEATURES
# ============================================================

feature_columns = [
    "Workload_Type",
    "CPU_Usage(%)",
    "Memory_Usage(MB)",
    "Network_Latency(ms)",
    "Jitter(ms)",
    "Temperature",
    "Humidity"
]

X = df[feature_columns].copy()
y = df["Target"]

# Handle categorical feature
X["Workload_Type"] = (
    X["Workload_Type"]
    .fillna("Unknown")
    .astype(str)
)

# Handle numeric features
numeric_columns = [
    "CPU_Usage(%)",
    "Memory_Usage(MB)",
    "Network_Latency(ms)",
    "Jitter(ms)",
    "Temperature",
    "Humidity"
]

for column in numeric_columns:
    X[column] = pd.to_numeric(X[column], errors="coerce")

# ============================================================
# 6. SPLIT TRAINING AND VALIDATION DATA
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))

# ============================================================
# 7. TRAIN CATBOOST MODEL
# ============================================================

categorical_features = ["Workload_Type"]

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
    cat_features=categorical_features,
    eval_set=(X_val, y_val),
    early_stopping_rounds=50,
    verbose=False
)

# ============================================================
# 8. PREDICTIONS AND MODEL PERFORMANCE
# ============================================================

probabilities = model.predict_proba(X_val)

# Find the probability column corresponding to each class
classes = list(model.classes_)

device_edge_index = classes.index(0)
cloud_index = classes.index(1)

device_edge_prob = probabilities[:, device_edge_index]
cloud_prob = probabilities[:, cloud_index]

predictions = model.predict(X_val).astype(int).ravel()

accuracy = accuracy_score(y_val, predictions)

print("\nMODEL PERFORMANCE")
print("------------------------------")
print(f"Accuracy: {accuracy * 100:.2f} %")

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions, labels=[0, 1]))

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        predictions,
        labels=[0, 1],
        target_names=["Device/Edge", "Cloud"],
        zero_division=0
    )
)

# ============================================================
# 9. CONFIDENCE-BASED WORKLOAD PLACEMENT
# ============================================================

confidence = np.maximum(device_edge_prob, cloud_prob)

print("\nCONFIDENCE THRESHOLD ANALYSIS")
print("------------------------------------------------------------")

thresholds = [
    0.500,
    0.505,
    0.510,
    0.515,
    0.520
]

results = []

y_val_array = y_val.to_numpy()

total_records = len(y_val_array)

for threshold in thresholds:

    # Accept predictions whose confidence meets the threshold
    accepted_mask = confidence >= threshold

    # Fallback for predictions below the threshold
    fallback_mask = ~accepted_mask

    accepted = int(np.sum(accepted_mask))
    fallback = int(np.sum(fallback_mask))

    coverage = (accepted / total_records) * 100
    fallback_rate = (fallback / total_records) * 100

    # Accuracy among accepted predictions
    if accepted > 0:
        accepted_accuracy = (
            accuracy_score(
                y_val_array[accepted_mask],
                predictions[accepted_mask]
            ) * 100
        )
    else:
        accepted_accuracy = 0

    # Cloud recall among accepted predictions.
    # Denominator includes all actual Cloud records.
    total_actual_cloud = np.sum(y_val_array == 1)

    correctly_predicted_cloud = np.sum(
        (y_val_array == 1)
        & (predictions == 1)
        & accepted_mask
    )

    if total_actual_cloud > 0:
        cloud_recall = (
            correctly_predicted_cloud / total_actual_cloud
        ) * 100
    else:
        cloud_recall = 0

    results.append({
        "Threshold": threshold,
        "Accepted": accepted,
        "Fallback": fallback,
        "Coverage (%)": round(coverage, 2),
        "Fallback Rate (%)": round(fallback_rate, 2),
        "Accepted Accuracy (%)": round(accepted_accuracy, 2),
        "Cloud Recall (%)": round(cloud_recall, 2)
    })

# ============================================================
# 10. DISPLAY AND SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

results_df.to_csv(RESULT_PATH, index=False)

# ============================================================
# 11. DISPLAY SAMPLE CONFIDENCE PREDICTIONS
# ============================================================

sample_results = pd.DataFrame({
    "Actual": y_val_array,
    "Predicted": predictions,
    "Device_Edge_Probability": device_edge_prob,
    "Cloud_Probability": cloud_prob,
    "Confidence": confidence
})

print("\nFIRST 15 CONFIDENCE PREDICTIONS")
print(sample_results.head(15).to_string(index=False))

# ============================================================
# 12. SAVE TRAINED MODEL
# ============================================================

model.save_model(str(MODEL_PATH))

print("\nResults saved successfully!")
print("CSV location:", RESULT_PATH)
print("Model location:", MODEL_PATH)
