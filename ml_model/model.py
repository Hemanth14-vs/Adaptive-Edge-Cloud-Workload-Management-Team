
import os
import re
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score


# -------------------------------------------------
# 1. PROJECT PATHS
# -------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_PATH = os.path.join(BASE_DIR, "data", "train.csv")
TEST_PATH = os.path.join(BASE_DIR, "data", "test.csv")

MODEL_PATH = os.path.join(BASE_DIR, "random_forest_model.pkl")


# -------------------------------------------------
# 2. LOAD DATASET
# -------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Training dataset:", train_df.shape)
print("Testing dataset:", test_df.shape)


# -------------------------------------------------
# 3. EXTRACT TEMPERATURE AND HUMIDITY
# -------------------------------------------------

def extract_sensor_data(df):

    df = df.copy()

    def extract_value(value, pattern):

        if pd.isna(value):
            return None

        match = re.search(pattern, str(value))

        return float(match.group(1)) if match else None

    df["Temperature"] = df["Sensor_Data"].apply(
        lambda x: extract_value(x, r"Temp:\s*([\d.]+)")
    )

    df["Humidity"] = df["Sensor_Data"].apply(
        lambda x: extract_value(x, r"Humidity:\s*([\d.]+)")
    )

    return df


train_df = extract_sensor_data(train_df)
test_df = extract_sensor_data(test_df)


# -------------------------------------------------
# 4. DEFINE FEATURES AND TARGET
# -------------------------------------------------

FEATURES = [
    "Workload_Type",
    "CPU_Usage(%)",
    "Memory_Usage(MB)",
    "Network_Latency(ms)",
    "Jitter(ms)",
    "Temperature",
    "Humidity"
]

TARGET = "Processing_Tier"

# Device and Edge = 0
# Cloud = 1

TARGET_MAPPING = {
    "Device": 0,
    "Edge": 0,
    "Cloud": 1
}

train_df[TARGET] = train_df[TARGET].astype(str).str.strip()
test_df[TARGET] = test_df[TARGET].astype(str).str.strip()

y_train = train_df[TARGET].map(TARGET_MAPPING)
y_test = test_df[TARGET].map(TARGET_MAPPING)

if y_train.isna().any() or y_test.isna().any():
    raise ValueError("Unexpected Processing_Tier value found.")

X_train = train_df[FEATURES]
X_test = test_df[FEATURES]


# -------------------------------------------------
# 5. PREPROCESSING
# -------------------------------------------------

categorical_features = ["Workload_Type"]

numeric_features = [
    "CPU_Usage(%)",
    "Memory_Usage(MB)",
    "Network_Latency(ms)",
    "Jitter(ms)",
    "Temperature",
    "Humidity"
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# -------------------------------------------------
# 6. RANDOM FOREST MODEL
# -------------------------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])


# -------------------------------------------------
# 7. TRAIN MODEL
# -------------------------------------------------

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Model training completed!")


# -------------------------------------------------
# 8. EVALUATE MODEL
# -------------------------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=["DEVICE/EDGE", "CLOUD"],
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))


# -------------------------------------------------
# 9. CROSS VALIDATION
# -------------------------------------------------

print("\nPerforming 5-fold cross-validation...")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy"
)

print("Cross-validation scores:", cv_scores)
print(f"Mean CV accuracy: {cv_scores.mean() * 100:.2f}%")


# -------------------------------------------------
# 10. SAVE TRAINED MODEL
# -------------------------------------------------

joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print("Saved location:", MODEL_PATH)
