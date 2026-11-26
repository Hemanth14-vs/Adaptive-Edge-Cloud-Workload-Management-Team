
import pandas as pd
import numpy as np
import re

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier
from catboost import CatBoostClassifier


# 1. LOAD DATA
train = pd.read_csv("ml_model/data/train.csv")
test = pd.read_csv("ml_model/data/test.csv")

print("Training data:", train.shape)
print("Testing data:", test.shape)


# 2. EXTRACT TEMPERATURE AND HUMIDITY
def extract_sensor_features(df):
    df = df.copy()

    df["Temperature"] = df["Sensor_Data"].apply(
        lambda x: float(re.search(r"Temp:\s*(\d+)", str(x)).group(1))
        if re.search(r"Temp:\s*(\d+)", str(x)) else np.nan
    )

    df["Humidity"] = df["Sensor_Data"].apply(
        lambda x: float(re.search(r"Humidity:\s*(\d+)", str(x)).group(1))
        if re.search(r"Humidity:\s*(\d+)", str(x)) else np.nan
    )

    return df


train = extract_sensor_features(train)
test = extract_sensor_features(test)


# 3. DEFINE FEATURES AND TARGET
features = [
    "Workload_Type",
    "CPU_Usage(%)",
    "Memory_Usage(MB)",
    "Network_Latency(ms)",
    "Jitter(ms)",
    "Temperature",
    "Humidity"
]

target_mapping = {
    "Device": 0,
    "Edge": 0,
    "Cloud": 1
}

train["Target"] = train["Processing_Tier"].map(target_mapping)
test["Target"] = test["Processing_Tier"].map(target_mapping)

X_train = train[features]
X_test = test[features]

y_train = train["Target"]
y_test = test["Target"]


# 4. PREPROCESSING
categorical_features = ["Workload_Type"]

numeric_features = [
    "CPU_Usage(%)",
    "Memory_Usage(MB)",
    "Network_Latency(ms)",
    "Jitter(ms)",
    "Temperature",
    "Humidity"
]

preprocessor = ColumnTransformer([
    ("categorical",
     Pipeline([
         ("imputer", SimpleImputer(strategy="most_frequent")),
         ("encoder", OneHotEncoder(handle_unknown="ignore"))
     ]),
     categorical_features),

    ("numeric",
     SimpleImputer(strategy="median"),
     numeric_features)
])


# 5. DEFINE MODELS
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        eval_metric="logloss",
        random_state=42
    ),

    "CatBoost": CatBoostClassifier(
        iterations=200,
        depth=4,
        learning_rate=0.05,
        verbose=0,
        random_seed=42,
        auto_class_weights="Balanced"
    )
}


# 6. TRAIN AND EVALUATE
results = []

for name, classifier in models.items():

    print("\n" + "=" * 55)
    print("MODEL:", name)
    print("=" * 55)

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2)
    })

    print("\nAccuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Device/Edge", "Cloud"],
        zero_division=0
    ))


# 7. COMPARE ALL MODELS
results_df = pd.DataFrame(results)

print("\n\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "ml_model/model_comparison_results.csv",
    index=False
)

print("\nResults saved to ml_model/model_comparison_results.csv")
