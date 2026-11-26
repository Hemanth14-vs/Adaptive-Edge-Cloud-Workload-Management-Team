
import re
import numpy as np
import pandas as pd

from pathlib import Path
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split

# 1. Load training dataset
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "data" / "train.csv")

# 2. Extract sensor features
df["Temperature"] = df["Sensor_Data"].str.extract(
    r"Temp:\s*([\d.]+)"
).astype(float)

df["Humidity"] = df["Sensor_Data"].str.extract(
    r"Humidity:\s*([\d.]+)"
).astype(float)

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

X = df[features].copy()

# 4. Prepare target
mapping = {
    "Device": 0,
    "Edge": 0,
    "Cloud": 1
}

y = df["Processing_Tier"].astype(str).str.strip().map(mapping)

valid = y.notna()
X = X.loc[valid].copy()
y = y.loc[valid].astype(int)

# 5. Handle missing values
X["Workload_Type"] = (
    X["Workload_Type"].fillna("Unknown").astype(str)
)

numeric = features[1:]

for col in numeric:
    X[col] = pd.to_numeric(X[col], errors="coerce")
    X[col] = X[col].fillna(X[col].median())

# 6. Split data
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 7. Train two models
models = {
    "Unbalanced": CatBoostClassifier(
        iterations=300,
        depth=5,
        learning_rate=0.05,
        random_seed=42,
        verbose=False,
        allow_writing_files=False
    ),

    "Balanced": CatBoostClassifier(
        iterations=300,
        depth=5,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=False,
        allow_writing_files=False
    )
}

# 8. Compare probability distributions
for name, model in models.items():

    model.fit(
        X_train,
        y_train,
        cat_features=["Workload_Type"]
    )

    probabilities = model.predict_proba(X_val)
    cloud_prob = probabilities[:, list(model.classes_).index(1)]

    print("\n", "=" * 45)
    print(name, "MODEL")
    print("=" * 45)

    print("Actual Device/Edge count:", (y_val == 0).sum())
    print("Actual Cloud count:", (y_val == 1).sum())

    print("\nCloud probability statistics:")

    print("Minimum:", round(cloud_prob.min(), 4))
    print("Maximum:", round(cloud_prob.max(), 4))
    print("Mean:", round(cloud_prob.mean(), 4))
    print("Median:", round(np.median(cloud_prob), 4))

    print("\nCloud probability by actual class:")

    print(
        pd.DataFrame({
            "Actual_Class": y_val.to_numpy(),
            "Cloud_Probability": cloud_prob
        }).groupby("Actual_Class")["Cloud_Probability"].describe()
    )

print("\nProbability analysis completed.")
