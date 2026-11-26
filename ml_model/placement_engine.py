
import re
from pathlib import Path
from datetime import datetime

import pandas as pd
from catboost import CatBoostClassifier

# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "catboost_confidence_model.cbm"
LOG_PATH = BASE_DIR / "placement_logs.csv"

# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Run confidence_threshold_analysis.py first."
    )

model = CatBoostClassifier()
model.load_model(str(MODEL_PATH))

print("\n==========================================")
print(" ADAPTIVE EDGE CLOUD WORKLOAD MANAGEMENT")
print("==========================================")
print("ML model loaded successfully!")

# ============================================================
# 3. SIMULATED RESOURCE LIMITS
# ============================================================

# These are demonstration assumptions, not real hardware limits.
# Adjust them when you have measured resource capacities.

RESOURCE_LIMITS = {
    "Device/Edge": {
        "max_cpu": 80.0,
        "max_memory": 4096.0
    },
    "Cloud": {
        "max_cpu": 90.0,
        "max_memory": 16384.0
    }
}

# ============================================================
# 4. GET WORKLOAD DETAILS
# ============================================================

def get_number(prompt):
    while True:
        try:
            value = float(input(prompt))

            if value < 0:
                print("Enter a non-negative number.")
                continue

            return value

        except ValueError:
            print("Please enter a valid number.")


def get_workload_input():

    print("\nENTER WORKLOAD DETAILS")
    print("------------------------------")

    workload_type = input("Workload Type: ").strip()

    if not workload_type:
        workload_type = "Unknown"

    cpu = get_number("CPU Usage (%): ")
    memory = get_number("Memory Usage (MB): ")
    latency = get_number("Network Latency (ms): ")
    jitter = get_number("Jitter (ms): ")
    temperature = get_number("Temperature: ")
    humidity = get_number("Humidity: ")

    workload = pd.DataFrame([{
        "Workload_Type": workload_type,
        "CPU_Usage(%)": cpu,
        "Memory_Usage(MB)": memory,
        "Network_Latency(ms)": latency,
        "Jitter(ms)": jitter,
        "Temperature": temperature,
        "Humidity": humidity
    }])

    return workload


# ============================================================
# 5. ML-BASED PLACEMENT PREDICTION
# ============================================================

def predict_placement(workload):

    probabilities = model.predict_proba(workload)[0]

    classes = list(model.classes_)

    device_edge_probability = probabilities[classes.index(0)]
    cloud_probability = probabilities[classes.index(1)]

    prediction = int(model.predict(workload)[0])

    if prediction == 0:
        predicted_location = "Device/Edge"
    else:
        predicted_location = "Cloud"

    confidence = max(
        device_edge_probability,
        cloud_probability
    )

    return (
        predicted_location,
        confidence,
        device_edge_probability,
        cloud_probability
    )


# ============================================================
# 6. RESOURCE AVAILABILITY CHECK
# ============================================================

def check_resource_availability(location, workload):

    limits = RESOURCE_LIMITS[location]

    cpu_usage = float(workload["CPU_Usage(%)"].iloc[0])
    memory_usage = float(workload["Memory_Usage(MB)"].iloc[0])

    cpu_available = cpu_usage <= limits["max_cpu"]
    memory_available = memory_usage <= limits["max_memory"]

    available = cpu_available and memory_available

    return available, cpu_available, memory_available


# ============================================================
# 7. FALLBACK-BASED PLACEMENT DECISION
# ============================================================

def make_final_decision(predicted_location, workload):

    available, cpu_ok, memory_ok = check_resource_availability(
        predicted_location,
        workload
    )

    if available:
        return predicted_location, "ML prediction accepted"

    # Try the alternative destination
    alternative = (
        "Cloud"
        if predicted_location == "Device/Edge"
        else "Device/Edge"
    )

    alternative_available, _, _ = check_resource_availability(
        alternative,
        workload
    )

    if alternative_available:
        return alternative, (
            f"Fallback applied: {predicted_location} "
            f"resource limit exceeded"
        )

    return "Rejected / Queued", (
        "Both simulated destinations exceeded resource limits"
    )


# ============================================================
# 8. SAVE PLACEMENT LOG
# ============================================================

def save_log(
    workload,
    predicted_location,
    confidence,
    device_edge_probability,
    cloud_probability,
    final_location,
    reason
):

    record = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Workload_Type": workload["Workload_Type"].iloc[0],
        "CPU_Usage(%)": workload["CPU_Usage(%)"].iloc[0],
        "Memory_Usage(MB)": workload["Memory_Usage(MB)"].iloc[0],
        "Network_Latency(ms)": workload["Network_Latency(ms)"].iloc[0],
        "Jitter(ms)": workload["Jitter(ms)"].iloc[0],
        "Temperature": workload["Temperature"].iloc[0],
        "Humidity": workload["Humidity"].iloc[0],
        "Predicted_Location": predicted_location,
        "Confidence": round(confidence, 4),
        "Device_Edge_Probability": round(device_edge_probability, 4),
        "Cloud_Probability": round(cloud_probability, 4),
        "Final_Location": final_location,
        "Decision_Reason": reason
    }

    log_df = pd.DataFrame([record])

    if LOG_PATH.exists():
        log_df.to_csv(
            LOG_PATH,
            mode="a",
            header=False,
            index=False
        )
    else:
        log_df.to_csv(LOG_PATH, index=False)


# ============================================================
# 9. MAIN WORKLOAD MANAGEMENT SYSTEM
# ============================================================

def main():

    workload = get_workload_input()

    (
        predicted_location,
        confidence,
        device_edge_probability,
        cloud_probability
    ) = predict_placement(workload)

    final_location, reason = make_final_decision(
        predicted_location,
        workload
    )

    print("\n==========================================")
    print(" WORKLOAD PLACEMENT RESULTS")
    print("==========================================")

    print(f"ML Prediction       : {predicted_location}")
    print(f"Prediction Confidence: {confidence * 100:.2f}%")

    print(
        f"Device/Edge Probability: "
        f"{device_edge_probability * 100:.2f}%"
    )

    print(
        f"Cloud Probability      : "
        f"{cloud_probability * 100:.2f}%"
    )

    print("------------------------------------------")
    print(f"FINAL PLACEMENT     : {final_location}")
    print(f"DECISION REASON     : {reason}")
    print("------------------------------------------")

    save_log(
        workload,
        predicted_location,
        confidence,
        device_edge_probability,
        cloud_probability,
        final_location,
        reason
    )

    print("\nPlacement decision saved to placement_logs.csv")


if __name__ == "__main__":
    main()
