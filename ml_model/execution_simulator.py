
import hashlib
import time
from pathlib import Path
from datetime import datetime

import pandas as pd

from placement_engine import (
    get_workload_input,
    predict_placement,
    make_final_decision,
    save_log
)

# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
EXECUTION_LOG = BASE_DIR / "execution_logs.csv"

# ============================================================
# 2. SIMULATED WORKLOAD EXECUTION
# ============================================================

def execute_workload(workload, location):

    # Both destinations are simulated on this same laptop.
    # The destination is a logical placement label, not a
    # separate physical machine.

    cpu = float(workload["CPU_Usage(%)"].iloc[0])
    memory = float(workload["Memory_Usage(MB)"].iloc[0])

    # Scale the computation according to workload input.
    iterations = 20000 + int(cpu * 1000) + int(memory * 10)

    data = f"{location}-{cpu}-{memory}".encode()

    print("\nExecuting workload...")
    print("Execution environment:", location)
    print("Simulation iterations:", iterations)

    start_time = time.perf_counter()

    result = data

    for _ in range(iterations):
        result = hashlib.sha256(result).digest()

    end_time = time.perf_counter()

    execution_time = (end_time - start_time) * 1000

    return execution_time, result.hex()[:16]


# ============================================================
# 3. SAVE EXECUTION DETAILS
# ============================================================

def save_execution_log(
    workload,
    predicted_location,
    final_location,
    confidence,
    execution_time,
    status,
    task_result
):

    record = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Workload_Type": workload["Workload_Type"].iloc[0],
        "Predicted_Location": predicted_location,
        "Final_Location": final_location,
        "Confidence": round(confidence, 4),
        "Execution_Time_ms": round(execution_time, 3),
        "Execution_Status": status,
        "Task_Result": task_result
    }

    log_df = pd.DataFrame([record])

    if EXECUTION_LOG.exists():
        log_df.to_csv(
            EXECUTION_LOG,
            mode="a",
            header=False,
            index=False
        )
    else:
        log_df.to_csv(EXECUTION_LOG, index=False)


# ============================================================
# 4. MAIN EXECUTION WORKFLOW
# ============================================================

def main():

    print("\n==========================================")
    print(" ADAPTIVE EDGE CLOUD WORKLOAD EXECUTION")
    print("==========================================")

    # Get workload details
    workload = get_workload_input()

    # Predict destination using CatBoost
    (
        predicted_location,
        confidence,
        device_edge_probability,
        cloud_probability
    ) = predict_placement(workload)

    # Apply resource availability and fallback policy
    final_location, reason = make_final_decision(
        predicted_location,
        workload
    )

    print("\nPLACEMENT DECISION")
    print("------------------------------------------")
    print("Predicted location:", predicted_location)
    print(f"Confidence: {confidence * 100:.2f}%")
    print("Final location:", final_location)
    print("Reason:", reason)

    # Save placement decision
    save_log(
        workload,
        predicted_location,
        confidence,
        device_edge_probability,
        cloud_probability,
        final_location,
        reason
    )

    # Execute only if a destination was selected
    if final_location == "Rejected / Queued":

        status = "Queued - No available destination"
        execution_time = 0
        task_result = "Not executed"

        print("\nWORKLOAD EXECUTION")
        print("------------------------------------------")
        print("Status:", status)

    else:

        execution_time, task_result = execute_workload(
            workload,
            final_location
        )

        status = "Completed"

        print("\nWORKLOAD EXECUTION")
        print("------------------------------------------")
        print("Status:", status)
        print(f"Execution time: {execution_time:.3f} ms")
        print("Task result:", task_result)

    # Save execution details
    save_execution_log(
        workload,
        predicted_location,
        final_location,
        confidence,
        execution_time,
        status,
        task_result
    )

    print("\n==========================================")
    print(" WORKLOAD PROCESSING SUMMARY")
    print("==========================================")
    print("Predicted destination:", predicted_location)
    print("Final destination:", final_location)
    print("Execution status:", status)
    print(f"Execution time: {execution_time:.3f} ms")
    print("\nLogs saved successfully!")
    print("Placement log: placement_logs.csv")
    print("Execution log: execution_logs.csv")


if __name__ == "__main__":
    main()
