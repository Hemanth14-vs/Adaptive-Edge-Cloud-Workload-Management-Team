# Adaptive Edge Cloud Workload Management

An ML-assisted workload placement system that simulates intelligent allocation of IoT workloads across Device/Edge and Cloud environments.

## 1. Project Overview

Adaptive Edge Cloud Workload Management aims to improve IoT workload allocation by using machine learning to predict whether a workload should be processed in the combined Device/Edge tier or the Cloud tier.

The system considers workload and environmental characteristics such as CPU usage, memory consumption, network latency, jitter, temperature, and humidity.

A placement decision engine evaluates the prediction along with resource constraints. If the selected destination cannot satisfy the configured constraints, a fallback mechanism can redirect the workload.

The current implementation uses local workload simulation rather than execution on physically distributed edge devices and cloud infrastructure.

## 2. Objectives

- Develop an ML-assisted workload placement mechanism.
- Analyze workload and environmental parameters.
- Predict suitable processing destinations.
- Implement resource-aware placement decisions.
- Provide fallback handling when resource constraints are not satisfied.
- Record workload placement and execution information.
- Monitor system performance through a dashboard.

## 3. System Architecture

The project follows this workflow:

1. Workload Generation
2. Feature Extraction
3. Machine Learning Prediction
4. Placement Decision Engine
5. Resource Constraint Evaluation
6. Fallback Handling
7. Simulated Workload Execution
8. CSV Logging
9. Monitoring Dashboard

## 4. Dataset

The project uses the dataset:

`iot_resource_allocation_dataset_without_fog(1).csv`

- Total records: 752
- Training records: 601
- Testing records: 151
- Train-test split: 80:20

### Features

- Workload Type
- CPU Usage
- Memory Usage
- Network Latency
- Jitter
- Temperature
- Humidity

### Target Classes

- Device/Edge: Class 0
- Cloud: Class 1

Device and Edge are combined into a single classification category.

## 5. Machine Learning Models

The project explores multiple machine learning algorithms:

- Random Forest
- XGBoost
- CatBoost

Model performance is evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

The experiments highlight the trade-off between overall accuracy and the ability to identify Cloud workloads.

## 6. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- XGBoost
- Streamlit
- Matplotlib
- Git and GitHub

## 7. Project Structure

```text
Adaptive-Edge-Cloud-Workload-Management/
│
├── dashboard/
│   └── app.py
│
├── edge/
│   └── app.py
│
├── ml_model/
│   ├── data/
│   ├── model.py
│   ├── compare_models.py
│   ├── placement_engine.py
│   ├── execution_simulator.py
│   ├── catboost_confidence.py
│   └── other model and analysis files
│
├── monitoring/
│   ├── dashboard.py
│   ├── monitor.py
│   └── style.css
│
├── orchestrator/
│   └── app.py
│
├── workload_generator/
│   └── generator.py
│
├── requirements.txt
└── README.md
```

## 8. Installation

### Prerequisites

- Python
- pip
- Visual Studio Code (recommended)

### Setup

Clone the repository:

```bash
git clone https://github.com/kl2300032533/Adaptive-Edge-Cloud-Workload-Management.git
```

Navigate to the project directory:

```bash
cd Adaptive-Edge-Cloud-Workload-Management
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment.

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 9. Monitoring Dashboard

The project includes a Streamlit-based monitoring dashboard designed to display:

- Workload placement information
- Execution status
- Placement distribution
- Execution performance
- Historical workload logs

The dashboard uses an external CSS file to support dark and light themes.

## 10. Current Implementation Status

The current project implementation includes:

- Dataset preprocessing
- Machine learning model experimentation
- Workload generation and simulation
- Placement decision logic
- Resource-based fallback handling
- CSV-based execution and placement logging
- Streamlit monitoring dashboard

Workload execution is currently simulated locally. Deployment across actual distributed Device/Edge and Cloud environments is not part of the current implementation.

## 11. Future Enhancements

- Deploy workloads on real edge devices and cloud infrastructure.
- Integrate Docker containers for workload isolation.
- Introduce real-time resource monitoring.
- Improve workload classification performance.
- Explore advanced scheduling and optimization techniques.
- Extend the system to distributed edge-cloud environments.

## 12. Repository

GitHub: https://github.com/kl2300032533/Adaptive-Edge-Cloud-Workload-Management