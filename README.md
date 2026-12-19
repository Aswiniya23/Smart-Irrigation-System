# Smart Irrigation System

An LSTM-Based Rainfall Prediction and Smart Irrigation Simulation System developed using Python, TensorFlow, Flask, HTML, CSS, and JavaScript.

## Project Overview

The Smart Irrigation System uses Long Short-Term Memory (LSTM) deep learning to predict rainfall based on historical weather data and user-provided weather conditions.

The system combines rainfall prediction with soil moisture and rain sensor simulation to determine whether irrigation is required. This helps demonstrate how water wastage can be reduced through intelligent irrigation decisions.

**Note:** This project provides a software-based simulation. It does not use physical sensors, ESP32 hardware, or a real water pump.

## Objectives

- Predict rainfall using an LSTM deep learning model.
- Analyze weather conditions for rainfall prediction.
- Simulate soil moisture and rain sensor conditions.
- Determine pump ON/OFF decisions based on prediction and irrigation rules.
- Provide an interactive web-based irrigation simulator.
- Display model evaluation results.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras, LSTM |
| Machine Learning | Scikit-learn |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Model Storage | Joblib, Keras |

## System Workflow

1. Historical weather data is processed.
2. Weather sequences are prepared for LSTM prediction.
3. The LSTM model predicts rainfall probability.
4. Soil moisture and rain sensor conditions are simulated.
5. Irrigation decision rules are applied.
6. The system displays the pump status.

### Irrigation Decision Rules

- If soil moisture is below the defined threshold, the soil is considered dry.
- If rain is detected, the pump is OFF.
- If predicted rainfall probability is 50% or higher, the pump is OFF.
- If the soil is dry, no rain is detected, and predicted rainfall probability is below 50%, the pump is ON.
- If soil moisture is sufficient, the pump is OFF.

## Model Architecture

The LSTM model uses the following architecture:

- Input Layer: 7 time steps × 4 features
- LSTM Layer: 64 units with tanh activation
- Dropout Layer: 0.2
- Dense Layer: 32 units with ReLU activation
- Output Layer: 1 unit with Sigmoid activation

## Model Performance

The following are the evaluated results of the LSTM rainfall prediction model:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 73.29% |
| Precision | 23.84% |
| Recall | 65.43% |
| F1 Score | 34.95% |
| ROC-AUC | 76.83% |

### Evaluation Visualizations

- LSTM Confusion Matrix
- LSTM Loss Curve
- LSTM ROC Curve

Refer to the `results/` directory for evaluation reports and visualizations.

## Project Structure

```text
Rainfall_Prediction/
│
├── dataset/
│   ├── model_data/
│   ├── lstm_sequence_metadata.csv
│   ├── lstm_sequences.npz
│   └── weatherAUS.csv
│
├── flask_app/
│   ├── static/
│   ├── templates/
│   └── app.py
│
├── models/
│   ├── best_random_forest.pkl
│   ├── selected_features_Random_Forest.pkl
│   └── lstm_rainfall_model.keras
│
├── results/
│   ├── confusion_matrices/
│   ├── roc_curves/
│   ├── lstm_confusion_matrix.png
│   └── lstm_loss_curve.png
│
├── src/
│   ├── lstm_training.py
│   ├── lstm_evaluation.py
│   └── other analysis scripts
│
├── .gitattributes
├── .gitignore
├── .python-version
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Smart-Irrigation-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask Application

```bash
python flask_app/app.py
```

### 7. Open in Browser

```text
http://127.0.0.1:5000
```

## API Endpoint

**Rainfall Prediction API**

```text
POST /api/lstm-predict
```

The API accepts weather conditions, location, soil moisture, dry threshold, and rain sensor status.

It returns rainfall probability, rainfall prediction, soil condition, and irrigation pump decision.

## Dataset

The project uses the WeatherAUS rainfall dataset for weather analysis and rainfall prediction.

## Research Reference

Hassan et al., "Machine Learning-Based Rainfall Prediction: Unveiling Insights and Forecasting for Improved Preparedness", IEEE Access, 2023.

## Project Disclaimer

This project is developed for academic and simulation purposes. Pump operations and sensor readings are simulated through software and are not connected to physical irrigation hardware.