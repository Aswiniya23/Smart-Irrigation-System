
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Load test dataset
data = np.load("dataset/lstm_time_based_split.npz")

X_test = data["X_test"]
y_test = data["y_test"]

# Load trained model
model = tf.keras.models.load_model(
    "models/lstm_time_based_model.keras"
)

# Load selected validation threshold
with open(
    "results/lstm_time_based_best_threshold.json",
    "r"
) as file:
    threshold_data = json.load(file)

threshold = threshold_data["best_threshold"]

print("Selected Threshold:", threshold)

# Predict test data
y_probability = model.predict(X_test).flatten()

# Generate ROC and Precision-Recall Curve Data
from sklearn.metrics import roc_curve, precision_recall_curve

fpr, tpr, _ = roc_curve(y_test, y_probability)

pr_precision, pr_recall, _ = precision_recall_curve(
    y_test, y_probability
)

np.savez_compressed(
    "results/lstm_time_based_curve_data.npz",
    fpr=fpr,
    tpr=tpr,
    precision=pr_precision,
    recall=pr_recall
)

print("Curve data saved successfully!")

y_pred = (y_probability >= threshold).astype(int)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_probability)

# Display results
print("\n========== FINAL TEST RESULTS ==========")

print(f"Threshold : {threshold}")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")
print(f"ROC-AUC   : {roc_auc * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Rain", "Rain"],
    zero_division=0
))

# Save final results
os.makedirs("results", exist_ok=True)

result = pd.DataFrame([{
    "Model": "Time-Based LSTM",
    "Threshold": threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "ROC_AUC": roc_auc
}])

result.to_csv(
    "results/lstm_time_based_final_evaluation.csv",
    index=False
)

print("\nFinal evaluation saved successfully!")