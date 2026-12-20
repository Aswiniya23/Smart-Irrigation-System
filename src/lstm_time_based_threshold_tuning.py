import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load validation data
data = np.load("dataset/lstm_time_based_split.npz")

X_val = data["X_val"]
y_val = data["y_val"]

# Load model
model = tf.keras.models.load_model(
    "models/lstm_time_based_model.keras"
)

print("Predicting validation data...")

y_probability = model.predict(X_val).flatten()

# Threshold comparison
thresholds = np.arange(0.20, 0.81, 0.05)

results = []

for threshold in thresholds:

    y_pred = (y_probability >= threshold).astype(int)

    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val, y_pred, zero_division=0
    )

    recall = recall_score(
        y_val, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred, zero_division=0
    )

    results.append({
        "Threshold": round(float(threshold), 2),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

# Create DataFrame
df = pd.DataFrame(results)

print("\n========== THRESHOLD COMPARISON ==========")
print(df.to_string(index=False))

# Select best F1 threshold
best_row = df.loc[df["F1_Score"].idxmax()]

best_threshold = float(best_row["Threshold"])

print("\nBest Threshold:", best_threshold)
print("Best F1 Score:", round(best_row["F1_Score"] * 100, 2), "%")

# Save results
os.makedirs("results", exist_ok=True)

df.to_csv(
    "results/lstm_time_based_threshold_comparison.csv",
    index=False
)

with open(
    "results/lstm_time_based_best_threshold.json",
    "w"
) as file:

    json.dump({
        "best_threshold": best_threshold,
        "best_f1_score": float(best_row["F1_Score"])
    }, file, indent=4)

print("\nThreshold tuning completed!")