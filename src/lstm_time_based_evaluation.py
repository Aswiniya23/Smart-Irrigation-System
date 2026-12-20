
import os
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

# =====================================
# 1. LOAD TEST DATA
# =====================================

print("Loading test dataset...")

data = np.load("dataset/lstm_time_based_split.npz")

X_test = data["X_test"]
y_test = data["y_test"]

# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

print("\nLoading time-based LSTM model...")

model = tf.keras.models.load_model(
    "models/lstm_time_based_model.keras"
)

# =====================================
# 3. PREDICTION
# =====================================

print("\nPredicting test data...")

y_probability = model.predict(X_test).flatten()

threshold = 0.5

y_pred = (y_probability >= threshold).astype(int)

# =====================================
# 4. EVALUATION METRICS
# =====================================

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

# =====================================
# 5. DISPLAY RESULTS
# =====================================

print("\n========== TIME-BASED LSTM RESULTS ==========")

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

# =====================================
# 6. SAVE RESULTS
# =====================================

os.makedirs("results", exist_ok=True)

results = pd.DataFrame([{
    "Model": "Time-Based LSTM",
    "Threshold": threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "ROC_AUC": roc_auc
}])

results.to_csv(
    "results/lstm_time_based_evaluation.csv",
    index=False
)

print("\nEvaluation results saved!")
