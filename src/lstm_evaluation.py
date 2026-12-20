import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

# ==========================================
# 1. CREATE RESULTS FOLDER
# ==========================================

os.makedirs("results", exist_ok=True)

# ==========================================
# 2. LOAD TEST DATA
# ==========================================

print("Loading LSTM test dataset...")

data = np.load("lstm_train_test.npz")

X_test = data["X_test"]
y_test = data["y_test"]

if X_test.shape[1:] != (7, 4):
    raise ValueError(
        f"Expected test input shape (7, 4), got {X_test.shape[1:]}"
    )

print("Test Data Shape:", X_test.shape)

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

print("\nLoading trained LSTM model...")

model = load_model(
    "models/lstm_rainfall_model.keras"
)

# ==========================================
# 4. MAKE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

y_probability = model.predict(
    X_test,
    verbose=1
).ravel()

y_pred = (
    y_probability >= 0.5
).astype(int)

# ==========================================
# 5. CALCULATE EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(
    y_test, y_pred
)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_test, y_probability
)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n====================================")
print("LSTM FINAL EVALUATION")
print("====================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {roc_auc:.4f}")

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    target_names=["No Rain", "Rain"],
    zero_division=0
)

print(report)

# Save confusion matrix image
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Rain", "Rain"]
)

disp.plot(cmap="Blues")

plt.title("LSTM Confusion Matrix")

plt.savefig(
    "results/lstm_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Save confusion matrix values
pd.DataFrame(
    cm,
    index=["Actual No Rain", "Actual Rain"],
    columns=["Predicted No Rain", "Predicted Rain"]
).to_csv(
    "results/lstm_confusion_matrix.csv"
)

# ==========================================
# 8. ROC CURVE
# ==========================================

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_probability
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"LSTM (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("LSTM ROC Curve")

plt.legend()

plt.savefig(
    "results/lstm_roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 9. SAVE EVALUATION METRICS
# ==========================================

results = pd.DataFrame([{
    "Model": "LSTM",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC AUC": roc_auc
}])

results.to_csv(
    "results/lstm_evaluation.csv",
    index=False
)

# Save classification report
with open(
    "results/lstm_classification_report.txt",
    "w"
) as file:
    file.write(report)

# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n====================================")
print("LSTM EVALUATION COMPLETED!")
print("====================================")

print("Saved Files:")
print("1. results/lstm_evaluation.csv")
print("2. results/lstm_confusion_matrix.csv")
print("3. results/lstm_confusion_matrix.png")
print("4. results/lstm_roc_curve.png")
print("5. results/lstm_classification_report.txt")

print("\n====================================")

# ==========================================
# 9. PRECISION-RECALL CURVE
# ==========================================

precision_values, recall_values, thresholds = precision_recall_curve(
    y_test,
    y_probability
)

average_precision = average_precision_score(
    y_test,
    y_probability
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall_values,
    precision_values,
    label=f"LSTM (AP = {average_precision:.4f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("LSTM Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    "results/lstm_precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Precision-Recall Curve Generated!")

