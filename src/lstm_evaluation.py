import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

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
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Dataset is in project root folder
DATA_PATH = os.path.join(
    BASE_DIR, "lstm_train_test.npz"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "lstm_rainfall_model.keras"
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "results"
)

HISTORY_PATH = os.path.join(
    RESULTS_DIR, "lstm_training_history.npz"
)

os.makedirs(RESULTS_DIR, exist_ok=True)

# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Test dataset not found: {DATA_PATH}"
    )

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

# ==========================================
# 3. LOAD TEST DATA
# ==========================================

print("\nLoading LSTM test dataset...")

data = np.load(DATA_PATH)

X_test = data["X_test"]
y_test = data["y_test"].astype(int)

if X_test.shape[1:] != (7, 4):
    raise ValueError(
        f"Expected input shape (7, 4), got {X_test.shape[1:]}"
    )

print("Test Data Shape:", X_test.shape)

# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

print("\nLoading trained LSTM model...")

model = load_model(MODEL_PATH)

# ==========================================
# 5. GENERATE PREDICTIONS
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
# 6. CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

if len(np.unique(y_test)) == 2:

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    average_precision = average_precision_score(
        y_test,
        y_probability
    )

else:
    roc_auc = float("nan")
    average_precision = float("nan")

# ==========================================
# 7. DISPLAY EVALUATION RESULTS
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
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["No Rain", "Rain"],
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Save confusion matrix image

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Rain", "Rain"]
)

fig, ax = plt.subplots(figsize=(7, 6))

disp.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

plt.title("LSTM Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "lstm_confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Save confusion matrix CSV

pd.DataFrame(
    cm,
    index=["Actual No Rain", "Actual Rain"],
    columns=["Predicted No Rain", "Predicted Rain"]
).to_csv(
    os.path.join(
        RESULTS_DIR,
        "lstm_confusion_matrix.csv"
    )
)

# ==========================================
# 9. ROC CURVE
# ==========================================

if len(np.unique(y_test)) == 2:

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
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("LSTM ROC Curve")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "lstm_roc_curve.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# ==========================================
# 10. PRECISION-RECALL CURVE
# ==========================================

if len(np.unique(y_test)) == 2:

    precision_values, recall_values, thresholds = (
        precision_recall_curve(
            y_test,
            y_probability
        )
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
        os.path.join(
            RESULTS_DIR,
            "lstm_precision_recall_curve.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# ==========================================
# 11. TRAINING LOSS CURVE
# ==========================================

if os.path.exists(HISTORY_PATH):

    print("\nGenerating Training Loss Curve...")

    history = np.load(HISTORY_PATH)

    train_loss = history["loss"]
    val_loss = history["val_loss"]

    if len(train_loss) > 0 and len(val_loss) > 0:

        epochs = range(
            1,
            len(train_loss) + 1
        )

        plt.figure(figsize=(8, 6))

        plt.plot(
            epochs,
            train_loss,
            label="Training Loss"
        )

        plt.plot(
            epochs,
            val_loss,
            label="Validation Loss"
        )

        plt.xlabel("Epoch")
        plt.ylabel("Loss")

        plt.title(
            "LSTM Training and Validation Loss"
        )

        plt.legend()
        plt.grid(alpha=0.3)

        plt.savefig(
            os.path.join(
                RESULTS_DIR,
                "lstm_loss_curve.png"
            ),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print("Loss Curve Generated!")

else:

    print(
        "\nWARNING: Training history not found. "
        "Loss curve was not generated."
    )

# ==========================================
# 12. PERFORMANCE METRICS GRAPH
# ==========================================

metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC"
]

metric_values = [
    accuracy,
    precision,
    recall,
    f1,
    roc_auc
]

plt.figure(figsize=(9, 6))

plt.bar(
    metric_names,
    metric_values
)

plt.ylim(0, 1)

plt.ylabel("Score")
plt.title("LSTM Performance Metrics")

plt.xticks(rotation=15)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "lstm_performance_metrics.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 13. SAVE EVALUATION METRICS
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
    os.path.join(
        RESULTS_DIR,
        "lstm_evaluation.csv"
    ),
    index=False
)

# ==========================================
# 14. SAVE CLASSIFICATION REPORT
# ==========================================

with open(
    os.path.join(
        RESULTS_DIR,
        "lstm_classification_report.txt"
    ),
    "w"
) as file:

    file.write(report)

# ==========================================
# 15. FINAL SUMMARY
# ==========================================

print("\n====================================")
print("LSTM EVALUATION COMPLETED!")
print("====================================")

print("\nGenerated Files:")

files = [
    "lstm_evaluation.csv",
    "lstm_confusion_matrix.csv",
    "lstm_confusion_matrix.png",
    "lstm_roc_curve.png",
    "lstm_precision_recall_curve.png",
    "lstm_loss_curve.png",
    "lstm_performance_metrics.png",
    "lstm_classification_report.txt"
]

for filename in files:

    path = os.path.join(
        RESULTS_DIR,
        filename
    )

    if os.path.exists(path):
        print("[OK]", filename)
    else:
        print("[NOT GENERATED]", filename)

print("\n====================================")