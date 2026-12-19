import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# Project directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

# Load datasets
all_data = pd.read_csv(
    os.path.join(DATA_DIR, "weatherAUS_outlier_removed.csv")
)

selected_data = pd.read_csv(
    os.path.join(DATA_DIR, "weatherAUS_selected.csv")
)

datasets = {
    "all_features": all_data,
    "selected_features": selected_data
}

evaluation_results = []

# Evaluate both ANN models
for name, data in datasets.items():

    print("\n" + "=" * 50)
    print("ANN EVALUATION:", name.upper())
    print("=" * 50)

    X = data.drop("RainTomorrow", axis=1)
    y = data["RainTomorrow"]

    # Recreate the same train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Load existing trained model
    model_path = os.path.join(
        MODEL_DIR,
        f"{name}_ANN.pkl"
    )

    model = joblib.load(model_path)

    # Predictions
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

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

    roc_auc = roc_auc_score(
        y_test, y_probability
    )

    print("\nAccuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(roc_auc, 4))

    # Store evaluation metrics
    evaluation_results.append({
        "Model": f"ANN - {name.replace('_', ' ').title()}",
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

    # Classification report
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Rain", "Rain"],
            zero_division=0
        )
    )

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Rain", "Rain"],
        yticklabels=["No Rain", "Rain"]
    )

    plt.title(f"ANN Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            f"{name}_ANN_confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    curve_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"ANN (AUC = {curve_auc:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.title(f"ANN ROC Curve - {name}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            f"{name}_ANN_roc_curve.png"
        ),
        dpi=300
    )

    plt.close()

    print("\nEvaluation images saved successfully!")


# Save all ANN metrics into CSV
evaluation_df = pd.DataFrame(evaluation_results)

evaluation_path = os.path.join(
    RESULTS_DIR,
    "ann_evaluation.csv"
)

evaluation_df.to_csv(
    evaluation_path,
    index=False
)

print("\n" + "=" * 50)
print("ANN EVALUATION COMPLETED!")
print("=" * 50)

print("\nFinal ANN Metrics:")
print(evaluation_df.to_string(index=False))

print("\nMetrics saved to:", evaluation_path)
