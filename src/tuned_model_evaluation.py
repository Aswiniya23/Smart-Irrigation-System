import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# 1. Load Original Dataset

data = pd.read_csv(
    "dataset/weatherAUS_outlier_removed.csv"
)

X = data.drop("RainTomorrow", axis=1)
y = data["RainTomorrow"]


# 2. Recreate Same Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 3. Load Tuned Model

model = joblib.load(
    "models/best_random_forest.pkl"
)


# 4. Predict Using Raw Test Data

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# 5. Calculate Evaluation Metrics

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


# 6. Display Results

print("\nTUNED RANDOM FOREST - FINAL EVALUATION")
print("--------------------------------------")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {roc_auc:.4f}")


# 7. Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# 8. Classification Report

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Rain", "Rain"],
        zero_division=0
    )
)


# 9. Save Results

results = pd.DataFrame([{
    "Model": "Tuned Random Forest",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC AUC": roc_auc
}])

results.to_csv(
    "results/tuned_random_forest_evaluation.csv",
    index=False
)

print("\nEvaluation Results Saved Successfully!")