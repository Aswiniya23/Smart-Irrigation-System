
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("\nSTEP 1: Loading datasets...")

DATA_PATH = "weatherAUS.csv"
CLEAN_PATH = "weatherAUS_outlier_removed.csv"

metadata = pd.read_csv("dataset/lstm_sequence_metadata.csv")
split = np.load("dataset/lstm_time_based_split.npz")

original = pd.read_csv(DATA_PATH)
original["Date"] = pd.to_datetime(original["Date"], errors="coerce")
original = original.dropna().copy()

original["_Date"] = original["Date"]
original["Month"] = original["Date"].dt.month
original = original.drop(columns=["Date"])

for col in original.select_dtypes(include=["object", "str"]).columns:
    original[col] = original[col].astype("category").cat.codes

clean = pd.read_csv(CLEAN_PATH)

aligned = clean.merge(
    original[list(clean.columns) + ["_Date"]],
    on=list(clean.columns),
    how="left",
    validate="one_to_one"
)

if aligned["_Date"].isna().any():
    raise ValueError("Date alignment failed!")

metadata["Start_Date"] = pd.to_datetime(metadata["Start_Date"])
metadata["End_Date"] = pd.to_datetime(metadata["End_Date"])

metadata = metadata.sort_values(
    ["End_Date", "Location", "Segment_ID"]
).reset_index(drop=True)

train_cutoff = pd.Timestamp("2014-10-07")
val_cutoff = pd.Timestamp("2016-01-04")

train_meta = metadata[metadata["End_Date"] <= train_cutoff]
val_meta = metadata[
    (metadata["Start_Date"] > train_cutoff) &
    (metadata["End_Date"] <= val_cutoff)
]
test_meta = metadata[metadata["Start_Date"] > val_cutoff]


def prepare_rows(meta, expected_y, name):
    rows = meta.merge(
        aligned,
        left_on=["Location", "End_Date"],
        right_on=["Location", "_Date"],
        how="left",
        validate="one_to_one",
        sort=False,
        indicator=True
    )

    if not (rows["_merge"] == "both").all():
        raise ValueError(f"{name}: Missing records!")

    if not np.array_equal(rows["Target"].to_numpy(), expected_y):
        raise ValueError(f"{name}: Target mismatch!")

    if not np.array_equal(rows["RainTomorrow"].to_numpy(), expected_y):
        raise ValueError(f"{name}: RainTomorrow mismatch!")

    print(f"{name}: {len(rows)} samples verified.")
    return rows


y_train = split["y_train"]
y_val = split["y_val"]
y_test = split["y_test"]

train_rows = prepare_rows(train_meta, y_train, "Training")
val_rows = prepare_rows(val_meta, y_val, "Validation")
test_rows = prepare_rows(test_meta, y_test, "Testing")


print("\nSTEP 2: Preparing features...")

features = [
    "Location", "MinTemp", "MaxTemp", "Rainfall",
    "Evaporation", "Sunshine", "WindGustDir",
    "WindGustSpeed", "WindDir9am", "WindDir3pm",
    "WindSpeed9am", "WindSpeed3pm", "Humidity9am",
    "Humidity3pm", "Pressure9am", "Pressure3pm",
    "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm",
    "RainToday", "Month"
]

X_train = train_rows[features]
X_val = val_rows[features]
X_test = test_rows[features]

if X_train.isna().any().any() or X_val.isna().any().any() or X_test.isna().any().any():
    raise ValueError("Missing feature values detected!")

print("Feature count:", len(features))


print("\nSTEP 3: Training Logistic Regression...")

lr_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ))
])

lr_model.fit(X_train, y_train)

joblib.dump(lr_model, "models/time_based_logistic_regression.pkl")

print("Logistic Regression training completed!")


print("\nSTEP 4: Training ANN...")

ann_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        learning_rate_init=0.001,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=42
    ))
])

ann_model.fit(X_train, y_train)

joblib.dump(ann_model, "models/time_based_ann.pkl")

print("ANN training completed!")


print("\nSTEP 5: Validation threshold tuning...")


def find_best_threshold(model, X, y):
    probabilities = model.predict_proba(X)[:, 1]

    results = []

    for threshold in np.arange(0.20, 0.81, 0.05):
        predictions = (probabilities >= threshold).astype(int)

        results.append({
            "Threshold": round(float(threshold), 2),
            "F1 Score": f1_score(y, predictions, zero_division=0)
        })

    df = pd.DataFrame(results)

    best = float(
        df.loc[df["F1 Score"].idxmax(), "Threshold"]
    )

    return best, df


lr_threshold, lr_threshold_df = find_best_threshold(
    lr_model, X_val, y_val
)

ann_threshold, ann_threshold_df = find_best_threshold(
    ann_model, X_val, y_val
)

lr_threshold_df.to_csv(
    "results/time_based_lr_threshold_comparison.csv",
    index=False
)

ann_threshold_df.to_csv(
    "results/time_based_ann_threshold_comparison.csv",
    index=False
)

with open("results/time_based_lr_best_threshold.json", "w") as f:
    json.dump({"best_threshold": lr_threshold}, f, indent=4)

with open("results/time_based_ann_best_threshold.json", "w") as f:
    json.dump({"best_threshold": ann_threshold}, f, indent=4)

print("LR threshold:", lr_threshold)
print("ANN threshold:", ann_threshold)


print("\nSTEP 6: Final test evaluation...")


def evaluate_model(name, model, threshold):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1 Score": f1_score(y_test, predictions, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    }

    cm = confusion_matrix(y_test, predictions)

    safe_name = name.lower().replace(" ", "_")

    pd.DataFrame(
        cm,
        index=["Actual No Rain", "Actual Rain"],
        columns=["Predicted No Rain", "Predicted Rain"]
    ).to_csv(f"results/time_based_{safe_name}_confusion_matrix.csv")

    with open(f"results/time_based_{safe_name}_report.txt", "w") as f:
        f.write(classification_report(
            y_test,
            predictions,
            target_names=["No Rain", "Rain"],
            zero_division=0
        ))

    print(f"\n{name} Confusion Matrix:")
    print(cm)

    print(f"\n{name} Classification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["No Rain", "Rain"],
        zero_division=0
    ))

    return metrics


lr_metrics = evaluate_model(
    "Logistic Regression", lr_model, lr_threshold
)

ann_metrics = evaluate_model(
    "ANN", ann_model, ann_threshold
)


comparison = pd.DataFrame([lr_metrics, ann_metrics])

comparison.to_csv(
    "results/time_based_lr_ann_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("TIME-BASED LOGISTIC REGRESSION vs ANN")
print("=" * 65)

print(comparison.to_string(index=False))

print("\nAll LR and ANN results saved successfully!")
