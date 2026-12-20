import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from tensorflow.keras.models import load_model


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

DATA_PATH = "weatherAUS.csv"
CLEAN_PATH = "weatherAUS_outlier_removed.csv"

METADATA_PATH = "dataset/lstm_sequence_metadata.csv"
SPLIT_PATH = "dataset/lstm_time_based_split.npz"

RF_MODEL_PATH = "models/best_random_forest.pkl"
LSTM_MODEL_PATH = "models/lstm_time_based_model.keras"

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nSTEP 1: Loading datasets...")

original = pd.read_csv(DATA_PATH)

original["Date"] = pd.to_datetime(
    original["Date"],
    errors="coerce"
)

original = original.dropna().copy()

original["_Date"] = original["Date"]
original["_Location"] = original["Location"]

original["Month"] = original["Date"].dt.month
original = original.drop(columns=["Date"])

for col in original.select_dtypes(
    include=["object", "str"]
).columns:

    original[col] = (
        original[col].astype("category").cat.codes
    )

clean = pd.read_csv(CLEAN_PATH)

merge_columns = list(clean.columns)

aligned = clean.merge(
    original[merge_columns + ["_Date", "_Location"]],
    on=merge_columns,
    how="left",
    validate="one_to_one"
)

if aligned["_Date"].isna().any():
    raise ValueError("Date alignment failed!")

print("Aligned rows:", len(aligned))


# --------------------------------------------------
# 3. LOAD TIME-BASED SPLIT
# --------------------------------------------------

print("\nSTEP 2: Loading time-based split...")

metadata = pd.read_csv(METADATA_PATH)

metadata["Start_Date"] = pd.to_datetime(
    metadata["Start_Date"]
)

metadata["End_Date"] = pd.to_datetime(
    metadata["End_Date"]
)

metadata = metadata.sort_values(
    ["End_Date", "Location", "Segment_ID"]
).reset_index(drop=True)

split = np.load(SPLIT_PATH)

X_train = split["X_train"]
y_train = split["y_train"]

X_val = split["X_val"]
y_val = split["y_val"]

X_test = split["X_test"]
y_test = split["y_test"]

train_cutoff = pd.Timestamp("2014-10-07")
val_cutoff = pd.Timestamp("2016-01-04")

train_meta = metadata[
    metadata["End_Date"] <= train_cutoff
].copy()

val_meta = metadata[
    (metadata["Start_Date"] > train_cutoff)
    & (metadata["End_Date"] <= val_cutoff)
].copy()

test_meta = metadata[
    metadata["Start_Date"] > val_cutoff
].copy()


# --------------------------------------------------
# 4. VERIFY LABEL ALIGNMENT
# --------------------------------------------------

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

    if not np.array_equal(
        rows["Target"].to_numpy(),
        expected_y
    ):
        raise ValueError(f"{name}: Target order mismatch!")

    if not np.array_equal(
        rows["RainTomorrow"].to_numpy(),
        expected_y
    ):
        raise ValueError(f"{name}: Weather labels mismatch!")

    print(f"{name}: {len(rows)} samples verified.")

    return rows


train_rows = prepare_rows(
    train_meta, y_train, "Training"
)

val_rows = prepare_rows(
    val_meta, y_val, "Validation"
)

test_rows = prepare_rows(
    test_meta, y_test, "Testing"
)


# --------------------------------------------------
# 5. RANDOM FOREST FEATURES
# --------------------------------------------------

print("\nSTEP 3: Preparing RF features...")

feature_columns = [
    "Location",
    "MinTemp",
    "MaxTemp",
    "Rainfall",
    "Evaporation",
    "Sunshine",
    "WindGustDir",
    "WindGustSpeed",
    "WindDir9am",
    "WindDir3pm",
    "WindSpeed9am",
    "WindSpeed3pm",
    "Humidity9am",
    "Humidity3pm",
    "Pressure9am",
    "Pressure3pm",
    "Cloud9am",
    "Cloud3pm",
    "Temp9am",
    "Temp3pm",
    "RainToday",
    "Month"
]

X_rf_train = train_rows[feature_columns]
X_rf_val = val_rows[feature_columns]
X_rf_test = test_rows[feature_columns]

if X_rf_train.isna().any().any():
    raise ValueError("Missing RF training values!")

if X_rf_val.isna().any().any():
    raise ValueError("Missing RF validation values!")

if X_rf_test.isna().any().any():
    raise ValueError("Missing RF test values!")

print("RF feature count:", len(feature_columns))


# --------------------------------------------------
# 6. TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nSTEP 4: Training Random Forest...")

existing_pipeline = joblib.load(RF_MODEL_PATH)

fair_rf = clone(existing_pipeline)

fair_rf.fit(
    X_rf_train,
    y_train
)

joblib.dump(
    fair_rf,
    "models/time_based_random_forest.pkl"
)

print("Random Forest training completed!")


# --------------------------------------------------
# 7. RANDOM FOREST VALIDATION THRESHOLD
# --------------------------------------------------

print("\nSTEP 5: Tuning RF threshold...")

rf_val_prob = fair_rf.predict_proba(
    X_rf_val
)[:, 1]

threshold_results = []

for threshold in np.arange(0.20, 0.81, 0.05):

    predictions = (
        rf_val_prob >= threshold
    ).astype(int)

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "F1 Score": f1
    })

threshold_df = pd.DataFrame(threshold_results)

best_rf_threshold = float(
    threshold_df.loc[
        threshold_df["F1 Score"].idxmax(),
        "Threshold"
    ]
)

threshold_df.to_csv(
    "results/time_based_rf_threshold_comparison.csv",
    index=False
)

with open(
    "results/time_based_rf_best_threshold.json",
    "w"
) as f:

    json.dump(
        {"best_threshold": best_rf_threshold},
        f,
        indent=4
    )

print("Best RF threshold:", best_rf_threshold)


# --------------------------------------------------
# 8. LOAD TIME-BASED LSTM
# --------------------------------------------------

print("\nSTEP 6: Loading Time-Based LSTM...")

lstm_model = load_model(LSTM_MODEL_PATH)

lstm_val_prob = lstm_model.predict(
    X_val,
    verbose=0
).ravel()

lstm_test_prob = lstm_model.predict(
    X_test,
    verbose=0
).ravel()


# Load previously validation-selected LSTM threshold
with open(
    "results/lstm_time_based_best_threshold.json",
    "r"
) as f:

    lstm_threshold_data = json.load(f)

lstm_threshold = float(
    lstm_threshold_data["best_threshold"]
)

print("LSTM threshold:", lstm_threshold)


# --------------------------------------------------
# 9. TEST PREDICTIONS
# --------------------------------------------------

print("\nSTEP 7: Final test evaluation...")

rf_test_prob = fair_rf.predict_proba(
    X_rf_test
)[:, 1]

rf_test_pred = (
    rf_test_prob >= best_rf_threshold
).astype(int)

lstm_test_pred = (
    lstm_test_prob >= lstm_threshold
).astype(int)


# --------------------------------------------------
# 10. METRICS
# --------------------------------------------------

def calculate_metrics(y_true, predictions, probabilities):

    return {
        "Accuracy": accuracy_score(
            y_true, predictions
        ),

        "Precision": precision_score(
            y_true, predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true, predictions,
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_true, predictions,
            zero_division=0
        ),

        "ROC AUC": roc_auc_score(
            y_true, probabilities
        )
    }


rf_metrics = calculate_metrics(
    y_test,
    rf_test_pred,
    rf_test_prob
)

lstm_metrics = calculate_metrics(
    y_test,
    lstm_test_pred,
    lstm_test_prob
)


# --------------------------------------------------
# 11. SAVE COMPARISON
# --------------------------------------------------

comparison = pd.DataFrame([
    {
        "Model": "Time-Based Random Forest",
        "Threshold": best_rf_threshold,
        **rf_metrics
    },
    {
        "Model": "Time-Based LSTM",
        "Threshold": lstm_threshold,
        **lstm_metrics
    }
])

comparison.to_csv(
    "results/time_based_rf_lstm_comparison.csv",
    index=False
)


# --------------------------------------------------
# 12. CONFUSION MATRICES
# --------------------------------------------------

rf_cm = confusion_matrix(
    y_test,
    rf_test_pred
)

lstm_cm = confusion_matrix(
    y_test,
    lstm_test_pred
)

pd.DataFrame(
    rf_cm,
    index=["Actual No Rain", "Actual Rain"],
    columns=["Predicted No Rain", "Predicted Rain"]
).to_csv(
    "results/time_based_rf_confusion_matrix.csv"
)

pd.DataFrame(
    lstm_cm,
    index=["Actual No Rain", "Actual Rain"],
    columns=["Predicted No Rain", "Predicted Rain"]
).to_csv(
    "results/time_based_lstm_confusion_matrix.csv"
)


# --------------------------------------------------
# 13. CLASSIFICATION REPORTS
# --------------------------------------------------

with open(
    "results/time_based_rf_classification_report.txt",
    "w"
) as f:

    f.write(
        classification_report(
            y_test,
            rf_test_pred,
            target_names=["No Rain", "Rain"],
            zero_division=0
        )
    )

with open(
    "results/time_based_lstm_classification_report.txt",
    "w"
) as f:

    f.write(
        classification_report(
            y_test,
            lstm_test_pred,
            target_names=["No Rain", "Rain"],
            zero_division=0
        )
    )


# --------------------------------------------------
# 14. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 65)
print("TIME-BASED RANDOM FOREST vs LSTM")
print("=" * 65)

print("\nSelected thresholds:")
print("Random Forest:", best_rf_threshold)
print("LSTM:", lstm_threshold)

print("\nFinal Comparison:")
print(comparison.to_string(index=False))

print("\nRandom Forest Confusion Matrix:")
print(rf_cm)

print("\nLSTM Confusion Matrix:")
print(lstm_cm)

print("\nRandom Forest Classification Report:")
print(
    classification_report(
        y_test,
        rf_test_pred,
        target_names=["No Rain", "Rain"],
        zero_division=0
    )
)

print("\nLSTM Classification Report:")
print(
    classification_report(
        y_test,
        lstm_test_pred,
        target_names=["No Rain", "Rain"],
        zero_division=0
    )
)

print("\nAll results saved successfully!")