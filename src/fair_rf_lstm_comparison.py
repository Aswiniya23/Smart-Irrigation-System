import os
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

DATASET_PATH = "dataset/weatherAUS.csv"
CLEAN_PATH = "dataset/weatherAUS_outlier_removed.csv"

METADATA_PATH = "dataset/lstm_sequence_metadata.csv"
SPLIT_PATH = "dataset/lstm_train_test.npz"

RF_MODEL_PATH = "models/best_random_forest.pkl"
LSTM_MODEL_PATH = "models/lstm_rainfall_model.keras"

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# --------------------------------------------------
# 2. LOAD ORIGINAL AND CLEAN DATA
# --------------------------------------------------

print("\nSTEP 1: Loading datasets...")

original = pd.read_csv(DATASET_PATH)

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

    original[col] = original[col].astype("category").cat.codes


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
# 3. RECREATE LSTM GROUPS
# --------------------------------------------------

print("\nSTEP 2: Recreating sequence groups...")

aligned["_Date"] = pd.to_datetime(aligned["_Date"])

aligned = aligned.sort_values(
    ["_Location", "_Date"]
).reset_index(drop=True)

aligned["Date_Diff"] = (
    aligned.groupby("_Location")["_Date"]
    .diff()
    .dt.days
)

aligned["Segment"] = (
    aligned["Date_Diff"].gt(1)
    .groupby(aligned["_Location"])
    .cumsum()
)

aligned["Group_ID"] = (
    aligned["Location"].astype(str)
    + "_"
    + aligned["Segment"].astype(str)
)


# --------------------------------------------------
# 4. RECREATE EXACT LSTM TRAIN/TEST SPLIT
# --------------------------------------------------

print("\nSTEP 3: Loading LSTM split...")

metadata = pd.read_csv(METADATA_PATH)

metadata["Start_Date"] = pd.to_datetime(
    metadata["Start_Date"]
)

metadata["End_Date"] = pd.to_datetime(
    metadata["End_Date"]
)

metadata["Group_ID"] = (
    metadata["Location"].astype(str)
    + "_"
    + metadata["Segment_ID"].astype(str)
)

split_data = np.load(SPLIT_PATH)

X = split_data["X_train"]
y = split_data["y_train"]

X_test = split_data["X_test"]
y_test = split_data["y_test"]

if len(metadata) != len(X) + len(X_test):
    raise ValueError("Metadata and sequence counts do not match!")

groups = metadata["Group_ID"].values

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(
        np.zeros(len(metadata)),
        metadata["Target"].values,
        groups
    )
)

train_metadata = metadata.iloc[train_indices].copy()
test_metadata = metadata.iloc[test_indices].copy()

train_groups = set(train_metadata["Group_ID"])
test_groups = set(test_metadata["Group_ID"])

if train_groups.intersection(test_groups):
    raise ValueError("Group leakage detected!")

print("Training groups:", len(train_groups))
print("Testing groups:", len(test_groups))
print("LSTM test samples:", len(y_test))


# --------------------------------------------------
# 5. PREPARE RANDOM FOREST TRAINING DATA
# --------------------------------------------------

print("\nSTEP 4: Preparing Random Forest data...")

existing_pipeline = joblib.load(RF_MODEL_PATH)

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

if len(feature_columns) != 22:
    raise ValueError("Expected 22 Random Forest features!")

train_rows = aligned[
    aligned["Group_ID"].isin(train_groups)
].copy()

X_rf_train = train_rows[feature_columns]
y_rf_train = train_rows["RainTomorrow"]

if X_rf_train.isna().any().any():
    raise ValueError("Missing values in RF training features!")

print("RF training rows:", len(X_rf_train))


# --------------------------------------------------
# 6. PREPARE SAME LSTM TEST ENDPOINTS FOR RF
# --------------------------------------------------

print("\nSTEP 5: Preparing common test samples...")

test_endpoints = test_metadata[
    ["Location", "End_Date", "Target"]
].copy()

test_rows = aligned.merge(
    test_endpoints,
    left_on=["Location", "_Date"],
    right_on=["Location", "End_Date"],
    how="inner",
    validate="one_to_one"
)

if len(test_rows) != len(y_test):
    raise ValueError(
        f"Test sample mismatch! RF: {len(test_rows)}, "
        f"LSTM: {len(y_test)}"
    )

test_rows = test_rows.sort_values(
    ["Location", "End_Date"]
).reset_index(drop=True)

test_endpoints = test_endpoints.sort_values(
    ["Location", "End_Date"]
).reset_index(drop=True)

if not np.array_equal(
    test_rows["Target"].to_numpy(),
    test_endpoints["Target"].to_numpy()
):
    raise ValueError("Test endpoint labels do not match!")

if not np.array_equal(
    test_rows["Target"].to_numpy(),
    y_test
):
    raise ValueError("RF and LSTM test labels do not match!")

X_rf_test = test_rows[feature_columns]
y_rf_test = test_rows["Target"].to_numpy()

print("Common test samples:", len(y_rf_test))


# --------------------------------------------------
# 7. TRAIN A FRESH RANDOM FOREST PIPELINE
# --------------------------------------------------

print("\nSTEP 6: Training fair Random Forest...")

fair_rf = clone(existing_pipeline)

fair_rf.fit(
    X_rf_train,
    y_rf_train
)

joblib.dump(
    fair_rf,
    "models/fair_comparison_random_forest.pkl"
)

print("Fair Random Forest trained successfully!")


# --------------------------------------------------
# 8. RANDOM FOREST EVALUATION
# --------------------------------------------------

print("\nSTEP 7: Evaluating Random Forest...")

rf_predictions = fair_rf.predict(X_rf_test)

rf_probabilities = fair_rf.predict_proba(
    X_rf_test
)[:, 1]


# --------------------------------------------------
# 9. LSTM EVALUATION ON SAME TEST SAMPLES
# --------------------------------------------------

print("\nSTEP 8: Evaluating LSTM...")

from tensorflow.keras.models import load_model

lstm_model = load_model(LSTM_MODEL_PATH)

lstm_probabilities = lstm_model.predict(
    X_test,
    verbose=0
).ravel()

lstm_predictions = (
    lstm_probabilities >= 0.5
).astype(int)


# --------------------------------------------------
# 10. CALCULATE METRICS
# --------------------------------------------------

def calculate_metrics(y_true, predictions, probabilities):

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(
            y_true, probabilities
        )
    }


rf_metrics = calculate_metrics(
    y_test,
    rf_predictions,
    rf_probabilities
)

lstm_metrics = calculate_metrics(
    y_test,
    lstm_predictions,
    lstm_probabilities
)


# --------------------------------------------------
# 11. SAVE COMPARISON RESULTS
# --------------------------------------------------

comparison = pd.DataFrame([
    {
        "Model": "Random Forest",
        **rf_metrics
    },
    {
        "Model": "LSTM",
        **lstm_metrics
    }
])

comparison.to_csv(
    "results/fair_rf_lstm_comparison.csv",
    index=False
)


# --------------------------------------------------
# 12. SAVE CONFUSION MATRICES
# --------------------------------------------------

rf_cm = confusion_matrix(
    y_test,
    rf_predictions
)

lstm_cm = confusion_matrix(
    y_test,
    lstm_predictions
)

pd.DataFrame(
    rf_cm,
    index=["Actual No Rain", "Actual Rain"],
    columns=["Predicted No Rain", "Predicted Rain"]
).to_csv(
    "results/fair_rf_confusion_matrix.csv"
)

pd.DataFrame(
    lstm_cm,
    index=["Actual No Rain", "Actual Rain"],
    columns=["Predicted No Rain", "Predicted Rain"]
).to_csv(
    "results/fair_lstm_confusion_matrix.csv"
)


# --------------------------------------------------
# 13. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 55)
print("FAIR RANDOM FOREST vs LSTM COMPARISON")
print("=" * 55)

print("\n", comparison.to_string(index=False))

print("\nRandom Forest Confusion Matrix:")
print(rf_cm)

print("\nLSTM Confusion Matrix:")
print(lstm_cm)

print("\nRandom Forest Classification Report:")
print(
    classification_report(
        y_test,
        rf_predictions,
        target_names=["No Rain", "Rain"],
        zero_division=0
    )
)

print("\nLSTM Classification Report:")
print(
    classification_report(
        y_test,
        lstm_predictions,
        target_names=["No Rain", "Rain"],
        zero_division=0
    )
)

print("\nAll comparison files saved successfully!")
