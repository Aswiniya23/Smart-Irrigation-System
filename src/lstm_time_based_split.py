
import os
import numpy as np
import pandas as pd

# =====================================
# 1. LOAD SEQUENCE DATA
# =====================================

print("Loading LSTM sequence data...")

data = np.load("dataset/lstm_sequences.npz")

X = data["X"]
y = data["y"]

metadata = pd.read_csv("dataset/lstm_sequence_metadata.csv")

metadata["Start_Date"] = pd.to_datetime(metadata["Start_Date"])
metadata["End_Date"] = pd.to_datetime(metadata["End_Date"])

if len(X) != len(y) or len(X) != len(metadata):
    raise ValueError("Dataset alignment error!")

# =====================================
# 2. SORT ALL DATA TOGETHER
# =====================================

print("Sorting data chronologically...")

sort_order = metadata.sort_values(
    ["End_Date", "Location", "Segment_ID"]
).index.to_numpy()

# IMPORTANT: Same order for X, y and metadata
X = X[sort_order]
y = y[sort_order]

metadata = metadata.iloc[sort_order].reset_index(drop=True)

# =====================================
# 3. DATE-BASED SPLITTING
# =====================================

unique_dates = np.sort(metadata["End_Date"].unique())

train_date = unique_dates[int(len(unique_dates) * 0.70) - 1]
val_date = unique_dates[int(len(unique_dates) * 0.85) - 1]

# =====================================
# 4. CREATE SPLIT MASKS
# =====================================

# Training samples
train_mask = metadata["End_Date"] <= train_date

# Validation samples
# Start_Date avoids overlap with training sequences
val_mask = (
    (metadata["Start_Date"] > train_date) &
    (metadata["End_Date"] <= val_date)
)

# Testing samples
# Start_Date avoids overlap with validation sequences
test_mask = metadata["Start_Date"] > val_date

# =====================================
# 5. CREATE DATASETS
# =====================================

train_idx = np.where(train_mask)[0]
val_idx = np.where(val_mask)[0]
test_idx = np.where(test_mask)[0]

if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
    raise ValueError("One or more datasets are empty!")

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]

# =====================================
# 6. VERIFY CHRONOLOGICAL ORDER
# =====================================

train_end = metadata.iloc[train_idx]["End_Date"].max()
val_start = metadata.iloc[val_idx]["Start_Date"].min()

val_end = metadata.iloc[val_idx]["End_Date"].max()
test_start = metadata.iloc[test_idx]["Start_Date"].min()

if train_end >= val_start:
    raise ValueError("Training and validation sequences overlap!")

if val_end >= test_start:
    raise ValueError("Validation and testing sequences overlap!")

# =====================================
# 7. SAVE DATA
# =====================================

os.makedirs("dataset", exist_ok=True)

np.savez_compressed(
    "dataset/lstm_time_based_split.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test
)

# =====================================
# 8. DISPLAY SUMMARY
# =====================================

print("\n========== TIME BASED SPLIT ==========")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nTraining period:")
print(
    metadata.iloc[train_idx]["Start_Date"].min(),
    "to",
    train_end
)

print("\nValidation period:")
print(
    val_start,
    "to",
    val_end
)

print("\nTesting period:")
print(
    test_start,
    "to",
    metadata.iloc[test_idx]["End_Date"].max()
)

print("\nClass distribution:")
print("Training:", np.unique(y_train, return_counts=True))
print("Validation:", np.unique(y_val, return_counts=True))
print("Testing:", np.unique(y_test, return_counts=True))

print("\nTime-Based Split Completed Successfully!")
