import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("Loading datasets...")

original = pd.read_csv("weatherAUS.csv")
clean = pd.read_csv("weatherAUS_outlier_removed.csv")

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

# --------------------------------------------------
# 2. RESTORE DATE INFORMATION
# --------------------------------------------------

merge_columns = list(clean.columns)

aligned = clean.merge(
    original[merge_columns + ["_Date", "_Location"]],
    on=merge_columns,
    how="left",
    validate="one_to_one"
)

if aligned["_Date"].isna().any():
    raise ValueError("Date alignment failed!")

print("Aligned weather records:", len(aligned))

# --------------------------------------------------
# 3. LOAD METADATA AND SPLIT ARRAYS
# --------------------------------------------------

metadata = pd.read_csv(
    "dataset/lstm_sequence_metadata.csv"
)

metadata["Start_Date"] = pd.to_datetime(
    metadata["Start_Date"]
)

metadata["End_Date"] = pd.to_datetime(
    metadata["End_Date"]
)

split = np.load(
    "dataset/lstm_time_based_split.npz"
)

# IMPORTANT:
# Recreate the exact sorting order used during
# time-based split generation.

metadata = metadata.sort_values(
    ["End_Date", "Location", "Segment_ID"]
).reset_index(drop=True)

train_cutoff = pd.Timestamp("2014-10-07")
val_cutoff = pd.Timestamp("2016-01-04")

# --------------------------------------------------
# 4. RECREATE SPLITS
# --------------------------------------------------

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
# 5. MATCH WITHOUT CHANGING ORDER
# --------------------------------------------------

def verify_split(meta, name, expected_y):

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
        raise ValueError(f"{name}: Missing endpoint records!")

    actual_y = rows["Target"].to_numpy()

    if not np.array_equal(actual_y, expected_y):
        raise ValueError(
            f"{name}: Metadata and LSTM label order mismatch!"
        )

    if not np.array_equal(
        rows["RainTomorrow"].to_numpy(),
        expected_y
    ):
        raise ValueError(
            f"{name}: Weather target order mismatch!"
        )

    print(
        f"{name}: {len(rows)} samples | "
        "Order and labels verified!"
    )

    return rows


# --------------------------------------------------
# 6. VERIFY ALL THREE SPLITS
# --------------------------------------------------

train_rows = verify_split(
    train_meta,
    "TRAINING",
    split["y_train"]
)

val_rows = verify_split(
    val_meta,
    "VALIDATION",
    split["y_val"]
)

test_rows = verify_split(
    test_meta,
    "TESTING",
    split["y_test"]
)

print("\n================================")
print("FINAL ORDER VERIFICATION")
print("================================")

print("Training:", len(train_rows))
print("Validation:", len(val_rows))
print("Testing:", len(test_rows))

print("\nAll sample-order checks passed!")