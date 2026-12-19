import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# ==========================================
# 1. LOAD SEQUENCE DATA
# ==========================================

print("Loading LSTM sequence dataset...")

dataset = np.load("dataset/lstm_sequences.npz")

X = dataset["X"]
y = dataset["y"]

metadata = pd.read_csv(
    "dataset/lstm_sequence_metadata.csv"
)

# ==========================================
# 2. VALIDATE DATA
# ==========================================

if X.ndim != 3:
    raise ValueError("Invalid X dimensions.")

if X.shape[1:] != (7, 4):
    raise ValueError(
        f"Expected input shape (7, 4), got {X.shape[1:]}"
    )

if len(X) != len(y) or len(X) != len(metadata):
    raise ValueError(
        "X, y and metadata row counts do not match."
    )

required_columns = ["Location", "Segment_ID"]

for column in required_columns:
    if column not in metadata.columns:
        raise ValueError(
            f"{column} missing from sequence metadata."
        )

# ==========================================
# 3. CREATE GROUPS
# ==========================================

groups = (
    metadata["Location"].astype(str)
    + "_"
    + metadata["Segment_ID"].astype(str)
)

# ==========================================
# 4. STRATIFIED GROUP SPLIT
# ==========================================

print("\nPerforming Stratified Group Split...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X[train_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

# ==========================================
# 5. CHECK GROUP LEAKAGE
# ==========================================

train_groups = set(groups.iloc[train_idx])
test_groups = set(groups.iloc[test_idx])

overlap = train_groups.intersection(test_groups)

if len(overlap) > 0:
    raise ValueError(
        "Group leakage detected between training and testing!"
    )

# ==========================================
# 6. SAVE TRAIN TEST DATA
# ==========================================

np.savez_compressed(
    "dataset/lstm_train_test.npz",
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test
)

# ==========================================
# 7. DISPLAY SUMMARY
# ==========================================

print("\n====================================")
print("LSTM TRAIN TEST SPLIT SUMMARY")
print("====================================")

print("Input Features:", X.shape[2])
print("Sequence Length:", X.shape[1])

print("\nTraining X:", X_train.shape)
print("Testing X:", X_test.shape)

print("\nTraining Target Distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nTesting Target Distribution:")
print(pd.Series(y_test).value_counts().sort_index())

print("\nTraining Groups:", len(train_groups))
print("Testing Groups:", len(test_groups))
print("Overlapping Groups:", len(overlap))

print("\nGroup Leakage Check: PASSED")

print("\nLSTM TRAIN TEST SPLIT COMPLETED!")
print("====================================")