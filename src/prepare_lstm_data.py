import pandas as pd
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================

SEQUENCE_LENGTH = 7

FEATURES = [
    "Temperature",
    "Humidity",
    "Pressure",
    "WindSpeed"
]


# ==========================================
# LOAD ORIGINAL DATASET
# ==========================================

print("\nLoading original dataset...")

original = pd.read_csv("dataset/weatherAUS.csv")

original["Date"] = pd.to_datetime(original["Date"])


# ==========================================
# PAPER PREPROCESSING
# ==========================================

original = original.dropna().copy()

# Preserve Date and Location
original["_Date"] = original["Date"]
original["_Location"] = original["Location"]

# Extract Month
original["Month"] = original["Date"].dt.month

# Drop original Date column
original = original.drop(columns=["Date"])


# ==========================================
# ENCODE CATEGORICAL COLUMNS
# ==========================================

categorical_columns = original.select_dtypes(
    include=["object", "str"]
).columns

for column in categorical_columns:

    original[column] = (
        original[column]
        .astype("category")
        .cat.codes
    )


# ==========================================
# LOAD OUTLIER-REMOVED DATASET
# ==========================================

print("Loading outlier-removed dataset...")

outlier_data = pd.read_csv(
    "dataset/weatherAUS_outlier_removed.csv"
)


# ==========================================
# RECOVER DATE AND LOCATION
# ==========================================

data = outlier_data.merge(
    original[
        outlier_data.columns.tolist()
        + ["_Date", "_Location"]
    ],
    on=outlier_data.columns.tolist(),
    how="left",
    validate="one_to_one"
)


# ==========================================
# SORT BY LOCATION AND DATE
# ==========================================

data = data.sort_values(
    by=["_Location", "_Date"]
).reset_index(drop=True)


# ==========================================
# CREATE FOUR WEATHER FEATURES
# ==========================================

print("Creating four LSTM input features...")

data["Temperature"] = (
    data["MinTemp"] + data["MaxTemp"]
) / 2

data["Humidity"] = (
    data["Humidity9am"] + data["Humidity3pm"]
) / 2

data["Pressure"] = (
    data["Pressure9am"] + data["Pressure3pm"]
) / 2

data["WindSpeed"] = (
    data["WindSpeed9am"] + data["WindSpeed3pm"]
) / 2


# ==========================================
# GENERATE CONTINUOUS DATE SEGMENTS
# ==========================================

data["Date_Diff"] = (
    data.groupby("_Location")["_Date"]
    .diff()
    .dt.days
)

data["Segment"] = (
    data["Date_Diff"].gt(1)
    .groupby(data["_Location"])
    .cumsum()
)


# ==========================================
# CREATE 7-DAY SEQUENCES
# ==========================================

print("Generating 7-day sequences...")

X_sequences = []
y_labels = []
metadata = []

for (location, segment_id), group in data.groupby(
    ["_Location", "Segment"]
):

    group = group.sort_values(
        "_Date"
    ).reset_index(drop=True)

    if len(group) < SEQUENCE_LENGTH:
        continue

    for i in range(
        len(group) - SEQUENCE_LENGTH + 1
    ):

        window = group.iloc[
            i:i + SEQUENCE_LENGTH
        ]

        # Seven days with four weather features
        X_sequences.append(
            window[FEATURES].values
        )

        # Target: RainTomorrow of the final input day
        y_labels.append(
            window.iloc[-1]["RainTomorrow"]
        )

        metadata.append({
            "Location": location,
            "Segment_ID": segment_id,
            "Start_Date": window.iloc[0]["_Date"],
            "End_Date": window.iloc[-1]["_Date"],
            "Target": window.iloc[-1]["RainTomorrow"]
        })


# ==========================================
# CONVERT TO NUMPY ARRAYS
# ==========================================

X = np.array(
    X_sequences,
    dtype=np.float32
)

y = np.array(
    y_labels,
    dtype=np.int32
)


# ==========================================
# VALIDATE DATASET
# ==========================================

print("\nValidating LSTM dataset...")

if X.ndim != 3:
    raise ValueError(
        f"Expected 3D input, but received shape: {X.shape}"
    )

if X.shape[1] != 7 or X.shape[2] != 4:
    raise ValueError(
        f"Expected (samples, 7, 4), received: {X.shape}"
    )

if len(X) == 0:
    raise ValueError("No sequences were generated!")


# ==========================================
# SAVE SEQUENCE DATASET
# ==========================================

np.savez_compressed(
    "dataset/lstm_sequences.npz",
    X=X,
    y=y
)


# ==========================================
# SAVE METADATA
# ==========================================

metadata_df = pd.DataFrame(metadata)

metadata_df.to_csv(
    "dataset/lstm_sequence_metadata.csv",
    index=False
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n====================================")
print("LSTM SEQUENCE DATASET SUMMARY")
print("====================================")

print("Sequence Length:", SEQUENCE_LENGTH)

print("Input Features:", FEATURES)

print("X Shape:", X.shape)

print("y Shape:", y.shape)

print("\nTarget Distribution:")

print(
    pd.Series(y)
    .value_counts()
    .sort_index()
)

print(
    "\nLocation Count:",
    metadata_df["Location"].nunique()
)

print("\nDate Recovery Check:")

print("Missing Dates:", data["_Date"].isna().sum())

print("\nSequence dataset saved successfully!")

print("====================================")
