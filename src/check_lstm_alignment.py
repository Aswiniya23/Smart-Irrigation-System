import pandas as pd

# Load original dataset
original = pd.read_csv("dataset/weatherAUS.csv")

# Convert Date
original["Date"] = pd.to_datetime(original["Date"])

# Apply paper preprocessing
original = original.dropna().copy()

# Preserve Date and Location
original["_Date"] = original["Date"]
original["_Location"] = original["Location"]

# Extract Month
original["Month"] = original["Date"].dt.month

# Remove original Date column
original = original.drop(columns=["Date"])

# Encode categorical columns
categorical_columns = original.select_dtypes(
    include=["object"]
).columns

for column in categorical_columns:
    original[column] = original[column].astype("category").cat.codes

# Load outlier-removed dataset
outlier_data = pd.read_csv(
    "dataset/weatherAUS_outlier_removed.csv"
)

# Use all existing columns for matching
match_columns = outlier_data.columns.tolist()

# Check duplicate records before matching
print("Original duplicate records:",
      original.duplicated(subset=match_columns).sum())

# Match outlier-removed rows with original records
aligned = outlier_data.merge(
    original[match_columns + ["_Date", "_Location"]],
    on=match_columns,
    how="left",
    validate="one_to_one"
)

# Results
print("\nALIGNMENT CHECK")
print("--------------------------")

print("Outlier dataset rows:", len(outlier_data))
print("Matched records:", aligned["_Date"].notna().sum())
print("Unmatched records:", aligned["_Date"].isna().sum())

print("\nDate column available:",
      aligned["_Date"].notna().all())

print("Location column available:",
      aligned["_Location"].notna().all())

print("\nLSTM ALIGNMENT CHECK COMPLETED!")