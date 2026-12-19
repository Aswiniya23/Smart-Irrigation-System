import pandas as pd

# Load processed dataset
data = pd.read_csv("dataset/weatherAUS_processed.csv")

# Identify categorical columns
categorical_columns = data.select_dtypes(include=["object"]).columns

print("Categorical Columns:")
print(categorical_columns.tolist())

# Convert categorical values into numerical values
for column in categorical_columns:
    data[column] = data[column].astype("category").cat.codes

print("\nEncoding Completed Successfully!")

print("\nUpdated Dataset:")
print(data.head())

print("\nUpdated Data Types:")
print(data.dtypes)

# Save encoded dataset
data.to_csv("dataset/weatherAUS_encoded.csv", index=False)

print("\nEncoded dataset saved successfully!")