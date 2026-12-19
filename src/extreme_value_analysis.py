import pandas as pd

# Load encoded dataset
data = pd.read_csv("dataset/weatherAUS_encoded.csv")

# Approximately normal numerical features
normal_columns = [
    "MinTemp",
    "MaxTemp",
    "Humidity9am",
    "Humidity3pm",
    "Pressure9am",
    "Pressure3pm",
    "Temp9am",
    "Temp3pm"
]

print("EXTREME VALUE ANALYSIS")
print("----------------------")

total_outlier_indices = set()

for column in normal_columns:

    mean = data[column].mean()
    std = data[column].std()

    lower_limit = mean - (3 * std)
    upper_limit = mean + (3 * std)

    outliers = data[
        (data[column] < lower_limit) |
        (data[column] > upper_limit)
    ]

    total_outlier_indices.update(outliers.index)

    print(f"\nFeature: {column}")
    print(f"Mean: {mean:.2f}")
    print(f"Standard Deviation: {std:.2f}")
    print(f"Lower Limit: {lower_limit:.2f}")
    print(f"Upper Limit: {upper_limit:.2f}")
    print(f"Outlier Count: {len(outliers)}")

print("\nTOTAL EXTREME VALUE SUMMARY")
print("---------------------------")
print("Original Rows:", len(data))
print("Unique Extreme Value Rows:", len(total_outlier_indices))