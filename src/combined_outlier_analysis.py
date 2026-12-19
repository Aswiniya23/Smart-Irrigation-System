import pandas as pd

data = pd.read_csv("dataset/weatherAUS_encoded.csv")

# IQR features
iqr_columns = [
    "Rainfall",
    "Evaporation",
    "Sunshine",
    "WindGustSpeed",
    "WindSpeed9am",
    "WindSpeed3pm"
]

# Extreme value features
extreme_columns = [
    "MinTemp",
    "MaxTemp",
    "Humidity9am",
    "Humidity3pm",
    "Pressure9am",
    "Pressure3pm",
    "Temp9am",
    "Temp3pm"
]

iqr_indices = set()
extreme_indices = set()

# IQR detection
for column in iqr_columns:
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    indices = data.index[
        (data[column] < lower) |
        (data[column] > upper)
    ]

    iqr_indices.update(indices)

# Extreme value detection
for column in extreme_columns:
    mean = data[column].mean()
    std = data[column].std()

    lower = mean - 3 * std
    upper = mean + 3 * std

    indices = data.index[
        (data[column] < lower) |
        (data[column] > upper)
    ]

    extreme_indices.update(indices)

# Combined analysis
combined_indices = iqr_indices.union(extreme_indices)

print("COMBINED OUTLIER SUMMARY")
print("------------------------")
print("Original Rows:", len(data))
print("IQR Outlier Rows:", len(iqr_indices))
print("Extreme Value Rows:", len(extreme_indices))
print("Combined Unique Outlier Rows:", len(combined_indices))
print("Rows After Potential Removal:", len(data) - len(combined_indices))


# Check target distribution before and after potential removal

remaining_data = data.drop(index=list(combined_indices))

print("\nTARGET DISTRIBUTION BEFORE OUTLIER REMOVAL")
print(data["RainTomorrow"].value_counts())

print("\nTARGET DISTRIBUTION AFTER POTENTIAL REMOVAL")
print(remaining_data["RainTomorrow"].value_counts())

print("\nTARGET PERCENTAGE BEFORE")
print(data["RainTomorrow"].value_counts(normalize=True) * 100)

print("\nTARGET PERCENTAGE AFTER")
print(remaining_data["RainTomorrow"].value_counts(normalize=True) * 100)

print("\nFEATURE-WISE OUTLIER TARGET ANALYSIS")
print("-----------------------------------")

all_columns = iqr_columns + extreme_columns

for column in all_columns:

    if column in iqr_columns:
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

    else:
        mean = data[column].mean()
        std = data[column].std()

        lower = mean - 3 * std
        upper = mean + 3 * std

    outlier_data = data[
        (data[column] < lower) |
        (data[column] > upper)
    ]

    print(f"\nFeature: {column}")
    print("Outlier Rows:", len(outlier_data))
    print("RainTomorrow Distribution:")
    print(outlier_data["RainTomorrow"].value_counts())


    # Create separate dataset after potential outlier removal

cleaned_data = data.drop(
    index=list(combined_indices)
).copy()

# Save candidate dataset
cleaned_data.to_csv(
    "dataset/weatherAUS_outlier_removed.csv",
    index=False
)

print("\nOUTLIER REMOVAL COMPLETED")
print("Original Dataset:", data.shape)
print("New Dataset:", cleaned_data.shape)
print("Saved: dataset/weatherAUS_outlier_removed.csv")