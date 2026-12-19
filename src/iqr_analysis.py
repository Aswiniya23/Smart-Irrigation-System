import pandas as pd

data = pd.read_csv("dataset/weatherAUS_encoded.csv")

skewed_columns = [
    "Rainfall",
    "Evaporation",
    "Sunshine",
    "WindGustSpeed",
    "WindSpeed9am",
    "WindSpeed3pm"
]

outlier_indices = set()

for column in skewed_columns:

    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    indices = data.index[
        (data[column] < lower_limit) |
        (data[column] > upper_limit)
    ]

    outlier_indices.update(indices)

print("TOTAL IQR OUTLIER SUMMARY")
print("-------------------------")

print("Original Rows:", len(data))
print("Unique Outlier Rows:", len(outlier_indices))
print("Rows After Potential Removal:", len(data) - len(outlier_indices))