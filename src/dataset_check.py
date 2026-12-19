import pandas as pd

# Load WeatherAUS dataset
data = pd.read_csv("dataset/weatherAUS.csv")

# Display dataset information
print("Dataset Loaded Successfully!")
print("\nDataset Shape:")
print(data.shape)

print("\nFirst 5 Rows:")
print(data.head())

print("\nColumn Names:")
print(data.columns.tolist())