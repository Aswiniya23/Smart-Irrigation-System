import pandas as pd

# Load dataset
data = pd.read_csv("dataset/weatherAUS.csv")

print("DATASET INFORMATION")
print("-------------------")

# Dataset structure
print("\nDataset Info:")
data.info()

# Missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Total missing values
print("\nTotal Missing Values:")
print(data.isnull().sum().sum())

# Duplicate records
print("\nDuplicate Records:")
print(data.duplicated().sum())

# Target distribution
print("\nRainTomorrow Distribution:")
print(data["RainTomorrow"].value_counts())