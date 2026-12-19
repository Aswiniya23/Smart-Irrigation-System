import pandas as pd

# Load dataset after outlier removal
data = pd.read_csv("dataset/weatherAUS_outlier_removed.csv")

# Select important features from IEEE paper
selected_columns = [
    "RainToday",
    "Rainfall",
    "Sunshine",
    "Humidity9am",
    "Cloud3pm",
    "RainTomorrow"
]

# Create selected feature dataset
selected_data = data[selected_columns]

# Display dataset information
print("SELECTED FEATURES")
print("------------------")
print(selected_columns)

print("\nOriginal Dataset Shape:", data.shape)
print("Selected Dataset Shape:", selected_data.shape)

print("\nSelected Dataset Preview:")
print(selected_data.head())

# Save selected dataset
selected_data.to_csv(
    "dataset/weatherAUS_selected.csv",
    index=False
)

print("\nSelected features dataset saved successfully!")