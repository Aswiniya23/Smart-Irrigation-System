import pandas as pd

# Load encoded dataset
data = pd.read_csv("dataset/weatherAUS_encoded.csv")

# Select weather numerical columns
numerical_columns = [
    "MinTemp", "MaxTemp", "Rainfall", "Evaporation",
    "Sunshine", "WindGustSpeed", "WindSpeed9am",
    "WindSpeed3pm", "Humidity9am", "Humidity3pm",
    "Pressure9am", "Pressure3pm", "Cloud9am",
    "Cloud3pm", "Temp9am", "Temp3pm"
]

# Calculate skewness
skewness_values = data[numerical_columns].skew()

print("SKEWNESS ANALYSIS")
print("-----------------")
print(skewness_values.round(3))