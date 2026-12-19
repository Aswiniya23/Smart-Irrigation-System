import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load encoded dataset
data = pd.read_csv("dataset/weatherAUS_encoded.csv")

# Select actual numerical weather columns
numerical_columns = [
    "MinTemp", "MaxTemp", "Rainfall", "Evaporation",
    "Sunshine", "WindGustSpeed", "WindSpeed9am",
    "WindSpeed3pm", "Humidity9am", "Humidity3pm",
    "Pressure9am", "Pressure3pm", "Cloud9am",
    "Cloud3pm", "Temp9am", "Temp3pm"
]

# Create boxplots
plt.figure(figsize=(18, 12))

for i, column in enumerate(numerical_columns, 1):
    plt.subplot(4, 4, i)
    sns.boxplot(y=data[column])
    plt.title(column)

plt.tight_layout()
plt.savefig("results/outlier_boxplots.png")
plt.show()

# Create histograms
data[numerical_columns].hist(
    figsize=(18, 12),
    bins=30
)

plt.tight_layout()
plt.savefig("results/feature_histograms.png")
plt.show()

print("Outlier Analysis Completed!")