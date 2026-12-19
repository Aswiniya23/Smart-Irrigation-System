import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load candidate dataset after outlier removal
data = pd.read_csv("dataset/weatherAUS_outlier_removed.csv")

# Calculate correlation matrix
correlation_matrix = data.corr()

# Display correlation with target variable
print("CORRELATION WITH RAIN TOMORROW")
print("--------------------------------")

target_correlation = correlation_matrix["RainTomorrow"].sort_values(
    ascending=False
)

print(target_correlation)

# Plot correlation heatmap
plt.figure(figsize=(18, 14))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Weather Features Correlation Heatmap")
plt.tight_layout()

# Save heatmap
plt.savefig("results/correlation_heatmap.png")

plt.show()

print("\nCorrelation analysis completed!")
print("Heatmap saved: results/correlation_heatmap.png")