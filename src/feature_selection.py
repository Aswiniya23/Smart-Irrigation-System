import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load dataset after outlier removal
data = pd.read_csv("dataset/weatherAUS_outlier_removed.csv")

# Separate input features and target
X = data.drop("RainTomorrow", axis=1)
y = data["RainTomorrow"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Decision Tree model
model = DecisionTreeClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)

# Calculate feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

# Sort features by importance
importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("DECISION TREE FEATURE IMPORTANCE")
print("--------------------------------")
print(importance.to_string(index=False))

# Plot feature importance
plt.figure(figsize=(12, 8))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Weather Features")
plt.title("Decision Tree Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

# Save plot
plt.savefig("results/feature_importance.png")

plt.show()

print("\nFeature selection analysis completed!")
print("Saved: results/feature_importance.png")