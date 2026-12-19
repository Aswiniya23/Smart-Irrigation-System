import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv("dataset/weatherAUS_outlier_removed.csv")

# Select numerical weather features
features = [
    "MinTemp",
    "MaxTemp",
    "Rainfall",
    "Evaporation",
    "Sunshine",
    "WindGustSpeed",
    "WindSpeed9am",
    "WindSpeed3pm",
    "Humidity9am",
    "Humidity3pm",
    "Pressure9am",
    "Pressure3pm",
    "Cloud9am",
    "Cloud3pm",
    "Temp9am",
    "Temp3pm"
]

X = data[features]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA with two components
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# Calculate explained variance
variance = pca.explained_variance_ratio_

print("\nPCA ANALYSIS")
print("------------------------")

print("\nExplained Variance Ratio:")
print(variance)

print("\nIndividual Variance:")
print(f"PC1: {variance[0] * 100:.2f}%")
print(f"PC2: {variance[1] * 100:.2f}%")

print(
    f"\nTotal Explained Variance: "
    f"{sum(variance) * 100:.2f}%"
)

# Apply K-means on PCA components
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_pca)

# Create PCA result dataframe
pca_data = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "Cluster": clusters
})

# Visualize PCA clusters
plt.figure(figsize=(10, 6))

plt.scatter(
    pca_data["PC1"],
    pca_data["PC2"],
    c=pca_data["Cluster"],
    cmap="viridis",
    alpha=0.5
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - Regional Weather Pattern Clusters")
plt.colorbar(label="Cluster")

plt.savefig(
    "results/pca_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save PCA results
pca_data.to_csv(
    "results/pca_results.csv",
    index=False
)

print("\nPCA ANALYSIS COMPLETED!")
print("Results saved successfully!")