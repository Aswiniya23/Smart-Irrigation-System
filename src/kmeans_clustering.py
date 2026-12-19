import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv("dataset/weatherAUS_outlier_removed.csv")

# Select rainfall and temperature features
X = data[["Rainfall", "Temp3pm"]]

# Create K-means model
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

# Fit and predict clusters
data["Cluster"] = kmeans.fit_predict(X)

# Display cluster counts
print("\nK-MEANS CLUSTER ANALYSIS")
print("------------------------")

print("\nCluster Distribution:")
print(data["Cluster"].value_counts().sort_index())

# Display cluster centers
print("\nCluster Centers:")
print(kmeans.cluster_centers_)

# Visualize clusters
plt.figure(figsize=(10, 6))

plt.scatter(
    data["Rainfall"],
    data["Temp3pm"],
    c=data["Cluster"],
    cmap="viridis",
    alpha=0.5
)

plt.xlabel("Rainfall")
plt.ylabel("Temperature at 3 PM")
plt.title("K-Means Clustering - Rainfall Patterns")
plt.colorbar(label="Cluster")

plt.savefig(
    "results/kmeans_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save clustered dataset
data.to_csv(
    "results/kmeans_clustered_data.csv",
    index=False
)

print("\nK-MEANS CLUSTERING COMPLETED!")