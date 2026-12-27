import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# -----------------------------------------
# 1. LOAD DATASET
# -----------------------------------------

data = pd.read_csv(
    "datasets/human_development_master.csv"
)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# -----------------------------------------
# 2. SELECT FEATURES
# -----------------------------------------

features = [
    "HDI_Value",
    "GDP_Per_Capita",
    "Internet_Users",
    "Electricity_Access",
    "Health_Expenditure",
    "Unemployment",
    "Female_Labour",
    "Population_Growth"
]

X = data[features].copy()

# Convert selected columns to numeric
X = X.apply(pd.to_numeric, errors="coerce")

print("\nMissing values before handling:")
print(X.isnull().sum())


# -----------------------------------------
# 3. HANDLE MISSING VALUES
# -----------------------------------------

imputer = SimpleImputer(strategy="median")

X_imputed = imputer.fit_transform(X)

print("\nMissing values handled using median imputation.")


# -----------------------------------------
# 4. STANDARDIZE DATA
# -----------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_imputed)

print("Feature standardization completed!")


# -----------------------------------------
# 5. ELBOW METHOD
# -----------------------------------------

inertia_values = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    inertia_values.append(model.inertia_)


os.makedirs("mining/outputs", exist_ok=True)

plt.figure(figsize=(9, 6))

plt.plot(
    range(2, 11),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.savefig(
    "mining/outputs/elbow_method.png"
)

plt.close()


# -----------------------------------------
# 6. APPLY K-MEANS CLUSTERING
# -----------------------------------------

# Start with 3 clusters
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

data["Cluster"] = clusters

print("\nK-Means clustering completed!")


# -----------------------------------------
# 7. EVALUATE CLUSTERS
# -----------------------------------------

score = silhouette_score(
    X_scaled,
    clusters
)

print("\nSilhouette Score:", round(score, 4))


# -----------------------------------------
# 8. CLUSTER SUMMARY
# -----------------------------------------

cluster_summary = data.groupby("Cluster")[
    features
].mean()

print("\nCLUSTER SUMMARY")
print(cluster_summary.round(3))


cluster_counts = data["Cluster"].value_counts().sort_index()

print("\nCOUNTRIES IN EACH CLUSTER")
print(cluster_counts)


# -----------------------------------------
# 9. PCA VISUALIZATION
# -----------------------------------------

pca = PCA(n_components=2)

pca_result = pca.fit_transform(X_scaled)

data["PCA1"] = pca_result[:, 0]
data["PCA2"] = pca_result[:, 1]

plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=data,
    x="PCA1",
    y="PCA2",
    hue="Cluster",
    palette="Set2",
    s=70
)

plt.title("K-Means Clustering of Countries")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.savefig(
    "mining/outputs/kmeans_clusters.png"
)

plt.close()


# -----------------------------------------
# 10. SAVE RESULTS
# -----------------------------------------

data.to_csv(
    "mining/outputs/country_clusters.csv",
    index=False
)

cluster_summary.to_csv(
    "mining/outputs/cluster_summary.csv"
)

cluster_counts.to_csv(
    "mining/outputs/cluster_counts.csv"
)


# -----------------------------------------
# 11. DISPLAY FINAL RESULTS
# -----------------------------------------

print("\nOUTPUT FILES GENERATED:")
print("1. elbow_method.png")
print("2. kmeans_clusters.png")
print("3. country_clusters.csv")
print("4. cluster_summary.csv")
print("5. cluster_counts.csv")

print("\nK-MEANS CLUSTERING COMPLETED SUCCESSFULLY!")