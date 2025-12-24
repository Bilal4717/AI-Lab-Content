import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ==========================================
# 1. Prepare Data for Clustering
# ==========================================
# Load training data
df = pd.read_csv('fire_risk_train.csv')

# Clustering is UNSUPERVISED: We drop labels and noise
features = ['temperature_C', 'humidity_percent', 'wind_speed_kmph', 
            'air_quality_index', 'vegetation_index', 'emergency_response_time_min']
X = df[features]

# SCALE THE DATA: K-Means relies on Euclidean Distance. 
# Without scaling, a feature like Humidity (0-100) would outweigh Vegetation Index (0-1).
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 2. Finding Optimal K: The Elbow Method
# ==========================================
inertia = []
K_range = range(1, 11)

for k in K_range:
    # Initialize KMeans with 'k' clusters
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    # inertia_ is the sum of squared distances of samples to their closest cluster center
    inertia.append(kmeans.inertia_)

# Plotting the Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(K_range, inertia, marker='o', linestyle='--')
plt.title('Elbow Method to Find Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia (Within-Cluster Sum of Squares)')
plt.grid(True)
plt.savefig('kmeans_elbow.png')

# ==========================================
# 3. Running Final K-Means
# ==========================================
# Let's assume K=3 is the "elbow" point (common for risk levels: Low, Med, High)
optimal_k = 3
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['cluster_id'] = kmeans_final.fit_predict(X_scaled)

# ==========================================
# 4. Visualization (Using PCA)
# ==========================================
# Since we have 6 features, we use PCA to reduce them to 2 dimensions for plotting.
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df['cluster_id'], palette='Set1', s=80)
plt.title(f'Visualizing Fire Risk Clusters (K={optimal_k})')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.savefig('cluster_visualization.png')

# ==========================================
# 5. Explaining the Logic (Output)
# ==========================================
print("\n--- Cluster Analysis (Average Values per Cluster) ---")
print(df.groupby('cluster_id')[features].mean())