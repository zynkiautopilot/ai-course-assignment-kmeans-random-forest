import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# Load dataset
dataset = pd.read_csv('kmeans_data.csv')
print("Dataset shape:", dataset.shape)
print("\nFirst 5 rows:")
print(dataset.head())

# Extract features
X = dataset.iloc[:, :].values

# Find optimal K using Elbow Method
wcss = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)
    print(f"K={k}: WCSS={kmeans.inertia_:.2f}")

# Plot Elbow curve
plt.figure(figsize=(10, 6))
plt.plot(K_range, wcss, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (K)', fontsize=12)
plt.ylabel('WCSS', fontsize=12)
plt.title('Elbow Method for Optimal K', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.xticks(K_range)
plt.axvline(x=5, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Optimal K=5')
plt.legend()
plt.savefig('elbow_method.png', dpi=300, bbox_inches='tight')
print("\n✅ Elbow plot saved")

# Train with optimal K
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X)

print(f"\nModel trained with K={optimal_k}")
print(f"Final WCSS: {kmeans.inertia_:.2f}")

# Visualize clusters
plt.figure(figsize=(14, 8))
colors = ['red', 'blue', 'green', 'cyan', 'magenta']
cluster_names = [
    'Cluster 0: Low Income, Low Spending',
    'Cluster 1: Low Income, High Spending',
    'Cluster 2: Medium Income, Medium Spending',
    'Cluster 3: High Income, Low Spending',
    'Cluster 4: High Income, High Spending'
]

for i in range(optimal_k):
    cluster_data = X[y_kmeans == i]
    plt.scatter(cluster_data[:, 0], cluster_data[:, 1], 
                s=100, c=colors[i], label=cluster_names[i], alpha=0.6, edgecolors='black')

plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
            s=300, c='yellow', marker='*', edgecolors='black', linewidths=2,
            label='Centroids', zorder=10)

plt.xlabel('Annual Income (k$)', fontsize=12)
plt.ylabel('Spending Score (1-100)', fontsize=12)
plt.title('Customer Segmentation using K-Means Clustering (K=5)', fontsize=14, fontweight='bold')
plt.legend(loc='upper left', fontsize=9)
plt.grid(True, alpha=0.3)
plt.savefig('kmeans_clusters.png', dpi=300, bbox_inches='tight')
print("✅ Clusters plot saved")

# Analyze clusters
dataset['Cluster'] = y_kmeans
cluster_analysis = dataset.groupby('Cluster').agg({
    'Annual Income (k$)': ['mean', 'min', 'max', 'std'],
    'Spending Score (1-100)': ['mean', 'min', 'max', 'std']
}).round(2)

print("\n📊 Cluster Analysis:")
print("="*80)
print(cluster_analysis)
print("="*80)

print("\n✅ KMeans clustering completed successfully!")
