import pandas as pd

# Load clusters CSV
clusters = pd.read_csv('outputs/clusters.csv')

# Load features and meta
meta = pd.read_csv('data/processed/worldbank_merged.csv')

print("Meta columns:", meta.columns)
print("Clusters columns:", clusters.columns)

# Merge including silhouette_embedding
merged = pd.merge(meta, clusters[['iso2', 'cluster', 'iso3', 'silhouette_embedding']], on='iso2', how='left')

merged.to_csv('outputs/clusters_with_features.csv', index=False)
print("Merged clusters and features saved to outputs/clusters_with_features.csv")
