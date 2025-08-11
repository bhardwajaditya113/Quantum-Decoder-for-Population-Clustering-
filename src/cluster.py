# src/cluster.py
"""
Load kernel, run spectral clustering (precomputed affinity). Save results CSV with labels.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.metrics import silhouette_score
from src.utils import iso2_to_iso3

def main(kernel_file, meta_file, n_clusters, out_file):
    kernel = np.load(kernel_file)
    meta = pd.read_csv(meta_file)
    # ensure sizes match
    n = kernel.shape[0]
    if len(meta) != n:
        # try to align by trimming to kernel size
        meta = meta.iloc[:n].reset_index(drop=True)
    spectral = SpectralClustering(n_clusters=n_clusters, affinity='precomputed', random_state=42)
    labels = spectral.fit_predict(kernel)
    # classical baseline on raw features not kernel
    # here just run kmeans on the order-preserving PCA angles if available
    # (we expect meta + features saved previously; for quick baseline skip)
    meta['cluster'] = labels
    # add ISO3
    meta['iso3'] = meta['iso2'].apply(lambda x: iso2_to_iso3(x) if pd.notnull(x) else None)
    # silhouette: needs feature array -> we compute silhouette using kernel by spectral embedding alt.
    try:
        # use spectral embedding via sklearn's spectral embedding...
        from sklearn.manifold import spectral_embedding
        emb = spectral_embedding(kernel, n_components=min(10, n_clusters+2))
        sil = silhouette_score(emb, labels)
    except Exception:
        sil = None

    meta['silhouette_embedding'] = sil
    meta.to_csv(out_file, index=False)
    print(f"Saved clustering results to {out_file}. silhouette_embedding={sil}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--n-clusters", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    main(args.kernel, args.meta, args.n_clusters, args.out)
