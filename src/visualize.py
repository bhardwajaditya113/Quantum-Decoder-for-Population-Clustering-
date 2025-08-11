import argparse
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.decomposition import PCA
from matplotlib import pyplot as plt
import matplotlib.cm as cm

def pca_scatter(meta_csv, out_png):
    df = pd.read_csv(meta_csv)
    feature_cols = [c for c in df.columns if c in ['SP.POP.TOTL','NY.GDP.PCAP.CD','SP.DYN.LE00.IN','SE.ADT.LITR.ZS']]
    if len(feature_cols) >= 2:
        X = df[feature_cols].fillna(0).values
        pca = PCA(n_components=2)
        proj = pca.fit_transform(X)
        explained = pca.explained_variance_ratio_

        plt.figure(figsize=(8,6))
        scatter = plt.scatter(proj[:,0], proj[:,1], c=df['cluster'], cmap='tab10', s=50, alpha=0.8)
        plt.title(f'PCA of Indicators Colored by Cluster\nExplained Variance: PC1={explained[0]:.2f}, PC2={explained[1]:.2f}')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        cbar = plt.colorbar(scatter, ticks=np.arange(df['cluster'].min(), df['cluster'].max()+1))
        cbar.set_label('Cluster')
        plt.grid(True)
        plt.savefig(out_png, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"Saved PCA scatter plot to {out_png}")
    else:
        print("Not enough feature columns for PCA scatter.")

def choropleth(meta_csv, out_html):
    df = pd.read_csv(meta_csv)
    if 'iso3' not in df.columns:
        print("No iso3 column available; can't make choropleth.")
        return

    # clusters are discrete categories; use discrete colors
    df['cluster'] = df['cluster'].astype(str)
    unique_clusters = sorted(df['cluster'].unique())
    color_scale = px.colors.qualitative.Set3

    fig = px.choropleth(
        df,
        locations="iso3",
        color="cluster",
        hover_name="country",
        hover_data={"cluster": True, "silhouette_embedding": ':.3f'},
        title="Country Clusters (Quantum Kernel)",
        color_discrete_sequence=color_scale,
        category_orders={"cluster": unique_clusters}
    )

    fig.update_layout(
        legend_title_text='Cluster',
        geo=dict(showcoastlines=True, coastlinecolor="RebeccaPurple")
    )

    fig.write_html(out_html)
    print(f"Saved choropleth to {out_html}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="CSV with clustering results")
    parser.add_argument("--out", required=True, help="Output path (HTML & PNG)")
    args = parser.parse_args()

    pca_scatter(args.results, args.out.replace('.html', '.png'))
    choropleth(args.results, args.out)
