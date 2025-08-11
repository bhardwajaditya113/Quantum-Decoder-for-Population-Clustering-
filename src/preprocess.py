# src/preprocess.py
"""
Read merged CSV and prepare numeric features. Do Standard scaling + PCA to n_qubits components.
Saves numpy array of features and meta CSV (country + iso2)
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

INDICATOR_CODES = ['SP.POP.TOTL','NY.GDP.PCAP.CD','SP.DYN.LE00.IN','SE.ADT.LITR.ZS']

def main(infile, n_qubits, out_features, out_meta):
    df = pd.read_csv(infile)
    # only keep rows with non-null for our indicators (should already be the case)
    df = df.dropna(subset=INDICATOR_CODES).copy()
    meta = df[['iso2','country']].copy()
    X = df[INDICATOR_CODES].values.astype(float)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=n_qubits)
    Xp = pca.fit_transform(Xs)
    # scale to [-pi, pi] for AngleEmbedding
    max_abs = np.max(np.abs(Xp))
    if max_abs == 0:
        X_angles = Xp
    else:
        X_angles = (Xp / max_abs) * np.pi
    np.save(out_features, X_angles)
    meta.to_csv(out_meta, index=False)
    print("Saved features to", out_features, "meta to", out_meta)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--n-qubits", type=int, default=3)
    parser.add_argument("--out", required=True, help="out numpy features file")
    parser.add_argument("--meta", required=True, help="out meta csv")
    args = parser.parse_args()
    main(args.input, args.n_qubits, args.out, args.meta)
