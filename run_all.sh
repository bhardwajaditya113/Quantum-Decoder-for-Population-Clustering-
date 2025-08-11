#!/bin/bash
set -e
export PYTHONPATH=.

echo "[1/5] Fetching data..."
python -m src.data_fetch

echo "[2/5] Preprocessing data..."
python -m src.preprocess \
    --input data/processed/worldbank_merged.csv \
    --n-qubits 4 \
    --out data/processed/preprocessed_data.csv \
    --meta data/processed/meta.json

echo "[3/5] Computing quantum kernel..."
python -m src.compute_kernel \
    --features data/processed/features_pca.npy \
    --n-qubits 4 \
    --out outputs/kernel.npy

echo "[4/5] Running clustering..."
python -m src.cluster \
    --kernel outputs/kernel.npy \
    --meta data/processed/meta.json \
    --out outputs/clusters.json \
    --n-clusters 5

echo "[5/5] Visualizing results..."
python -m src.visualize \
    --results outputs/clusters.json \
    --out figures/clusters.png

echo "✅ Pipeline complete. Check the 'outputs/' folder for results."
