# src/compute_kernel.py
"""
Compute quantum kernel matrix using PennyLane AngleEmbedding fidelity.
Saves kernel as .npy

Usage:
python src/compute_kernel.py --features data/processed/features_pca.npy --n-qubits 4 --out outputs/kernel.npy --subset 300
"""
import argparse
import numpy as np
from tqdm import tqdm
import pennylane as qml

def compute_states(X_angles, n_qubits):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def state_prep(features):
        qml.templates.AngleEmbedding(features, wires=range(n_qubits))
        return qml.state()

    states = []
    for i in tqdm(range(len(X_angles)), desc="preparing states"):
        sv = state_prep(X_angles[i])
        states.append(np.array(sv))
    return np.array(states)

def fidelity(a, b):
    return np.abs(np.vdot(a, b))**2

def compute_kernel(states, subset=None):
    n = len(states)
    kernel = np.zeros((n, n))
    rng = np.random.default_rng(0)
    idx = np.arange(n)
    if subset and subset < n:
        idx = rng.choice(n, subset, replace=False)
    for i in tqdm(idx, desc="building kernel"):
        for j in range(i, n):
            k = fidelity(states[i], states[j])
            kernel[i,j] = k
            kernel[j,i] = k
    return kernel

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--n-qubits", type=int, default=3)
    parser.add_argument("--out", required=True)
    parser.add_argument("--subset", type=int, default=None)  # compute kernel only on subset (first subset entries)
    args = parser.parse_args()

    X = np.load(args.features)  # shape (n, n_qubits)
    n_qubits = args.n_qubits
    if X.shape[1] != n_qubits:
        print("Warning: features dim != n_qubits. Using features shape for n_qubits.")
        n_qubits = X.shape[1]

    states = compute_states(X, n_qubits)
    kernel = compute_kernel(states, subset=args.subset)
    # if subset used, kernel will be partial - this script assumes full kernel; for subset set subset=None
    np.save(args.out, kernel)
    print("Saved kernel to", args.out)
