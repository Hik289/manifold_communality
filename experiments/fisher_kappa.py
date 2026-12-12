"""Condition numbers of the Jacobi-normalized Fisher matrix of bin membership in three coordinate systems,
at equal masses, as functions of K.

    python experiments/fisher_kappa.py [out.json]   # default results/controlled/fisher_kappa.json"""
import json
import os
import sys
import numpy as np
from scipy import stats


def jacobi_kappa(A, null_dim=0):
    d = np.sqrt(np.diag(A))
    N = A / d[:, None] / d[None, :]
    w = np.sort(np.linalg.eigvalsh(N))
    w = w[null_dim:]
    return float(w[-1] / w[0])


def fisher_t(law, t):
    u = law.cdf(t)
    m = np.diff(np.concatenate([[0.0], u, [1.0]]))
    K = len(t)
    B = np.zeros((K + 1, K))
    for j in range(K):
        B[j, j] = 1.0
        B[j + 1, j] = -1.0
    P = np.diag(law.pdf(t))
    return P @ B.T @ np.diag(1 / m) @ B @ P, m


def kappas(law, K):
    t = law.ppf(np.arange(1, K + 1) / (K + 1))                       # equal masses
    It, m = fisher_t(law, t)
    k_raw = jacobi_kappa(It)
    J = np.zeros((K, K))
    J[:, 0] = 1.0
    gaps = np.diff(t)
    for i in range(1, K):
        J[i:, i] = gaps[i - 1]
    k_lg = jacobi_kappa(J.T @ It @ J)
    I = np.diag(m) - np.outer(m, m)
    k_q = jacobi_kappa(I, null_dim=1)
    return k_raw, k_lg, k_q


if __name__ == '__main__':
    laws = {'uniform': stats.uniform(), 'normal': stats.norm(), 'cauchy': stats.cauchy()}
    Ks = [2, 4, 8, 16, 32, 64, 128]
    res = {}
    for name, law in laws.items():
        for K in Ks:
            kr, kl, kq = kappas(law, K)
            res[f'{name}|{K}'] = dict(raw=kr, loggap=kl, quantile=kq, cot2=1 / np.tan(np.pi / (2 * K + 2)) ** 2)
            print(f'{name:8s} K={K:4d}  raw {kr:10.2f} (cot^2 {res[f"{name}|{K}"]["cot2"]:10.2f})  log-gap {kl:12.2f}  quantile {kq:.4f}')
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join('results', 'controlled', 'fisher_kappa.json')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
