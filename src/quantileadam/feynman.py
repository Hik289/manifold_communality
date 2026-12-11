"""A subset of the Feynman equations (Udrescu & Tegmark, 2020) used to benchmark KANs (Liu et al., 2024).
Each entry: (number of variables, sampler of the variables, formula).  Variables are drawn uniformly from the
ranges of the AI Feynman database unless the formula needs another range to stay defined."""
import numpy as np


def U(a, b):
    return lambda rng, n: rng.uniform(a, b, size=n)


EQS = {
    # name: ([samplers], formula of the columns)
    'I.6.20': ([U(1, 3), U(1, 3)], lambda s, th: np.exp(-th ** 2 / (2 * s ** 2)) / np.sqrt(2 * np.pi * s ** 2)),
    'I.6.20b': ([U(1, 3), U(1, 3), U(1, 3)],
                lambda s, th, th1: np.exp(-(th - th1) ** 2 / (2 * s ** 2)) / np.sqrt(2 * np.pi * s ** 2)),
    'I.9.18': ([U(1, 2)] * 2 + [U(3, 4), U(1, 2), U(3, 4), U(1, 2), U(3, 4), U(1, 2)],
               lambda m1, m2, x2, x1, y2, y1, z2, z1: m1 * m2 / ((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)),
    'I.12.11': ([U(1, 5)] * 4 + [U(0, np.pi)], lambda q, ef, b, v, th: q * (ef + b * v * np.sin(th))),
    'I.13.12': ([U(1, 5)] * 2 + [U(1, 5), U(1, 5)], lambda m1, m2, r1, r2: m1 * m2 * (1 / r2 - 1 / r1)),
    'I.15.3x': ([U(5, 10), U(1, 2), U(3, 20), U(1, 2)], lambda x, u, c, t: (x - u * t) / np.sqrt(1 - u ** 2 / c ** 2)),
    'I.16.6': ([U(1, 5), U(1, 5), U(1, 5)], lambda c, v, u: (u + v) / (1 + u * v / c ** 2)),
    'I.18.4': ([U(1, 5)] * 4, lambda m1, m2, r1, r2: (m1 * r1 + m2 * r2) / (m1 + m2)),
    'I.26.2': ([U(0, 1), U(1, 5)], lambda n, th2: np.arcsin(np.clip(n * np.sin(th2), -1, 1))),
    'I.27.6': ([U(1, 5)] * 3, lambda d1, d2, n: 1 / (1 / d1 + n / d2)),
    'I.29.16': ([U(1, 5)] * 4, lambda x1, x2, t1, t2: np.sqrt(x1 ** 2 + x2 ** 2 - 2 * x1 * x2 * np.cos(t1 - t2))),
    'I.30.3': ([U(1, 5), U(1, 5), U(1, 5)],
               lambda i0, n, th: i0 * np.sin(n * th / 2) ** 2 / np.sin(th / 2) ** 2),
    'I.30.5': ([U(1, 2), U(2, 5), U(1, 5)], lambda lam, d, n: np.arcsin(lam / (n * d))),
    'I.37.4': ([U(1, 5)] * 3, lambda i1, i2, d: i1 + i2 + 2 * np.sqrt(i1 * i2) * np.cos(d)),
    'I.40.1': ([U(1, 5)] * 6, lambda n0, m, x, t, g, k: n0 * np.exp(-m * g * x / (k * t))),
    'I.44.4': ([U(1, 5)] * 5, lambda n, k, t, v1, v2: n * k * t * np.log(v2 / v1)),
    'I.50.26': ([U(1, 3)] * 4, lambda x1, w, t, a: x1 * (np.cos(w * t) + a * np.cos(w * t) ** 2)),
    'II.6.15a': ([U(1, 3)] * 6,
                 lambda e, pd, r, x, y, z: pd / (4 * np.pi * e) * 3 * z / r ** 5 * np.sqrt(x ** 2 + y ** 2)),
    'II.11.7': ([U(1, 3)] * 6, lambda n0, pd, ef, th, k, t: n0 * (1 + pd * ef * np.cos(th) / (k * t))),
    'II.35.18': ([U(1, 3)] * 5, lambda n0, k, t, mu, b: n0 / (np.exp(mu * b / (k * t)) + np.exp(-mu * b / (k * t)))),
    'II.36.38': ([U(1, 3)] * 8,
                 lambda mu, b, k, t, a, e, c, m: mu * b / (k * t) + mu * a * m / (e * c ** 2 * k * t)),
    'III.9.52': ([U(1, 3)] * 4 + [U(1, 5), U(1, 5)],
                 lambda pd, ef, t, h, w, w0: pd * ef * t / h * np.sin((w - w0) * t / 2) ** 2 / ((w - w0) * t / 2 + 1e-12) ** 2),
    'III.10.19': ([U(1, 5)] * 4, lambda mu, bx, by, bz: mu * np.sqrt(bx ** 2 + by ** 2 + bz ** 2)),
    'III.17.37': ([U(1, 5)] * 3, lambda b, a, th: b * (1 + a * np.cos(th))),
}


def load_feynman(name, n_train=5000, n_val=1000, n_test=5000, seed=0, noise=0.0):
    samplers, f = EQS[name]
    rng = np.random.default_rng(seed)
    n = n_train + n_val + n_test
    cols = [s(rng, n) for s in samplers]
    y = f(*cols)
    X = np.stack(cols, 1)
    ok = np.isfinite(y)
    X, y = X[ok], y[ok]
    # inputs to [-1, 1] by their sampling range (the KAN convention); output standardized on the training split
    lo, hi = X.min(0), X.max(0)
    X = 2 * (X - lo) / (hi - lo) - 1
    a, b = n_train, n_train + n_val
    mu, sd = y[:a].mean(), y[:a].std() + 1e-12
    y = (y - mu) / sd + noise * rng.normal(size=len(y))
    X = X.astype(np.float32); y = y.astype(np.float32)[:, None]
    return dict(Xtr=X[:a], ytr=y[:a], Xva=X[a:b], yva=y[a:b], Xte=X[b:], yte=y[b:], kind='reg')
