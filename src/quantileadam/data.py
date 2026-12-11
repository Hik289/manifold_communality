"""Data sets: synthetic function fitting, tabular regression/classification, small images."""
import math, os
import numpy as np
import torch

DATA_ROOT = os.environ.get('QUANTILEADAM_DATA', os.path.join(os.path.dirname(__file__), '..', '..', 'data'))


# ---------------------------------------------------------------------------- synthetic functions
def _sample_x(n, d, dist, rng):
    if dist == 'unif':
        return rng.uniform(-1, 1, size=(n, d))
    if dist == 'gauss':
        return rng.normal(0, 0.5, size=(n, d))
    if dist == 'lognormal':                     # skewed, heavy right tail
        return np.exp(rng.normal(0, 0.75, size=(n, d))) - 1.0
    if dist == 'beta':                          # mass piled near the ends
        return 2 * rng.beta(0.5, 0.5, size=(n, d)) - 1
    if dist == 'student':                       # heavy two-sided tails
        return 0.3 * rng.standard_t(2.5, size=(n, d))
    raise ValueError(dist)


_BUMP_T = np.array([.10, .13, .15, .23, .25, .40, .44, .65, .76, .78, .81])
_BUMP_H = np.array([4, 5, 3, 4, 5, 4.2, 2.1, 4.3, 3.1, 5.1, 4.2])
_BUMP_W = np.array([.005, .005, .006, .01, .01, .03, .01, .01, .005, .008, .005])
_BLOCK_H = np.array([4, -5, 3, -4, 5, -4.2, 2.1, 4.3, -3.1, 2.1, -4.2])


def _dj(name, x):
    """Donoho-Johnstone (1994) test functions on [0, 1], evaluated at u = (x + 1) / 2 clipped to [0, 1]."""
    u = np.clip((x + 1) / 2, 0, 1)
    if name == 'doppler':
        e = 0.05
        return np.sqrt(u * (1 - u)) * np.sin(2 * np.pi * (1 + e) / (u + e))
    if name == 'heavisine':
        return 4 * np.sin(4 * np.pi * u) - np.sign(u - 0.3) - np.sign(0.72 - u)
    if name == 'bumps':
        z = (u[:, None] - _BUMP_T[None, :]) / _BUMP_W[None, :]
        return (_BUMP_H[None, :] * (1 + np.abs(z)) ** -4).sum(1)
    if name == 'blocks':
        return (_BLOCK_H[None, :] * (1 + np.sign(u[:, None] - _BUMP_T[None, :])) / 2).sum(1)
    raise ValueError(name)


def _fn(name):
    from scipy import special
    if name in ('doppler', 'heavisine', 'bumps', 'blocks'):
        return 1, lambda x: _dj(name, x[:, 0])
    F = {
        'bessel': (1, lambda x: special.j0(20 * x[:, 0])),
        'kink': (1, lambda x: np.abs(x[:, 0] - 0.3) ** 0.5 + 0.5 * np.tanh(12 * (x[:, 0] + 0.4))),
        'expsin': (2, lambda x: np.exp(np.sin(np.pi * x[:, 0]) + x[:, 1] ** 2)),
        'xy': (2, lambda x: x[:, 0] * x[:, 1]),
        'multi4': (4, lambda x: np.exp(0.5 * (np.sin(np.pi * (x[:, 0] ** 2 + x[:, 1] ** 2)) +
                                              np.sin(np.pi * (x[:, 2] ** 2 + x[:, 3] ** 2))))),
        'step2': (2, lambda x: np.tanh(15 * (x[:, 0] - 0.25)) * np.exp(-x[:, 1] ** 2) + 0.5 * np.sin(4 * x[:, 1])),
        'gauss_bump': (2, lambda x: np.exp(-((x[:, 0] - 0.5) ** 2 + (x[:, 1] + 0.3) ** 2) / 0.02)),
    }
    return F[name]


def load_fn(name, dist='unif', n_train=3000, n_val=1000, n_test=3000, seed=0, noise=0.0):
    d, f = _fn(name)
    rng = np.random.default_rng(seed)
    X = _sample_x(n_train + n_val + n_test, d, dist, rng)
    y0 = f(X)
    # noise is relative to the standard deviation of the clean target; the test split stays clean, so the
    # test RMSE measures the distance to the true function
    y = y0 + noise * y0.std() * rng.normal(size=X.shape[0])
    a, b = n_train, n_train + n_val
    y[b:] = y0[b:]
    X = X.astype(np.float32); y = y.astype(np.float32)[:, None]
    return dict(Xtr=X[:a], ytr=y[:a], Xva=X[a:b], yva=y[a:b], Xte=X[b:], yte=y[b:], kind='reg')


# ---------------------------------------------------------------------------- tabular
def _split(X, y, seed=0, frac=(0.64, 0.16, 0.20)):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    a = int(frac[0] * len(X)); b = a + int(frac[1] * len(X))
    return idx[:a], idx[a:b], idx[b:]


def load_tabular(name, seed=0, prep='standard'):
    path = os.path.join(DATA_ROOT, 'tabular', name + '.npz')
    z = np.load(path, allow_pickle=True)
    X, y, kind = z['X'].astype(np.float64), z['y'], str(z['kind'])
    tr, va, te = _split(X, y, seed)
    if prep == 'standard':                      # z-scores from the training split
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        X = (X - mu) / sd
    elif prep == 'quantile':                    # Gaussianized by the training ranks
        from sklearn.preprocessing import QuantileTransformer
        qt = QuantileTransformer(output_distribution='normal', n_quantiles=1000, random_state=0).fit(X[tr])
        X = qt.transform(X)
    elif prep == 'minmax':
        lo, hi = X[tr].min(0), X[tr].max(0)
        X = 2 * (X - lo) / (hi - lo + 1e-12) - 1
    X = X.astype(np.float32)
    if kind == 'reg':
        y = y.astype(np.float64)
        my, sy = y[tr].mean(), y[tr].std() + 1e-12
        y = ((y - my) / sy).astype(np.float32)[:, None]
    else:
        y = y.astype(np.int64)
    return dict(Xtr=X[tr], ytr=y[tr], Xva=X[va], yva=y[va], Xte=X[te], yte=y[te], kind=kind,
                n_classes=int(y.max()) + 1 if kind == 'cls' else None)


# ---------------------------------------------------------------------------- images
def load_image(name, n_val=5000, flatten=True, seed=0):
    z = np.load(os.path.join(DATA_ROOT, 'images', name + '.npz'))
    Xtr, ytr, Xte, yte = z['Xtr'], z['ytr'], z['Xte'], z['yte']
    Xtr = Xtr.reshape(len(Xtr), -1).astype(np.float32) / (255.0 if Xtr.max() > 1.5 else 1.0)
    Xte = Xte.reshape(len(Xte), -1).astype(np.float32) / (255.0 if Xte.max() > 1.5 else 1.0)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xtr))
    va, tr = idx[:n_val], idx[n_val:]
    return dict(Xtr=Xtr[tr], ytr=ytr[tr].astype(np.int64), Xva=Xtr[va], yva=ytr[va].astype(np.int64),
                Xte=Xte, yte=yte.astype(np.int64), kind='cls', n_classes=int(ytr.max()) + 1)


def load(task, seed=0, **kw):
    kind, name = task.split(':', 1)
    if kind == 'fn':
        nm, dist = (name.split('@') + ['unif'])[:2]
        return load_fn(nm, dist, seed=seed, **kw)
    if kind == 'tab':
        nm, prep = (name.split('@') + ['standard'])[:2]
        return load_tabular(nm, seed=seed, prep=prep)
    if kind == 'img':
        return load_image(name, seed=seed)
    if kind == 'spec':
        from .special import load_special
        return load_special(name, seed=seed, **kw)
    if kind == 'feyn':
        from .feynman import load_feynman
        return load_feynman(name, seed=seed, **kw)
    raise ValueError(task)
