"""Two-variable special functions (the special-function benchmark of Liu et al., 2024, KAN), with input ranges
chosen so that every function is finite and nontrivial.  Inputs are mapped linearly to [-1, 1]; targets are
standardized with the training statistics."""
import numpy as np


def _defs():
    from scipy import special as S

    def sph(m, n):
        # real part of the spherical harmonic Y_n^m(theta, phi) (scipy order: m, n, azimuth, polar)
        f = getattr(S, 'sph_harm_y', None)
        if f is not None:                                   # scipy >= 1.15: sph_harm_y(n, m, theta, phi)
            return lambda a, b: np.real(f(n, m, b, a))
        return lambda a, b: np.real(S.sph_harm(m, n, a, b))
    return {
        # name: (function(x, y), x-range, y-range)
        'ellipj':      (lambda x, y: S.ellipj(x, y)[0], (0.0, 3.0), (0.0, 1.0)),
        'ellipkinc':   (lambda x, y: S.ellipkinc(x, y), (0.0, 1.5), (0.0, 0.99)),
        'ellipeinc':   (lambda x, y: S.ellipeinc(x, y), (0.0, 1.5), (0.0, 0.99)),
        'jv':          (lambda x, y: S.jv(x, y), (0.0, 3.0), (0.0, 10.0)),
        'yv':          (lambda x, y: S.yv(x, y), (0.0, 2.0), (0.5, 10.0)),
        'kv':          (lambda x, y: S.kv(x, y), (0.0, 2.0), (0.2, 5.0)),
        'iv':          (lambda x, y: S.iv(x, y), (0.0, 3.0), (0.0, 5.0)),
        'lpmv_m_0':    (lambda x, y: S.lpmv(0, x, y), (0.0, 4.0), (-0.99, 0.99)),
        'lpmv_m_1':    (lambda x, y: S.lpmv(1, x, y), (1.0, 4.0), (-0.99, 0.99)),
        'lpmv_m_2':    (lambda x, y: S.lpmv(2, x, y), (2.0, 5.0), (-0.99, 0.99)),
        'sph_harm_m_0_n_1': (sph(0, 1), (0.0, 2 * np.pi), (0.0, np.pi)),
        'sph_harm_m_1_n_1': (sph(1, 1), (0.0, 2 * np.pi), (0.0, np.pi)),
        'sph_harm_m_0_n_2': (sph(0, 2), (0.0, 2 * np.pi), (0.0, np.pi)),
        'sph_harm_m_1_n_2': (sph(1, 2), (0.0, 2 * np.pi), (0.0, np.pi)),
        'sph_harm_m_2_n_2': (sph(2, 2), (0.0, 2 * np.pi), (0.0, np.pi)),
    }


NAMES = list(_defs().keys())


def load_special(name, n_train=5000, n_val=1000, n_test=5000, seed=0, noise=0.0):
    f, xr, yr = _defs()[name]
    rng = np.random.default_rng(seed)
    n = n_train + n_val + n_test
    Z = rng.uniform(-1, 1, size=(n, 2))
    x = xr[0] + (Z[:, 0] + 1) / 2 * (xr[1] - xr[0])
    y = yr[0] + (Z[:, 1] + 1) / 2 * (yr[1] - yr[0])
    t = f(x, y).astype(np.float64)
    assert np.isfinite(t).all(), name
    t = t + noise * rng.normal(size=n)
    a, b = n_train, n_train + n_val
    mu, sd = t[:a].mean(), t[:a].std() + 1e-12
    t = ((t - mu) / sd).astype(np.float32)[:, None]
    Z = Z.astype(np.float32)
    return dict(Xtr=Z[:a], ytr=t[:a], Xva=Z[a:b], yva=t[a:b], Xte=Z[b:], yte=t[b:], kind='reg')
