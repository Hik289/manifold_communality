"""Prepare the data sets as .npz files under $QUANTILEADAM_DATA (default ../data relative to this file).

tabular/<name>.npz : X (n, d) float, y (n,), kind in {reg, cls}; numerical features only (categoricals are
                     ordinal-coded only where they are ordered; otherwise dropped), rows with missing values dropped.
images/<name>.npz  : Xtr, ytr, Xte, yte (uint8 images).
"""
import os, sys
import numpy as np

ROOT = os.environ.get('QUANTILEADAM_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
os.makedirs(os.path.join(ROOT, 'tabular'), exist_ok=True)
os.makedirs(os.path.join(ROOT, 'images'), exist_ok=True)

# name -> (openml id, kind)
OPENML = {
    'house_16H': (574, 'reg'),
    'cpu_act': (197, 'reg'),
    'elevators': (216, 'reg'),
    'pol': (201, 'reg'),
    'kin8nm': (189, 'reg'),
    'wine_quality': (287, 'reg'),
    'Ailerons': (296, 'reg'),
    'superconduct': (43174, 'reg'),
    'sulfur': (23515, 'reg'),
    'MiamiHousing2016': (43093, 'reg'),
    'MagicTelescope': (1120, 'cls'),
    'electricity': (151, 'cls'),
    'higgs': (23512, 'cls'),
    'MiniBooNE': (41150, 'cls'),
    'eye_movements': (1044, 'cls'),
    'credit': (31, 'cls'),
}


def save_tab(name, X, y, kind):
    X = np.asarray(X, dtype=np.float64)
    ok = np.isfinite(X).all(1) & (np.isfinite(y) if kind == 'reg' else np.ones(len(y), bool))
    X, y = X[ok], np.asarray(y)[ok]
    keep = X.std(0) > 0
    X = X[:, keep]
    np.savez_compressed(os.path.join(ROOT, 'tabular', name + '.npz'), X=X, y=y, kind=kind)
    print(name, X.shape, kind, flush=True)


def tabular(names):
    from sklearn.datasets import fetch_openml, fetch_california_housing
    cache = os.path.join(ROOT, 'cache')
    for name in names:
        if os.path.exists(os.path.join(ROOT, 'tabular', name + '.npz')):
            print(name, 'exists'); continue
        try:
            if name == 'california':
                d = fetch_california_housing(data_home=cache)
                save_tab(name, d.data, d.target, 'reg'); continue
            did, kind = OPENML[name]
            d = fetch_openml(data_id=did, as_frame=True, data_home=cache, parser='auto')
            df, tgt = d.data, d.target
            num = df.select_dtypes(include=[np.number])
            X = num.to_numpy(dtype=np.float64)
            if kind == 'reg':
                y = np.asarray(tgt, dtype=np.float64)
            else:
                cats, y = np.unique(np.asarray(tgt).astype(str), return_inverse=True)
            save_tab(name, X, y, kind)
        except Exception as e:
            print(name, 'FAILED', repr(e)[:300], flush=True)


def images(names, src):
    import torchvision.datasets as V
    for name in names:
        out = os.path.join(ROOT, 'images', name + '.npz')
        if os.path.exists(out):
            print(name, 'exists'); continue
        cls = {'mnist': V.MNIST, 'fmnist': V.FashionMNIST, 'kmnist': V.KMNIST}[name]
        tr = cls(os.path.join(src, name), train=True, download=False)
        te = cls(os.path.join(src, name), train=False, download=False)
        np.savez_compressed(out, Xtr=tr.data.numpy(), ytr=tr.targets.numpy(), Xte=te.data.numpy(), yte=te.targets.numpy())
        print(name, tr.data.shape, te.data.shape, flush=True)


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'tab':
        tabular(sys.argv[2:] or ['california'] + list(OPENML))
    elif what == 'img':
        images(sys.argv[3:], sys.argv[2])
