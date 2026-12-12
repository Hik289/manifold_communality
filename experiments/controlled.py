"""Theory-validation experiments (cheap, CPU): multi-quantile tracking with the pinball loss under different laws
(equivariance, separation), cutpoint fitting without covariates (Fisher conditioning).

All methods use Adam (beta=(0.9, 0.999), eps=1e-8) on their own coordinates:
  raw       thresholds t, sorted after each step
  width     (t_1, log gaps) (Jupp's free-knot chart)
  quantile  centred log-masses s = clr(m), m = masses under the chart F (here the exact CDF of the law)
"""
import json, math, os, sys, time
import numpy as np
from scipy import stats

LAWS = {
    'uniform': stats.uniform(loc=-1, scale=2),
    'normal': stats.norm(),
    'normal_0.01': stats.norm(scale=0.01),
    'normal_100': stats.norm(scale=100.0),
    'lognormal': stats.lognorm(s=1.0),
    'student3': stats.t(df=3),
    'pareto': stats.pareto(b=1.5),
    'cauchy': stats.cauchy(),
}


class Adam:
    def __init__(self, n, b1=0.9, b2=0.999, eps=1e-8):
        self.m = np.zeros(n); self.v = np.zeros(n); self.k = 0
        self.b1, self.b2, self.eps = b1, b2, eps

    def __call__(self, g):
        self.k += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.k)
        vh = self.v / (1 - self.b2 ** self.k)
        return mh / (np.sqrt(vh) + self.eps)


def masses(law, t):
    u = law.cdf(t)
    up = law.sf(t)
    m = np.concatenate([[u[0]], np.diff(u), [up[-1]]])
    return np.maximum(m, 1e-300), u


def from_logmass(law, s):
    m = np.exp(s - s.max()); m /= m.sum()
    u = np.cumsum(m)[:-1]
    up = np.cumsum(m[::-1])[::-1][1:]
    # accurate in both tails
    return np.where(u < 0.5, law.ppf(np.clip(u, 1e-300, 1)), law.isf(np.clip(up, 1e-300, 1)))


def quantile_grad(law, t, g):
    m, u = masses(law, t)
    h = g / np.maximum(law.pdf(t), 1e-300)
    H = np.concatenate([np.cumsum(h[::-1])[::-1], [0.0]])
    return m * (H - (m * H).sum()), m


def track(law_name, method, lr, steps, levels, init_levels, batch=64, rng=None, record_every=1):
    """Track the quantiles `levels` of a law with the pinball loss from thresholds at `init_levels`.
    Returns the max level error max_j |F(t_j) - u*_j| after each step."""
    law = LAWS[law_name]
    rng = np.random.default_rng(0) if rng is None else rng
    t = law.ppf(np.asarray(init_levels, float))
    K = len(t)
    if method == 'quantile':
        opt = Adam(K + 1)
        m, _ = masses(law, t)
        s = np.log(m); s -= s.mean()
    elif method == 'width':
        opt = Adam(K)
    else:
        opt = Adam(K)
    errs = []
    for k in range(steps):
        x = law.ppf(rng.uniform(size=batch))                      # the same uniform stream for every law
        g = (x[:, None] <= t[None, :]).mean(0) - levels           # pinball gradient
        if method == 'raw':
            t = np.sort(t - lr * opt(g))
        elif method == 'width':
            lg = np.log(np.maximum(np.diff(t), 1e-300))
            cs = np.cumsum(g[::-1])[::-1]
            gz = np.concatenate([[cs[0]], np.exp(lg) * cs[1:]])
            z = np.concatenate([[t[0]], lg]) - lr * opt(gz)
            t = z[0] + np.concatenate([[0.0], np.cumsum(np.exp(z[1:]))])
        else:
            gs, m = quantile_grad(law, t, g)
            s = np.log(m); s -= s.mean()
            s = s - lr * opt(gs)
            t = from_logmass(law, s)
        if k % record_every == 0:
            errs.append(float(np.max(np.abs(law.cdf(t) - levels))))
    return np.array(errs)


def exp_equivariance(out, steps=3000, lrs=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)):
    """Same initial levels for every law; record level error curves for every method and step size."""
    K = 9
    levels = np.arange(1, K + 1) / (K + 1)
    init = 0.45 + 0.1 * np.arange(K) / (K - 1)                      # thresholds bunched around the median
    res = {}
    for law in LAWS:
        for method in ['raw', 'width', 'quantile']:
            for lr in lrs:
                e = track(law, method, lr, steps, levels, init, rng=np.random.default_rng(1), record_every=10)
                res[f'{law}|{method}|{lr}'] = e.tolist()
                print(law, method, lr, 'final err %.4f  min %.4f' % (e[-1], e.min()), flush=True)
    json.dump(res, open(out, 'w'))


def exp_tail(out, deltas=(1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4), lr=3e-2, steps=20000):
    """One threshold (K=1) tracking the level 1 - delta of a Pareto(1.5) law from the median: steps until the
    level error falls below delta/2 (exact gradients F(t) - u*, so only the geometry matters)."""
    law = LAWS['pareto']
    res = {}
    for method in ['raw', 'width', 'quantile']:
        for d in deltas:
            u_star = 1 - d
            t = law.ppf(np.array([0.5]))
            opt = Adam(2 if method == 'quantile' else 1)
            hit = None
            for k in range(steps):
                g = law.cdf(t) - u_star
                if method in ('raw', 'width'):
                    if method == 'raw':
                        t = t - lr * opt(g)
                    else:                                           # K = 1: log-gap chart is the raw chart
                        t = t - lr * opt(g)
                else:
                    gs, m = quantile_grad(law, t, g)
                    s = np.log(m); s -= s.mean()
                    t = from_logmass(law, s - lr * opt(gs))
                if abs(law.sf(t[0]) - d) < d / 2:
                    hit = k + 1
                    break
            res[f'{method}|{d}'] = hit
            print(method, d, hit, flush=True)
    json.dump(res, open(out, 'w'))


if __name__ == '__main__':
    os.makedirs(sys.argv[2], exist_ok=True)
    if sys.argv[1] == 'equiv':
        exp_equivariance(os.path.join(sys.argv[2], 'equiv.json'))
    elif sys.argv[1] == 'tail':
        exp_tail(os.path.join(sys.argv[2], 'tail.json'))


def cutpoint_run(law_name, method, lr, K, c, steps=3000, batch=64, record_every=10, rng_seed=1):
    """Ordinal cutpoints without covariates: minimize E[-log m_J(t)], J ~ c, under the latent law.
    The loss depends on t only through the masses, so the method in quantile coordinates is exactly
    equivariant under increasing maps of the latent variable."""
    law = LAWS[law_name]
    rng = np.random.default_rng(rng_seed)
    t = law.ppf(np.arange(1, K + 1) / (K + 1))                     # equal masses
    opt = Adam(K + 1 if method == 'quantile' else K)
    kls = []
    for k in range(steps):
        J = rng.choice(K + 1, size=batch, p=c)
        cnt = np.bincount(J, minlength=K + 1) / batch
        m, u = masses(law, t)
        p = np.maximum(law.pdf(t), 1e-300)
        # d/dt_j of -sum_i cnt_i log m_i : m_{j-1} grows and m_j shrinks with t_j
        g = -(cnt[:-1] / m[:-1] - cnt[1:] / m[1:]) * p
        if method == 'raw':
            t = np.sort(t - lr * opt(g))
        elif method == 'width':
            lg = np.log(np.maximum(np.diff(t), 1e-300))
            cs = np.cumsum(g[::-1])[::-1]
            gz = np.concatenate([[cs[0]], np.exp(lg) * cs[1:]])
            z = np.concatenate([[t[0]], lg]) - lr * opt(gz)
            t = z[0] + np.concatenate([[0.0], np.cumsum(np.exp(z[1:]))])
        else:
            gs, m = quantile_grad(law, t, g)
            s = np.log(m); s -= s.mean()
            t = from_logmass(law, s - lr * opt(gs))
        if k % record_every == 0 or k == steps - 1:
            m, _ = masses(law, t)
            kls.append(float(np.sum(c * (np.log(c) - np.log(np.maximum(m, 1e-300))))))
    return np.array(kls)


def exp_cutpoints(out, Ks=(4, 16, 64), lrs=(1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1), steps=3000):
    laws = ['uniform', 'normal', 'normal_0.01', 'normal_100', 'lognormal', 'cauchy', 'pareto']
    res = {}
    for K in Ks:
        c = np.random.default_rng(K).dirichlet(np.ones(K + 1))
        c = 0.9 * c + 0.1 / (K + 1)                                  # no empty category
        for law in laws:
            for method in ['raw', 'width', 'quantile']:
                for lr in lrs:
                    e = cutpoint_run(law, method, lr, K, c, steps=steps)
                    res[f'{K}|{law}|{method}|{lr}'] = e.tolist()
                    print(K, law, method, lr, 'final KL %.2e  min %.2e' % (e[-1], np.nanmin(e)), flush=True)
    json.dump(res, open(out, 'w'))


if __name__ == '__main__' and sys.argv[1] == 'cutpoints':
    exp_cutpoints(os.path.join(sys.argv[2], 'cutpoints.json'))
