"""Numerical checks of the guarantees of QuantileAdam (validity, mass ratios, equivariance, conditioning)."""
import math
import numpy as np
import torch
from quantileadam import QuantileAdam, QuantileChart, Thresholds

dt = torch.float64


def chart_from(x, M=32, ema=0.0):
    ch = QuantileChart(x.shape[1], M=M, dtype=dt, ema=ema)
    ch.fit(x.to(dt))
    return ch


def make_problem(K=9, G=2, lr=1e-2):
    torch.manual_seed(1)
    x = torch.cat([torch.randn(5000, 1), torch.exp(torch.randn(5000, 1))], 1).to(dt)
    ch = chart_from(x)
    t0 = ch.quantile(torch.arange(1, K + 1, dtype=dt).repeat(G, 1) / (K + 1))
    mod = Thresholds(t0)
    opt = QuantileAdam([mod], lr=lr, chart_ema=0.0)
    opt.charts[0] = ch
    return mod, opt, ch


def test_ordered_for_every_step_size():
    """Theorem (validity): the iterates stay strictly ordered, even with a huge step size."""
    mod, opt, ch = make_problem(lr=50.0)
    for _ in range(25):
        opt.zero_grad()
        loss = (torch.randn_like(mod.knots) * 10 * mod.knots).sum()
        loss.backward()
        opt.step()
        t = mod.knots.detach()
        assert torch.isfinite(t).all()
        assert (torch.diff(t, dim=1) > 0).all()


def test_mass_ratio_bound():
    """A step of size eta changes every mass by a factor in [exp(-2 eta |d|_max), exp(2 eta |d|_max)]."""
    eta = 0.3
    mod, opt, ch = make_problem(lr=eta)
    m0 = ch.coords(mod.knots.detach().to(dt))[1]
    opt.zero_grad()
    (torch.randn_like(mod.knots) * mod.knots).sum().backward()
    opt.step()                      # first Adam step: |d_i| <= 1
    m1 = ch.coords(mod.knots.detach().to(dt))[1]
    r = (m1 / m0).log().abs().max().item()
    assert r <= 2 * eta * (1 + 1e-4), r


def test_equivariance_under_affine_maps():
    """With transported charts, QuantileAdam commutes with an increasing affine change of variables."""
    a, b = 7.5, -3.0
    mod, opt, ch = make_problem(lr=0.05)
    mod2 = Thresholds(a * mod.knots.detach().to(dt) + b)
    opt2 = QuantileAdam([mod2], lr=0.05, chart_ema=0.0)
    ch2 = QuantileChart(ch.q.shape[0], M=ch.M, dtype=dt, ema=0.0)
    ch2.q, ch2.ready = a * ch.q + b, True
    opt2.charts[0] = ch2
    w = torch.randn_like(mod.knots)
    for _ in range(30):
        for m_, o_, f in [(mod, opt, lambda t: t), (mod2, opt2, lambda t: (t - b) / a)]:
            o_.zero_grad()
            ((f(m_.knots) - 0.5) ** 2 * w).sum().backward()
            o_.step()
    t1 = a * mod.knots.detach().to(dt) + b
    t2 = mod2.knots.detach().to(dt)
    assert torch.allclose(t1, t2, rtol=1e-4, atol=1e-4), (t1 - t2).abs().max()


def test_fisher_condition_number_below_two():
    """After Adam's diagonal scaling, the Fisher matrix in quantile coordinates has condition number
    kappa <= min{(1 - m_min) / (1 - m_max), 2 (1 - m_min)} < 2 for every mass vector."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        K1 = int(rng.integers(2, 40))
        m = rng.dirichlet(np.ones(K1) * rng.choice([0.05, 0.3, 1.0, 5.0]))
        m = np.maximum(m, 1e-6)
        m /= m.sum()
        I = np.diag(m) - np.outer(m, m)
        d = np.sqrt(np.diag(I))
        w = np.sort(np.linalg.eigvalsh(I / d[:, None] / d[None, :]))[1:]     # drop the null direction 1
        kappa = w[-1] / w[0]
        bound = min((1 - m.min()) / (1 - m.max()), 2 * (1 - m.min()))
        assert kappa <= bound * (1 + 1e-9) and kappa < 2


def test_raw_condition_number_grows_like_K_squared():
    """In raw coordinates the condition number at equal masses is cot^2(pi / (2K + 2)) for every law."""
    from scipy import stats
    for K in [2, 8, 32]:
        for law in [stats.norm(), stats.cauchy(), stats.expon()]:
            t = law.ppf(np.arange(1, K + 1) / (K + 1))
            m = np.full(K + 1, 1.0 / (K + 1))
            B = np.zeros((K + 1, K))
            for j in range(K):
                B[j, j], B[j + 1, j] = 1.0, -1.0
            P = np.diag(law.pdf(t))
            It = P @ B.T @ np.diag(1 / m) @ B @ P
            d = np.sqrt(np.diag(It))
            w = np.linalg.eigvalsh(It / d[:, None] / d[None, :])
            assert math.isclose(w[-1] / w[0], 1 / math.tan(math.pi / (2 * K + 2)) ** 2, rel_tol=1e-8)
