import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import torch
from quantileadam.quantile import QuantileChart
from quantileadam.optim import KnotOptimizer
from quantileadam.kan import bspline_basis, gaussian_profile_levels

torch.manual_seed(0)
dt = torch.float64


def make_chart(G=3, M=32):
    x = torch.cat([torch.randn(4000, 1), torch.exp(torch.randn(4000, 1)), torch.rand(4000, 1) * 5 - 1], 1).to(dt)
    ch = QuantileChart(G, M=M, dtype=dt)
    ch.fit(x)
    return ch, x


def test_roundtrip():
    ch, x = make_chart()
    u = torch.sort(torch.rand(3, 12, dtype=dt) * 0.999 + 0.0005, dim=1).values
    u = torch.cat([torch.tensor([[1e-6], [1e-6], [1e-6]], dtype=dt), u, torch.tensor([[1 - 1e-6]] * 3, dtype=dt)], 1)
    t = ch.quantile(u)
    assert torch.all(torch.diff(t, dim=1) > 0)
    assert torch.allclose(ch.cdf(t), u, atol=1e-10), (ch.cdf(t) - u).abs().max()
    s = torch.log(ch.masses(t))
    t2 = ch.from_logmass(s + 3.7)                    # gauge invariance
    assert torch.allclose(t, t2, atol=1e-9, rtol=1e-9), (t - t2).abs().max()


def test_density():
    ch, x = make_chart()
    t = torch.sort(torch.randn(3, 10, dtype=dt) * 2, dim=1).values
    h = 1e-7
    fd = (ch.cdf(t + h) - ch.cdf(t - h)) / (2 * h)
    f = ch.density(t)
    assert torch.allclose(f, fd, rtol=1e-4, atol=1e-8), (f - fd).abs().max()


def test_logmass_grad():
    ch, x = make_chart()
    t = torch.sort(torch.randn(3, 9, dtype=dt) * 1.5, dim=1).values
    w = torch.randn(3, 9, dtype=dt)
    loss_fn = lambda tt: ((tt - 0.3) ** 3 * w).sum()
    tt = t.clone().requires_grad_(True)
    gt, = torch.autograd.grad(loss_fn(tt), tt)
    s, m, gs = KnotOptimizer.logmass_grad(ch, t, gt)
    s_ = s.clone().requires_grad_(True)
    gs_auto, = torch.autograd.grad(loss_fn(ch.from_logmass(s_)), s_)
    assert torch.allclose(gs, gs_auto, rtol=1e-6, atol=1e-9), (gs - gs_auto).abs().max()
    assert gs.sum(1).abs().max() < 1e-9


def test_bspline_partition():
    t = torch.sort(torch.randn(4, 12, dtype=dt), dim=1).values
    p = 3
    x = t[:, p] + (t[:, -p - 1] - t[:, p]) * torch.rand(500, 4, dtype=dt)
    b = bspline_basis(x, t, p)
    assert torch.allclose(b.sum(-1), torch.ones_like(x), atol=1e-10)


def test_levels():
    u = gaussian_profile_levels(5, 3)
    assert torch.all(torch.diff(u) > 0) and abs(float(u[3]) - 0.01) < 1e-9


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print(k, 'ok')
