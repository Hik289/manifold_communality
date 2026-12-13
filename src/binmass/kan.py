"""Kolmogorov-Arnold layers whose spline knots are trainable parameters.

Layer i -> o computes  y_o = sum_i  wb[o,i] silu(x_i) + sum_k c[o,i,k] B_k(x_i; t^(i)),
with B_k the B-splines of order p on the knot vector t^(i) in R^K, K = G + 2p + 1 (G core intervals and p
extension knots on each side; G + p basis functions).  The knot vectors of all inputs of a layer form one
parameter `knots` of shape (in, K), one threshold group per row.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def bspline_basis(x, t, p):
    """x: (B, n) inputs, t: (n, K) strictly increasing knots -> (B, n, K-1-p) B-spline values.
    Cox-de Boor recursion; differentiable in x and t away from knots."""
    xe = x.unsqueeze(-1)                                        # (B, n, 1)
    b = ((xe >= t[:, :-1]) & (xe < t[:, 1:])).to(x.dtype)      # (B, n, K-1)
    for k in range(1, p + 1):
        left = (xe - t[:, :-(k + 1)]) / (t[:, k:-1] - t[:, :-(k + 1)])
        right = (t[:, k + 1:] - xe) / (t[:, k + 1:] - t[:, 1:-k])
        b = left * b[..., :-1] + right * b[..., 1:]
    return b


class KANLayer(nn.Module):
    def __init__(self, n_in, n_out, grid=5, order=3, scale_noise=0.1, scale_base=1.0, scale_spline=1.0,
                 ext='free'):
        super().__init__()
        self.n_in, self.n_out, self.grid, self.order = n_in, n_out, grid, order
        self.ext = ext                      # 'free': all K knots are parameters; 'tied': the G+1 grid points are,
        K = grid + 2 * order + 1            # and the p extension knots on each side repeat the outer spacing
        h = 2.0 / grid
        t0 = torch.arange(-order, grid + order + 1, dtype=torch.float32) * h - 1.0   # uniform on [-1, 1]
        if ext == 'tied':
            t0 = t0[order:order + grid + 1]
            K = grid + 1
        self.knots = nn.Parameter(t0.expand(n_in, K).contiguous())
        self.knots.is_knot = True
        self.base_weight = nn.Parameter(torch.empty(n_out, n_in))
        self.spline_weight = nn.Parameter(torch.empty(n_out, n_in, grid + order))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * scale_base)
        with torch.no_grad():
            self.spline_weight.normal_(0.0, scale_noise * scale_spline / math.sqrt(n_in * (grid + order)) * 4)
        self.record = False
        self.last_input = None

    def forward(self, x):
        if self.record:
            self.last_input = x.detach()
        base = F.linear(F.silu(x), self.base_weight)
        b = bspline_basis(x, self.full_knots(), self.order)        # (B, in, G+p)
        spl = F.linear(b.reshape(x.shape[0], -1), self.spline_weight.reshape(self.n_out, -1))
        return base + spl

    def full_knots(self, t=None):
        """The K = G + 2p + 1 knots used by the B-splines (differentiable in the parameters)."""
        t = self.knots if t is None else t
        if self.ext != 'tied':
            return t
        p = self.order
        r = torch.arange(1, p + 1, device=t.device, dtype=t.dtype)
        left = t[:, :1] - r.flip(0) * (t[:, 1:2] - t[:, :1])
        right = t[:, -1:] + r * (t[:, -1:] - t[:, -2:-1])
        return torch.cat([left, t, right], dim=1)

    @torch.no_grad()
    def set_knots(self, t):
        """Set the parameter knots; a full knot vector (K = G + 2p + 1) is cut to its grid points if tied."""
        if self.ext == 'tied' and t.shape[1] == self.grid + 2 * self.order + 1:
            t = t[:, self.order:self.order + self.grid + 1]
        self.knots.copy_(t.to(self.knots.dtype))


class KAN(nn.Module):
    def __init__(self, widths, grid=5, order=3, **kw):
        super().__init__()
        self.layers = nn.ModuleList(KANLayer(a, b, grid, order, **kw) for a, b in zip(widths[:-1], widths[1:]))

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x

    def knot_layers(self):
        return list(self.layers)

    def set_record(self, flag):
        for l in self.layers:
            l.record = flag


def gaussian_profile_levels(grid, order, core_mass=0.98, device=None, dtype=torch.float64):
    """Quantile levels of K = grid + 2*order + 1 knots: equally spaced in Gaussian scores, the core knots
    order..order+grid spanning the central `core_mass` of the distribution."""
    zc = torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(0.5 + core_mass / 2, dtype=torch.float64))
    dz = 2 * zc / grid
    z = (torch.arange(-order, grid + order + 1, dtype=torch.float64) * dz) - zc
    u = torch.distributions.Normal(0.0, 1.0).cdf(z)
    return u.to(device=device, dtype=dtype)
