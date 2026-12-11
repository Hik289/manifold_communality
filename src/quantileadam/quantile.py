"""Quantile charts for groups of ordered thresholds.

A chart is a smoothed CDF F of a scalar variable X, one per threshold group (row).  It is stored as a
monotone quantile table q[g, r] at fixed levels lam[r] in (0, 1); between table points F is linear, and
beyond the extreme points it has Cauchy-type tails  F(x) = lam_0 / (1 + (q_0 - x)/b_L)  (and symmetrically
on the right) whose density matches the adjacent segment.  So F is a C^1-at-the-ends, piecewise-C^1,
strictly increasing bijection R -> (0, 1) with a positive density everywhere, Q = F^{-1} is explicit, and a
threshold at distance D outside the data has log-mass ~ -log D (no underflow, logarithmic return).

Threshold groups t[g, 0] < ... < t[g, K-1] are mapped to masses
    m[g, 0] = F(t_0),  m[g, j] = F(t_j) - F(t_{j-1}),  m[g, K] = 1 - F(t_{K-1}),
and to log-mass (quantile) coordinates s = log m, defined up to an additive constant per row.
"""
import math
import torch


def make_levels(M, device=None, dtype=torch.float32):
    """Midpoint levels (r + 1/2) / M, r = 0..M-1."""
    return (torch.arange(M, device=device, dtype=dtype) + 0.5) / M


def _strictly_increasing(q, rel=1e-6, abs_=1e-8):
    """Make every row of q strictly increasing with a minimal gap proportional to its spread."""
    spread = (q[:, -1] - q[:, 0]).abs().clamp_min(0.0)
    gap = (rel * spread + abs_).unsqueeze(1)                   # (G, 1)
    # q_r <- max(q_r, q_{r-1} + gap): cumulative max of q_r - r*gap, then add r*gap back
    r = torch.arange(q.shape[1], device=q.device, dtype=q.dtype).unsqueeze(0)
    return torch.cummax(q - r * gap, dim=1).values + r * gap


class QuantileChart:
    """Per-group smoothed CDF stored as a quantile table.  q: (G, M) strictly increasing rows."""

    def __init__(self, n_groups, M=64, device=None, dtype=torch.float32, ema=0.05):
        self.M = M
        self.lam = make_levels(M, device, dtype)                   # (M,)
        self.q = torch.zeros(n_groups, M, device=device, dtype=dtype)
        self.ready = False
        self.ema = ema                                             # weight of a new batch estimate
        self.n_updates = 0

    # ---------------------------------------------------------------- estimation
    @torch.no_grad()
    def batch_table(self, x):
        """Quantile table of a batch x: (n, G) -> (G, M)."""
        xs, _ = torch.sort(x.detach().to(self.q.dtype), dim=0)     # (n, G)
        n = xs.shape[0]
        pos = self.lam * (n - 1)                                   # fractional order statistics
        lo = pos.floor().long().clamp(0, n - 1)
        hi = (lo + 1).clamp(max=n - 1)
        w = (pos - lo.to(pos.dtype)).unsqueeze(1)                  # (M, 1)
        tab = xs[lo] * (1 - w) + xs[hi] * w                        # (M, G)
        return _strictly_increasing(tab.t().contiguous())

    @torch.no_grad()
    def fit(self, x):
        """Set the chart from a (large) sample x: (n, G)."""
        self.q = self.batch_table(x)
        self.ready = True
        self.n_updates = 1

    @torch.no_grad()
    def update(self, x, ema=None):
        """Exponential moving average of batch quantile tables (Robbins-Monro style)."""
        tab = self.batch_table(x)
        if not self.ready:
            self.q, self.ready = tab, True
        else:
            a = self.ema if ema is None else ema
            self.q = _strictly_increasing((1 - a) * self.q + a * tab)
        self.n_updates += 1

    # ---------------------------------------------------------------- maps
    def _tails(self):
        q, lam = self.q, self.lam
        aL = lam[0] * (q[:, 1] - q[:, 0]) / (lam[1] - lam[0])      # (G,) left tail scale
        aR = (1 - lam[-1]) * (q[:, -1] - q[:, -2]) / (lam[-1] - lam[-2])
        return aL, aR

    def cdf(self, t):
        """F(t) for t: (G, K) (row g uses table g).  Returns u in (0, 1)."""
        q, lam = self.q, self.lam
        G, M = q.shape
        aL, aR = self._tails()
        idx = torch.searchsorted(q.contiguous(), t.contiguous(), right=True)   # in 0..M
        i0 = (idx - 1).clamp(0, M - 2)
        q0 = torch.gather(q, 1, i0)
        q1 = torch.gather(q, 1, i0 + 1)
        l0, l1 = lam[i0], lam[i0 + 1]
        inner = l0 + (l1 - l0) * (t - q0) / (q1 - q0)
        left = lam[0] / (1 + ((q[:, :1] - t) / aL.unsqueeze(1)).clamp(min=0.0))
        right = 1 - (1 - lam[-1]) / (1 + ((t - q[:, -1:]) / aR.unsqueeze(1)).clamp(min=0.0))
        u = torch.where(t < q[:, :1], left, torch.where(t > q[:, -1:], right, inner))
        return u

    def tail_mass_upper(self, t):
        """1 - F(t), accurate in the right tail."""
        aL, aR = self._tails()
        q, lam = self.q, self.lam
        r = (1 - lam[-1]) / (1 + ((t - q[:, -1:]) / aR.unsqueeze(1)).clamp(min=0.0))
        return torch.where(t > q[:, -1:], r, 1 - self.cdf(t))

    def density(self, t):
        """f(t) = F'(t) (right derivative at table points)."""
        q, lam = self.q, self.lam
        G, M = q.shape
        aL, aR = self._tails()
        idx = torch.searchsorted(q.contiguous(), t.contiguous(), right=True)
        i0 = (idx - 1).clamp(0, M - 2)
        q0 = torch.gather(q, 1, i0)
        q1 = torch.gather(q, 1, i0 + 1)
        inner = (lam[i0 + 1] - lam[i0]) / (q1 - q0)
        u = self.cdf(t)
        left = u * u / (lam[0] * aL.unsqueeze(1))
        ru = self.tail_mass_upper(t)
        right = ru * ru / ((1 - lam[-1]) * aR.unsqueeze(1))
        return torch.where(t < q[:, :1], left, torch.where(t >= q[:, -1:], right, inner))

    def quantile(self, u, up=None):
        """Q(u) for u: (G, K) in (0, 1).  up = 1 - u (optional, accurate in the right tail)."""
        q, lam = self.q, self.lam
        G, M = q.shape
        aL, aR = self._tails()
        if up is None:
            up = 1 - u
        # levels are uniform: r = (u * M - 1/2) gives the fractional table index
        pos = u * M - 0.5
        i0 = pos.floor().long().clamp(0, M - 2)
        w = pos - i0.to(pos.dtype)
        q0 = torch.gather(q, 1, i0)
        q1 = torch.gather(q, 1, i0 + 1)
        inner = q0 + (q1 - q0) * w
        tiny = torch.finfo(u.dtype).tiny
        left = q[:, :1] - aL.unsqueeze(1) * (lam[0] / u.clamp_min(tiny) - 1)
        right = q[:, -1:] + aR.unsqueeze(1) * ((1 - lam[-1]) / up.clamp_min(tiny) - 1)
        return torch.where(u < lam[0], left, torch.where(up < 1 - lam[-1], right, inner))

    # ---------------------------------------------------------------- coordinates
    def coords(self, t):
        """One pass for ordered thresholds t: (G, K) -> (u, m, f): F(t) (G, K), masses (G, K+1), density (G, K)."""
        q, lam = self.q, self.lam
        G, M = q.shape
        aL, aR = self._tails()
        aL, aR = aL.unsqueeze(1), aR.unsqueeze(1)
        idx = torch.searchsorted(q.contiguous(), t.contiguous(), right=True)
        i0 = (idx - 1).clamp(0, M - 2)
        q0 = torch.gather(q, 1, i0)
        q1 = torch.gather(q, 1, i0 + 1)
        l0, l1 = lam[i0], lam[i0 + 1]
        dens_in = (l1 - l0) / (q1 - q0)
        u_in = l0 + dens_in * (t - q0)
        below, above = t < q[:, :1], t > q[:, -1:]
        rl = 1 / (1 + ((q[:, :1] - t) / aL).clamp(min=0.0))           # left tail ratio F / lam_0
        rr = 1 / (1 + ((t - q[:, -1:]) / aR).clamp(min=0.0))          # right tail ratio (1-F) / (1-lam_M)
        u = torch.where(below, lam[0] * rl, torch.where(above, 1 - (1 - lam[-1]) * rr, u_in))
        up = torch.where(above, (1 - lam[-1]) * rr, 1 - u)              # accurate 1 - F
        f = torch.where(below, lam[0] * rl * rl / aL, torch.where(above, (1 - lam[-1]) * rr * rr / aR, dens_in))
        m = torch.cat([u[:, :1], torch.diff(u, dim=1), up[:, -1:]], dim=1)
        return u, m, f

    def masses(self, t):
        """(G, K) ordered thresholds -> (G, K+1) masses."""
        u = self.cdf(t)
        z = torch.zeros_like(u[:, :1])
        m = torch.diff(torch.cat([z, u], dim=1), dim=1)
        return torch.cat([m, self.tail_mass_upper(t[:, -1:])], dim=1)

    def from_logmass(self, s, floor=0.0):
        """(G, K+1) log-masses (any gauge) -> (G, K) thresholds.  Masses below `floor` are raised to it
        (a numerical guard); the right tail mass is accumulated from the right, so tiny tail bins keep
        their relative precision."""
        m = torch.softmax(s, dim=1)
        if floor > 0:
            m = m.clamp_min(floor)
            m = m / m.sum(dim=1, keepdim=True)
        u = torch.cumsum(m, dim=1)[:, :-1]
        up = torch.flip(torch.cumsum(torch.flip(m, [1]), 1), [1])[:, 1:]
        return self.quantile(u, up)
