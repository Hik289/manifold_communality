"""Optimizers for groups of ordered thresholds (rows of a (G, K) knot tensor).

Modes
  fixed     knots are not trained.
  raw       Adam on the raw thresholds, then projection onto the ordered set (sort + minimal gap).
  width     Adam on (t_0, log gaps): t_j = t_0 + sum_{i<=j} exp(l_i)   (free-knot / log-ratio chart).
  quantile  QuantileAdam: Adam on log-masses s_i = log m_i of the data distribution between consecutive
            thresholds, m = (F(t_0), F(t_1)-F(t_0), ..., 1-F(t_{K-1})); thresholds back by t = Q(cumsum softmax s).
            F is a smoothed data CDF (QuantileChart), re-estimated online from the layer's inputs.
The Adam moments of `width` and `quantile` live in their chart coordinates.
"""
import math
import torch
from .quantile import QuantileChart


class KnotOptimizer:
    def __init__(self, layers, mode='quantile', lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 chart_M=64, chart_ema=0.01, chart_every=1, max_step=None, min_gap_rel=1e-4,
                 natural=False, mass_floor=1e-6):
        self.layers = layers
        self.mode, self.lr, self.betas, self.eps = mode, lr, betas, eps
        self.chart_ema, self.chart_every, self.max_step = chart_ema, chart_every, max_step
        self.min_gap_rel = min_gap_rel
        self.natural = natural
        self.mass_floor = mass_floor
        self.t = 0
        self.state = {}
        self.charts = {}
        for i, l in enumerate(layers):
            if mode in ('quantile', 'level'):
                self.charts[i] = QuantileChart(l.knots.shape[0], M=chart_M, device=l.knots.device,
                                               dtype=torch.float64, ema=chart_ema)
        self.stats = {'crossings': 0, 'projections': 0, 'floored': 0}

    # ------------------------------------------------------------------ charts
    @torch.no_grad()
    def fit_charts(self, layer_inputs):
        """layer_inputs[i]: (n, in_i) sample of the inputs of layer i."""
        for i, x in layer_inputs.items():
            if i in self.charts:
                self.charts[i].fit(x.to(torch.float64))

    @torch.no_grad()
    def update_charts(self):
        if self.chart_ema <= 0 or (self.t % self.chart_every):
            return
        for i, l in enumerate(self.layers):
            if i in self.charts and l.last_input is not None:
                self.charts[i].update(l.last_input.to(torch.float64))

    # ------------------------------------------------------------------ helpers
    def _adam(self, key, g):
        st = self.state.get(key)
        if st is None:
            st = {'m': torch.zeros_like(g), 'v': torch.zeros_like(g)}
            self.state[key] = st
        b1, b2 = self.betas
        st['m'].mul_(b1).add_(g, alpha=1 - b1)
        st['v'].mul_(b2).addcmul_(g, g, value=1 - b2)
        mh = st['m'] / (1 - b1 ** self.t)
        vh = st['v'] / (1 - b2 ** self.t)
        u = mh / (vh.sqrt() + self.eps)
        if self.max_step is not None:
            u = u.clamp(-self.max_step, self.max_step)
        return u

    @staticmethod
    def logmass_grad(chart, t, gt):
        """Gradient of the loss in log-mass coordinates.  t, gt: (G, K) float64 -> (s, m, gs) with (G, K+1)."""
        u, m, f = chart.coords(t)
        m = m.clamp_min(1e-300)
        s = torch.log(m)
        h = gt / f                                               # dL/du_j
        R = torch.flip(torch.cumsum(torch.flip(h, [1]), 1), [1])  # R_i = sum_{j>=i} h_j, i < K
        R = torch.cat([R, torch.zeros_like(R[:, :1])], dim=1)    # R_K = 0
        c = (h * u).sum(dim=1, keepdim=True)
        gs = m * (R - c)
        return s, m, gs

    def _separate(self, t, rel=None):
        """Minimal-gap projection of sorted rows (float64), checked again after rounding to the parameter
        dtype (float32): consecutive knots must stay distinct for the B-spline recursion.  The minimal gap
        is `rel` times the median gap of the row (robust to far extension knots)."""
        rel = self.min_gap_rel if rel is None else rel
        med = torch.diff(t, dim=1).median(dim=1, keepdim=True).values.abs().clamp_min(1e-12)
        gap = rel * med
        r = torch.arange(t.shape[1], device=t.device, dtype=t.dtype).unsqueeze(0)
        proj = torch.cummax(t - r * gap, dim=1).values + r * gap
        moved = (proj != t).any(dim=1)
        p32 = proj.to(torch.float32)
        bad = (torch.diff(p32, dim=1) <= 0).any(dim=1)
        if bad.any():                                   # spread knots by float32 ulps where needed
            p32 = proj.to(torch.float32).clone()
            for g in bad.nonzero().flatten().tolist():
                row = p32[g]
                for j in range(1, row.shape[0]):
                    if row[j] <= row[j - 1]:
                        row[j] = torch.nextafter(row[j - 1], torch.tensor(float('inf')))
            moved = moved | bad
            proj = p32.to(t.dtype)
        self.stats['projections'] += int(moved.sum())
        return proj

    # ------------------------------------------------------------------ step
    @torch.no_grad()
    def step(self):
        if self.mode == 'fixed':
            return
        self.t += 1
        if self.mode in ('quantile', 'level'):
            self.update_charts()
        for i, l in enumerate(self.layers):
            P = l.knots
            if P.grad is None:
                continue
            t = P.data.to(torch.float64)
            gt = P.grad.to(torch.float64)
            if self.mode == 'raw':
                u = self._adam(i, gt)
                tn = t - self.lr * u
                srt, _ = torch.sort(tn, dim=1)
                self.stats['crossings'] += int((srt != tn).any(dim=1).sum())
                l.set_knots(self._separate(srt))
            elif self.mode == 'width':
                t0 = t[:, :1]
                lg = torch.log(torch.diff(t, dim=1).clamp_min(1e-300))
                csum = torch.flip(torch.cumsum(torch.flip(gt, [1]), 1), [1])      # sum_{j>=i} g_j
                g0 = csum[:, :1]
                gl = torch.exp(lg) * csum[:, 1:]
                u = self._adam(i, torch.cat([g0, gl], dim=1))
                t0n = t0 - self.lr * u[:, :1]
                lgn = lg - self.lr * u[:, 1:]
                tn = torch.cat([t0n, t0n + torch.cumsum(torch.exp(lgn), dim=1)], dim=1)
                l.set_knots(self._separate(tn))
            elif self.mode == 'quantile':
                ch = self.charts[i]
                s, m, gs = self.logmass_grad(ch, t, gt)
                if self.natural:                                   # Fisher natural gradient direction
                    gs = gs / m
                u = self._adam(i, gs)
                sn = s - self.lr * u
                if self.mass_floor > 0:
                    mn = torch.softmax(sn, dim=1)
                    self.stats['floored'] += int((mn < self.mass_floor).any(dim=1).sum())
                tn = ch.from_logmass(sn, self.mass_floor)
                l.set_knots(self._separate(tn, rel=0.0))
            elif self.mode == 'level':
                # Adam moments per threshold on the level gradient h_j = g_j / p(t_j); the level step
                # du_j = -lr * w_j * e_j (w_j = min of the two adjacent masses) is applied as a multiplicative
                # mass update  m_i <- m_i exp((du_{i+1} - du_i) / m_i) / Z,  valid for every step size.
                ch = self.charts[i]
                u, m, f = ch.coords(t)
                m = m.clamp_min(1e-300)
                h = gt / f
                e = self._adam(i, h)
                w = torch.minimum(m[:, :-1], m[:, 1:])                     # (G, K)
                du = -self.lr * w * e
                z = torch.zeros_like(du[:, :1])
                dm = torch.diff(torch.cat([z, du, z], dim=1), dim=1)       # (G, K+1): du_{i+1} - du_i
                sn = torch.log(m) + dm / m
                if self.mass_floor > 0:
                    mn = torch.softmax(sn, dim=1)
                    self.stats['floored'] += int((mn < self.mass_floor).any(dim=1).sum())
                tn = ch.from_logmass(sn, self.mass_floor)
                l.set_knots(self._separate(tn, rel=0.0))
            else:
                raise ValueError(self.mode)

    def zero_grad(self):
        for l in self.layers:
            if l.knots.grad is not None:
                l.knots.grad = None


class QuantileAdam(KnotOptimizer):
    """QuantileAdam (Algorithm 1 of the paper) for threshold modules.

    Every module holds one or more groups of ordered thresholds as a (G, K) parameter `knots`, provides
    `set_knots(t)`, and stores the latest (n, G) values of the variables the groups cut in `last_input`.
    Fit the charts once with `fit_charts({i: sample_i})`; they then follow `last_input` by an exponential moving
    average with weight `chart_ema` (set chart_ema=0 for fixed charts)."""

    def __init__(self, modules, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, chart_M=64, chart_ema=0.01, **kw):
        super().__init__(list(modules), mode='quantile', lr=lr, betas=betas, eps=eps, chart_M=chart_M,
                         chart_ema=chart_ema, **kw)


class Thresholds(torch.nn.Module):
    """G groups of K ordered thresholds in the interface of KnotOptimizer and QuantileAdam."""

    def __init__(self, t0):
        super().__init__()
        t0 = torch.as_tensor(t0, dtype=torch.float32)
        t0 = t0.reshape(-1, t0.shape[-1])
        self.knots = torch.nn.Parameter(torch.sort(t0, dim=1).values.clone())
        self.last_input = None

    @torch.no_grad()
    def set_knots(self, t):
        self.knots.data.copy_(t.to(self.knots.dtype))
