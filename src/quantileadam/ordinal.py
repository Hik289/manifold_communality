"""Ordinal regression with learned cutpoints (cumulative logit model).

    P(y <= j | x) = sigmoid(t_{j+1} - f(x)),   j = 0..C-2,   t_1 < ... < t_K,   K = C - 1,

with an MLP predictor f.  The cutpoints are one group of ordered thresholds; they are trained by the same
KnotOptimizer as KAN knots.  In quantile coordinates the chart is the latent law of y* = f(x) + logistic noise,
so the masses are the model's marginal class probabilities.

Usage: python -m quantileadam.ordinal --task california --classes 50 --cuts quantile --cut_lr 3e-2 --out r.json
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .optim import KnotOptimizer
from .data import load_tabular


class Cutpoints(nn.Module):
    """One group of K ordered thresholds, in the interface KnotOptimizer expects (knots: (1, K))."""

    def __init__(self, K):
        super().__init__()
        self.knots = nn.Parameter(torch.zeros(1, K))
        self.last_input = None

    @torch.no_grad()
    def set_knots(self, t):
        self.knots.data.copy_(t.to(self.knots.dtype))


class OrdinalNet(nn.Module):
    def __init__(self, d, C, hidden=(128, 128), dropout=0.0):
        super().__init__()
        layers, a = [], d
        for h in hidden:
            layers += [nn.Linear(a, h), nn.SiLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            a = h
        layers.append(nn.Linear(a, 1))
        self.f = nn.Sequential(*layers)
        self.cuts = Cutpoints(C - 1)

    def forward(self, x):
        return self.f(x).squeeze(-1)


LINK = 'logit'


def class_logprob(eta, t, link=None):
    """eta: (n,) latent predictions, t: (K,) sorted cutpoints -> (n, K+1) log class probabilities."""
    link = LINK if link is None else link
    z = t.unsqueeze(0) - eta.unsqueeze(1)                       # (n, K)
    if link != 'logit':
        zd = z.double()                                         # class masses by differences: float64
        if link == 'probit':
            Fz = torch.special.ndtr(zd)
        else:                                                   # cauchit: Cauchy latent noise
            Fz = 0.5 + torch.atan(zd) / math.pi
        zero = torch.zeros_like(Fz[:, :1]); one = torch.ones_like(Fz[:, :1])
        P = torch.diff(torch.cat([zero, Fz, one], dim=1), dim=1)
        return torch.log(P.clamp_min(1e-30)).to(z.dtype)
    lc = Fn.logsigmoid(z)                                       # log P(y <= j)
    lu = Fn.logsigmoid(-z)                                      # log P(y > j)
    # log(P(y<=j) - P(y<=j-1)) = log sigma(z_j) + log(1 - exp(log sigma(z_{j-1}) - log sigma(z_j)))
    first = lc[:, :1]
    last = lu[:, -1:]
    if t.shape[0] > 1:
        # sigma(b) - sigma(a) = sigma(b) sigma(-a) (1 - exp(a - b)) for the middle classes (stable in logs)
        mid = (Fn.logsigmoid(z[:, 1:]) + Fn.logsigmoid(-z[:, :-1])
               + torch.log(-torch.expm1(-(z[:, 1:] - z[:, :-1]).clamp_min(1e-12))))
        lp = torch.cat([first, mid, last], dim=1)
    else:
        lp = torch.cat([first, last], dim=1)
    return lp


def discretize(y_tr, ys, C, binning='freq'):
    """Equal-frequency bins of the training targets, or equal-width bins over the central 99% of the training
    targets (values beyond fall into the two end classes)."""
    if binning == 'freq':                                       # repeated edges (tied targets) are merged
        edges = np.unique(np.quantile(y_tr, np.linspace(0, 1, C + 1)[1:-1]))
    else:
        lo, hi = np.quantile(y_tr, [0.005, 0.995])
        edges = np.linspace(lo, hi, C + 1)[1:-1]
    return [np.searchsorted(edges, y, side='right') for y in ys]


def load_ordinal(name, C, seed=0, binning='freq'):
    if name == 'wine':
        d = load_tabular('wine_quality', seed=seed)
        # wine_quality is stored as a regression task with integer scores 3..9
        raw = [d['ytr'], d['yva'], d['yte']]
        allv = np.unique(np.concatenate([r.ravel() for r in raw]))
        lab = [np.searchsorted(allv, r.ravel()) for r in raw]
        C = len(allv)
    else:
        d = load_tabular(name, seed=seed)
        lab = discretize(d['ytr'].ravel(), [d['ytr'].ravel(), d['yva'].ravel(), d['yte'].ravel()], C, binning)
        C = int(max(l.max() for l in lab)) + 1
    return dict(Xtr=d['Xtr'], Xva=d['Xva'], Xte=d['Xte'], ytr=lab[0].astype(np.int64),
                yva=lab[1].astype(np.int64), yte=lab[2].astype(np.int64), C=C)


def link_noise(uu):
    """Inverse CDF of the latent noise of the link at uniform levels uu."""
    if LINK == 'logit':
        return torch.log(uu / (1 - uu))
    if LINK == 'probit':
        return math.sqrt(2) * torch.special.erfinv(2 * uu - 1)
    return torch.tan(math.pi * (uu - 0.5))


@torch.no_grad()
def evaluate(model, X, y):
    eta = model(X)
    t = model.cuts.knots[0]
    lp = class_logprob(eta, t)
    nll = float(-lp.gather(1, y.unsqueeze(1)).mean())
    p = lp.exp()
    cdf = torch.cumsum(p, dim=1)
    med = (cdf < 0.5).sum(dim=1)                                # predictive median class
    mae = float((med - y).abs().float().mean())
    acc = float((p.argmax(dim=1) == y).float().mean())
    rps = float(((cdf[:, :-1] - (torch.arange(p.shape[1] - 1).unsqueeze(0) >= y.unsqueeze(1)).float()) ** 2)
                .sum(dim=1).mean() / max(1, p.shape[1] - 1))
    return dict(nll=nll, mae=mae, acc=acc, rps=rps)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--task', default='california')
    pa.add_argument('--classes', type=int, default=10)
    pa.add_argument('--binning', default='freq', choices=['freq', 'width'])
    pa.add_argument('--link', default='logit', choices=['logit', 'probit', 'cauchit'])
    pa.add_argument('--hidden', default='128,128')
    pa.add_argument('--dropout', type=float, default=0.0)
    pa.add_argument('--epochs', type=int, default=200)
    pa.add_argument('--bs', type=int, default=256)
    pa.add_argument('--lr', type=float, default=1e-3)
    pa.add_argument('--wd', type=float, default=0.0)
    pa.add_argument('--sched', default='cos', choices=['const', 'cos'])
    pa.add_argument('--cuts', default='quantile', choices=['fixed', 'raw', 'width', 'quantile'])
    pa.add_argument('--cut_lr', type=float, default=1e-2)
    pa.add_argument('--cut_init', default='logistic', choices=['logistic', 'unif'])
    pa.add_argument('--chart_ema', type=float, default=0.01)
    pa.add_argument('--eval_every', type=int, default=5)
    pa.add_argument('--seed', type=int, default=0)
    pa.add_argument('--threads', type=int, default=1)
    pa.add_argument('--out', default=None)
    a = pa.parse_args()
    torch.set_num_threads(a.threads)
    global LINK
    LINK = a.link
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    D = load_ordinal(a.task, a.classes, seed=a.seed, binning=a.binning)
    C = D['C']
    Xtr, Xva, Xte = (torch.tensor(D[k]) for k in ('Xtr', 'Xva', 'Xte'))
    ytr, yva, yte = (torch.tensor(D[k]) for k in ('ytr', 'yva', 'yte'))
    hidden = tuple(int(h) for h in a.hidden.split(',')) if a.hidden else ()
    model = OrdinalNet(Xtr.shape[1], C, hidden, a.dropout)
    # cutpoints: equal masses of the latent law at initialization (f ~ 0): logistic quantiles of the empirical
    # class frequencies would leak the labels, so the initial masses are uniform.
    lev = torch.arange(1, C, dtype=torch.float64) / C
    if a.cut_init == 'logistic':
        t0 = link_noise(lev)
    else:
        t0 = torch.linspace(-2, 2, C - 1, dtype=torch.float64)
    model.cuts.set_knots(t0.unsqueeze(0))
    opt = torch.optim.AdamW(model.f.parameters(), lr=a.lr, weight_decay=a.wd)
    kopt = KnotOptimizer([model.cuts], mode=a.cuts, lr=a.cut_lr, chart_ema=a.chart_ema, min_gap_rel=1e-4)

    def latent_sample(n=4096):
        with torch.no_grad():
            idx = torch.randperm(Xtr.shape[0])[:n]
            eta = model(Xtr[idx]).double()
            uu = torch.rand_like(eta).clamp(1e-6, 1 - 1e-6)
            return (eta + link_noise(uu)).unsqueeze(1)                 # (n, 1) latent sample

    if a.cuts == 'quantile':
        kopt.fit_charts({0: latent_sample()})
    n = Xtr.shape[0]
    lr0, klr0 = a.lr, kopt.lr
    hist, best = [], None
    t_start = time.time()
    for ep in range(1, a.epochs + 1):
        if a.sched == 'cos':
            fct = 0.5 * (1 + math.cos(math.pi * (ep - 1) / a.epochs))
            for g in opt.param_groups:
                g['lr'] = lr0 * fct
            kopt.lr = klr0 * fct
        perm = torch.randperm(n)
        for i in range(0, n, a.bs):
            b = perm[i:i + a.bs]
            eta = model(Xtr[b])
            t = model.cuts.knots[0]
            lp = class_logprob(eta, t)
            loss = -lp.gather(1, ytr[b].unsqueeze(1)).mean()
            opt.zero_grad(); kopt.zero_grad()
            loss.backward()
            if a.cuts == 'quantile':
                with torch.no_grad():
                    uu = torch.rand_like(eta).clamp(1e-6, 1 - 1e-6).double()
                    model.cuts.last_input = (eta.detach().double() + link_noise(uu)).unsqueeze(1)
            opt.step()
            kopt.step()
        if ep % a.eval_every == 0 or ep == a.epochs:
            model.eval()
            tr = evaluate(model, Xtr[:5000], ytr[:5000]); va = evaluate(model, Xva, yva); te = evaluate(model, Xte, yte)
            model.train()
            hist.append(dict(ep=ep, tr=tr, va=va, te=te))
            if not math.isfinite(va['nll']):
                print('diverged at epoch', ep, flush=True)
                break
            if best is None or va['nll'] < best['va']['nll']:
                best = dict(ep=ep, va=va, te=te)
            print(f"ep {ep:5d}  tr {tr['nll']:.4f}  va {va['nll']:.4f}  te {te['nll']:.4f} mae {te['mae']:.4f} "
                  f"acc {te['acc']:.4f}  best@{best['ep']} {best['te']['nll']:.4f}  {time.time() - t_start:.0f}s",
                  flush=True)
    res = dict(args=vars(a), hist=hist, best=best, stats=kopt.stats,
               cuts=model.cuts.knots.detach().cpu().numpy().tolist(), time=time.time() - t_start)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(res, open(a.out, 'w'))


if __name__ == '__main__':
    main()
