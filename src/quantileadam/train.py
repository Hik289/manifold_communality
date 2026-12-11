"""Train a KAN with trainable knots; the knots are moved by one of the KnotOptimizer modes.

python -m quantileadam.train --task fn:bessel@gauss --widths 1,1 --knots quantile --epochs 2000 --out run.json
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from .kan import KAN, gaussian_profile_levels
from .optim import KnotOptimizer
from .quantile import QuantileChart
from . import data as D


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True)
    p.add_argument('--widths', default='')
    p.add_argument('--hidden', default='')            # e.g. "64" or "32,32": inserted between in and out
    p.add_argument('--grid', type=int, default=5)
    p.add_argument('--order', type=int, default=3)
    p.add_argument('--knots', default='quantile', choices=['fixed', 'raw', 'width', 'quantile', 'level', 'refresh'])
    p.add_argument('--knot_init', default='quant', choices=['quant', 'unif', 'range', 'mass'])
    p.add_argument('--core_mass', type=float, default=0.98)
    p.add_argument('--ext', default='free', choices=['free', 'tied'])
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--knot_lr', type=float, default=None)
    p.add_argument('--wd', type=float, default=0.0)
    p.add_argument('--sched', default='const', choices=['const', 'cos'])   # cosine decay of both learning rates
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--eval_every', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--chart_M', type=int, default=64)
    p.add_argument('--chart_ema', type=float, default=0.01)
    p.add_argument('--chart_fixed_first', type=int, default=1)   # first layer chart from the full training set
    p.add_argument('--natural', type=int, default=0)
    p.add_argument('--max_step', type=float, default=None)
    p.add_argument('--refresh_every', type=int, default=20)       # epochs, for --knots refresh
    p.add_argument('--refresh_levels', default='mass', choices=['mass', 'gauss'])
    p.add_argument('--n_train', type=int, default=3000)
    p.add_argument('--noise', type=float, default=0.0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', default=None)
    p.add_argument('--save_knots', type=int, default=1)
    return p.parse_args(argv)


@torch.no_grad()
def layer_inputs(model, X, n=8192):
    xs = X[:n]
    outs = {}
    for i, l in enumerate(model.layers):
        outs[i] = xs
        xs = l(xs)
    return outs


def _extend(core, p):
    """Full knot vector from G+1 grid points: p extension knots on each side at the outer spacing."""
    r = torch.arange(1, p + 1, device=core.device, dtype=core.dtype)
    left = core[:, :1] - r.flip(0) * (core[:, 1:2] - core[:, :1])
    right = core[:, -1:] + r * (core[:, -1:] - core[:, -2:-1])
    return torch.cat([left, core, right], dim=1)


@torch.no_grad()
def init_knots(model, X, how, core_mass=0.98):
    """Set the knots of every layer from the inputs that layer sees (computed layer by layer)."""
    xs = X[:8192]
    for i, l in enumerate(model.layers):
        G, p = l.grid, l.order
        K = G + 2 * p + 1
        if how == 'unif':
            pass                                                  # KAN default: uniform on [-1, 1]
        elif how == 'range':
            lo = torch.quantile(xs.double(), (1 - core_mass) / 2, dim=0)
            hi = torch.quantile(xs.double(), (1 + core_mass) / 2, dim=0)
            h = (hi - lo) / G
            r = torch.arange(-p, G + p + 1, dtype=torch.float64, device=xs.device)
            l.set_knots(lo.unsqueeze(1) + r.unsqueeze(0) * h.unsqueeze(1))
        elif how == 'quant':
            ch = QuantileChart(xs.shape[1], M=64, device=xs.device, dtype=torch.float64)
            ch.fit(xs.double())
            u = gaussian_profile_levels(G, p, core_mass, device=xs.device).expand(xs.shape[1], K)
            l.set_knots(ch.quantile(u.contiguous()))
        elif how == 'mass':                                       # equal masses inside the central core_mass
            ch = QuantileChart(xs.shape[1], M=64, device=xs.device, dtype=torch.float64)
            ch.fit(xs.double())
            eps = (1 - core_mass) / 2
            u = eps + (1 - 2 * eps) * torch.linspace(0, 1, G + 1, dtype=torch.float64, device=xs.device)
            core = ch.quantile(u.expand(xs.shape[1], G + 1).contiguous())
            l.set_knots(_extend(core, p))
        xs = l(xs)


@torch.no_grad()
def refresh_grid(model, X, core_mass=0.98, n=4096, levels='mass'):
    """pykan/efficient-kan style grid update: knots to the current input quantiles, spline coefficients
    refitted by least squares so that every edge function is preserved on the sample."""
    from .kan import bspline_basis
    xs = X[torch.randperm(X.shape[0], device=X.device)[:n]]
    for l in model.layers:
        G, p = l.grid, l.order
        K = G + 2 * p + 1
        B_old = bspline_basis(xs, l.full_knots(), p)                    # (n, in, G+p)
        y = torch.einsum('nik,oik->ino', B_old, l.spline_weight)        # (in, n, out)
        ch = QuantileChart(xs.shape[1], M=64, device=xs.device, dtype=torch.float64)
        ch.fit(xs.double())
        if levels == 'gauss':
            u = gaussian_profile_levels(G, p, core_mass, device=xs.device).expand(xs.shape[1], K)
            tn = ch.quantile(u.contiguous()).to(l.knots.dtype)
        else:                                                           # equal masses (pykan adaptive grid)
            eps = (1 - core_mass) / 2
            u = eps + (1 - 2 * eps) * torch.linspace(0, 1, G + 1, dtype=torch.float64, device=xs.device)
            tn = _extend(ch.quantile(u.expand(xs.shape[1], G + 1).contiguous()), p).to(l.knots.dtype)
        if l.ext == 'tied':                                             # the extension knots the layer will use
            tn = l.full_knots(tn[:, p:p + G + 1])
        B_new = bspline_basis(xs, tn, p).permute(1, 0, 2)               # (in, n, G+p)  (tn: full knots)
        A = B_new.double()
        reg = 1e-6 * torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
        sol = torch.linalg.solve(A.transpose(1, 2) @ A + reg, A.transpose(1, 2) @ y.double())  # (in, G+p, out)
        l.spline_weight.copy_(sol.permute(2, 0, 1).to(l.spline_weight.dtype))
        l.set_knots(tn)
        xs = l(xs)


def evaluate(model, X, y, kind, bs=4096):
    model.eval()
    with torch.no_grad():
        outs = torch.cat([model(X[i:i + bs]) for i in range(0, X.shape[0], bs)])
    model.train()
    if not torch.isfinite(outs).all():
        return {'loss': float('nan'), 'rmse': float('nan'), 'acc': float('nan')}
    if kind == 'reg':
        mse = F.mse_loss(outs, y).item()
        return {'loss': mse, 'rmse': math.sqrt(mse)}
    loss = F.cross_entropy(outs, y).item()
    acc = (outs.argmax(1) == y).float().mean().item()
    return {'loss': loss, 'acc': acc, 'err': 1 - acc}


def knot_stats(model, X, n=8192):
    """Fraction of empty bins (no sample between consecutive knots) and min/median bin occupancy."""
    ins = layer_inputs(model, X, n)
    res = []
    for i, l in enumerate(model.layers):
        x = ins[i]
        t = l.full_knots().detach()
        cnt = []
        for g in range(t.shape[0]):
            idx = torch.searchsorted(t[g].contiguous(), x[:, g].contiguous().to(t.dtype))
            counts = torch.bincount(idx, minlength=t.shape[1] + 1).float() / x.shape[0]
            cnt.append(counts)
        cnt = torch.stack(cnt)                                    # (in, K+1)
        G, p = l.grid, l.order
        core = cnt[:, p + 1:p + 1 + G]                            # core intervals
        res.append({'empty_core_frac': float((core == 0).float().mean()),
                    'outside_frac': float((cnt[:, 0] + cnt[:, -1]).mean()),
                    'min_core_mass': float(core.min()),
                    'ordered': bool((torch.diff(t, dim=1) > 0).all())})
    return res


def main(argv=None):
    a = get_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device)
    kw = {}
    if a.task.split(':')[0] in ('fn', 'feyn', 'spec'):
        kw = dict(n_train=a.n_train, noise=a.noise)
    d = D.load(a.task, seed=a.seed, **kw)
    T = lambda z: torch.as_tensor(z, device=dev)
    Xtr, ytr, Xva, yva, Xte, yte = map(T, (d['Xtr'], d['ytr'], d['Xva'], d['yva'], d['Xte'], d['yte']))
    kind = d['kind']
    n_in = Xtr.shape[1]
    n_out = 1 if kind == 'reg' else d['n_classes']
    if a.widths:
        widths = [int(w) for w in a.widths.split(',')]
    else:
        widths = [n_in] + ([int(h) for h in a.hidden.split(',')] if a.hidden else []) + [n_out]
    model = KAN(widths, grid=a.grid, order=a.order, ext=a.ext).to(dev)
    init_knots(model, Xtr, a.knot_init, a.core_mass)
    params = [p for n, p in model.named_parameters() if not n.endswith('knots')]
    opt = torch.optim.Adam(params, lr=a.lr, weight_decay=a.wd)
    kmode = 'fixed' if a.knots == 'refresh' else a.knots
    kopt = KnotOptimizer(list(model.layers), mode=kmode, lr=a.knot_lr or a.lr, chart_M=a.chart_M,
                         chart_ema=a.chart_ema, max_step=a.max_step, natural=bool(a.natural))
    if kmode in ('quantile', 'level'):
        kopt.fit_charts({i: x.double() for i, x in layer_inputs(model, Xtr, 8192).items()})
        if a.chart_fixed_first:
            kopt.charts[0].fit(Xtr.double())                      # the first layer sees fixed data
    for l in model.layers:
        l.knots.requires_grad_(kmode != 'fixed')
    model.set_record(kmode in ('quantile', 'level') and a.chart_ema > 0)
    if kmode in ('quantile', 'level') and a.chart_fixed_first:
        model.layers[0].record = False

    lossf = (lambda o, y: F.mse_loss(o, y)) if kind == 'reg' else (lambda o, y: F.cross_entropy(o, y))
    n = Xtr.shape[0]
    bs = min(a.bs, n)
    hist = []
    best = {'val': float('inf'), 'epoch': -1}
    t0 = time.time()
    diverged = None
    key = 'rmse' if kind == 'reg' else 'err'
    lr0, klr0 = a.lr, kopt.lr
    for ep in range(1, a.epochs + 1):
        if a.sched == 'cos':                                      # per-epoch cosine decay to zero
            f = 0.5 * (1 + math.cos(math.pi * (ep - 1) / a.epochs))
            for gr in opt.param_groups:
                gr['lr'] = lr0 * f
            kopt.lr = klr0 * f
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            out = model(Xtr[idx])
            loss = lossf(out, ytr[idx])
            opt.zero_grad(set_to_none=True); kopt.zero_grad()
            loss.backward()
            opt.step(); kopt.step()
            tot += loss.item() if (i == 0) else 0.0
        if not math.isfinite(tot):
            diverged = ep
            break
        if a.knots == 'refresh' and ep % a.refresh_every == 0 and ep <= a.epochs // 2:
            refresh_grid(model, Xtr, a.core_mass, levels=a.refresh_levels)
        if ep % a.eval_every == 0 or ep == 1 or ep == a.epochs:
            tr = evaluate(model, Xtr[:20000], ytr[:20000], kind)
            va = evaluate(model, Xva, yva, kind)
            te = evaluate(model, Xte, yte, kind)
            rec = {'epoch': ep, 'train': tr, 'val': va, 'test': te, 'time': time.time() - t0}
            hist.append(rec)
            if math.isfinite(va[key]) and va[key] < best['val']:
                best = {'val': va[key], 'epoch': ep, 'test': te[key], 'train': tr[key], 'test_all': te}
                if a.save_knots:
                    best['knots'] = [l.knots.detach().cpu().tolist() for l in model.layers]
            if not math.isfinite(va['loss']):
                diverged = ep
                break
            print(f"ep {ep:5d}  train {tr[key]:.5f}  val {va[key]:.5f}  test {te[key]:.5f}  "
                  f"best@{best['epoch']} {best.get('test', float('nan')):.5f}  {time.time() - t0:.0f}s", flush=True)
    res = {'args': vars(a), 'widths': widths, 'best': best, 'hist': hist, 'diverged': diverged,
           'knot_stats': knot_stats(model, Xtr), 'kopt_stats': kopt.stats, 'time': time.time() - t0,
           'final_knots': [l.knots.detach().cpu().tolist() for l in model.layers] if a.save_knots else None}
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        tmp = a.out + '.tmp'
        json.dump(res, open(tmp, 'w'))
        os.replace(tmp, a.out)
    return res


if __name__ == '__main__':
    main()
