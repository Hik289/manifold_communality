"""Appendix figures for the KAN benchmark.

fig_kan_knots: final knots of one first-layer spline (input 0) for Adam on raw knots and QuantileAdam, each at the
               knot learning rate selected on validation, on three tasks, over the law of the input.
fig_kan_suites: test RMSE during training per suite (geometric mean over the tasks of the suite, relative to the
               final RMSE of the uniform grid).
usage: python fig_kan_knots.py ../results/kan
"""
import sys, glob, json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import style
from analyze_kan import load, complete

style.setup()
C = style.COLOR
R = sys.argv[1] if len(sys.argv) > 1 else '../results/kan'
FAMS = ['fixed_unif', 'fixed', 'refresh', 'width', 'raw', 'quantile']
rows = complete(load(R), FAMS)
SHORT = {'fixed_unif': 'Uniform grid', 'fixed': 'Quantile grid', 'refresh': 'Grid refresh', 'raw': 'Adam, raw',
         'width': 'Adam, log-gaps', 'quantile': 'QuantileAdam'}


def run_file(task, fam):
    lr = rows[task][fam]['lr']
    for f in sorted(glob.glob(f'{R}/{task}/{fam}_*.json')):
        r = json.load(open(f))
        if r.get('best') and abs(float(r['args']['knot_lr']) - float(lr)) < 1e-12:
            return r
    raise FileNotFoundError(task, fam)


def mass(a, b, design):
    """law of the (scaled) input between a and b"""
    if design == 'unif':
        lo, hi = max(a, -1.0), min(b, 1.0)
        return max(hi - lo, 0.0) / 2.0
    Phi = lambda x: 0.5 * (1 + math.erf(x / (0.5 * math.sqrt(2))))
    return Phi(b) - Phi(a)


def groups(k, tol=1e-3):
    """coincident knots (closer than tol, i.e. stacked by the projection): list of (position, multiplicity)"""
    out = []
    for v in k:
        if out and v - out[-1][0] < tol:
            p, m = out[-1]
            out[-1] = ((p * m + v) / (m + 1), m + 1)
        else:
            out.append((v, 1))
    return out


TASKS = [('F_III.17.37', 'unif', 'Feynman III.17.37', None),
         ('S_lpmv_m_2', 'unif', 'Associated Legendre, $m=2$', None),
         ('T_multi4_unif', 'unif', 'Four-term synthetic function', None)]
W, H = style.FULL, 1.72
fig, axes = plt.subplots(1, 3, figsize=(W, H))
for ax, (task, design, title, feats) in zip(axes, TASKS):
    xs = np.linspace(-1.6, 1.6, 600)
    if design == 'unif':
        dens = np.where(np.abs(xs) <= 1, 0.5, 0.0)
    else:
        dens = np.exp(-xs ** 2 / (2 * 0.25)) / math.sqrt(2 * math.pi * 0.25)
    dens = dens / dens.max() * 0.36
    ax.fill_between(xs, 0, dens, color='#e8e8e8', lw=0, zorder=1)
    ax.plot(xs, dens, color='#b5b5b5', lw=0.6, zorder=1)
    if design == 'unif':
        for xb in (-1.0, 1.0):
            ax.plot([xb, xb], [0.36, 0.95], color='#b5b5b5', lw=0.6, ls=(0, (2, 2)), zorder=1)
    if feats:
        for x0 in feats:
            ax.axvline(x0, color='#c0392b', lw=0.6, ls=(0, (3, 2)), zorder=1)
    info = []
    for fam, y in [('raw', 0.80), ('quantile', 0.55)]:
        r = run_file(task, fam)
        k = np.array(r['final_knots'][0])[0]
        ax.plot([-1.6, 1.6], [y, y], color='#d0d0d0', lw=0.5, zorder=2)
        for p, m in groups(k):
            ax.plot([p, p], [y - 0.045, y + 0.045], color=C[fam], lw=1.1 if m == 1 else 1.6, zorder=3,
                    solid_capstyle='butt')
            if m > 1:
                ax.plot(p, y + 0.075, marker='v', ms=3.2, color=C[fam], zorder=4)
                ax.text(p, y + 0.105, f'×{m}', ha='center', va='bottom', fontsize=6, color=C[fam])
        empty = sum(mass(a, b, design) < 1e-4 for a, b in zip(k[:-1], k[1:]))
        rel = r['best']['test'] / rows[task]['fixed_unif']['test']
        info.append((fam, y, empty, rel))
        print(task, fam, 'lr', r['args']['knot_lr'], 'knots', np.round(k, 3), 'empty', empty, 'rel', round(rel, 3))
    for fam, y, empty, rel in info:
        ax.text(1.62, y, f'{empty} empty\nrel. RMSE {rel:.2f}', ha='left', va='center', fontsize=5.8, color=C[fam],
                linespacing=1.0)
    ax.set_xlim(-1.6, 2.35)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.grid(False)
    ax.set_xticks([-1, 0, 1])
    ax.set_xlabel('input $x$ (scaled)')
    style.panel_label(ax, title)
handles = [Line2D([], [], color=C['raw'], lw=1.4, label='Adam, raw (top rail)'),
           Line2D([], [], color=C['quantile'], lw=1.4, label='QuantileAdam (bottom rail)'),
           Line2D([], [], color='#b5b5b5', lw=4, alpha=0.5, label='law of the input')]
fig.legend(handles=handles, loc='upper center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1,
           handlelength=1.8, columnspacing=1.4)
RECT = (0, 0, 1, 0.88)
fig.tight_layout(w_pad=1.2, rect=RECT)
style.fit_and_save(fig, 'fig_kan_knots', W, H, relayout=lambda f: f.tight_layout(w_pad=1.2, rect=RECT))

# ------------------------------------------------------------------ per-suite learning curves
SUITES = [('F_', '(a) Feynman equations (24)'), ('S_', '(b) Special functions (15)'), ('T_', '(c) Synthetic functions (12)')]
LW = {f: (1.6 if f == 'quantile' else 0.95) for f in FAMS}
W2, H2 = style.FULL, 1.85
fig, axes = plt.subplots(1, 3, figsize=(W2, H2))
for ax, (pre, title) in zip(axes, SUITES):
    ts = [t for t in sorted(rows) if t.startswith(pre)]
    for f in FAMS:
        curves = []
        for t in ts:
            h = rows[t][f]['hist']
            ref = rows[t]['fixed_unif']['test']
            curves.append((np.array([e['epoch'] for e in h]), np.array([e['test']['rmse'] for e in h]) / ref))
        L = min(len(c[0]) for c in curves)
        G = np.exp(np.mean([np.log(np.maximum(c[1][:L], 1e-12)) for c in curves], axis=0))
        ax.plot(curves[0][0][:L], G, color=C[f], lw=LW[f], zorder=4 if f == 'quantile' else 2)
        print(pre, f, 'final', round(float(G[-1]), 3))
    ax.set_yscale('log')
    ax.set_xlim(0, 2000); ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_ylim(0.35, 8)
    ax.set_yticks([0.5, 1, 2, 4]); ax.set_yticklabels(['0.5', '1', '2', '4']); ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.axhline(1.0, color='#999999', lw=0.5, ls='--', zorder=1)
    ax.set_xlabel('epoch')
    if pre == 'F_':
        ax.set_ylabel('test RMSE / uniform grid')
    style.panel_label(ax, title)
handles = [Line2D([], [], color=C[f], lw=LW[f] + 0.3, label=SHORT[f]) for f in FAMS]
fig.legend(handles=handles, loc='upper center', ncol=len(FAMS), fontsize=7, handlelength=1.6, columnspacing=1.3,
           bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
RECT = (0, 0, 1, 0.9)
fig.tight_layout(w_pad=1.0, rect=RECT)
style.fit_and_save(fig, 'fig_kan_suites', W2, H2, relayout=lambda f: f.tight_layout(w_pad=1.0, rect=RECT))
print('saved')
