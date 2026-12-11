"""Figure: theory in action (conditioning, equivariance, separation). Data from fisher_kappa.py and
code/theory_exp.py (cutpoints.json, tail.json)."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import style

style.setup()
C = style.COLOR
kap = json.load(open('data/fisher_kappa.json'))
cut = json.load(open('data/cutpoints.json'))
tail = json.load(open('data/tail.json'))

fig, axes = plt.subplots(1, 4, figsize=(style.FULL, 1.75))

# (a) conditioning of the Jacobi-normalized Fisher matrix at equal masses
ax = axes[0]
Ks = [2, 4, 8, 16, 32, 64, 128]
ax.plot(Ks, [kap[f'uniform|{K}']['raw'] for K in Ks], '-o', ms=2.5, color=C['raw'], label='raw (any law)', clip_on=False)
for law, ls in [('uniform', '-'), ('normal', '--'), ('cauchy', ':')]:
    ax.plot(Ks, [kap[f'{law}|{K}']['loggap'] for K in Ks], ls, marker='s', ms=2.2, color=C['width'],
            label=f'log-gap ({law})')
ax.plot(Ks, [kap[f'uniform|{K}']['quantile'] for K in Ks], '-o', ms=2.5, color=C['quantile'], label='quantile (any law)', clip_on=False)
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.set_xlabel('number of thresholds $K$'); ax.set_ylabel(r'$\kappa$ after diagonal scaling')
ax.set_ylim(0.5, 3e7)
style.panel_label(ax, '(a) Fisher conditioning')
kw = dict(fontsize=6, va='center')
ax.text(128 * 1.12, kap['cauchy|128']['loggap'], 'log-gap,\nCauchy', color=C['width'], **kw)
ax.text(128 * 1.12, kap['uniform|128']['raw'] * 1.6, 'raw', color=C['raw'], **kw)
ax.text(128 * 1.12, kap['normal|128']['loggap'] * 0.9, 'log-gap,\nnormal\n& unif.', color=C['width'], **kw)
ax.text(128 * 1.12, 1.0, 'quantile', color=C['quantile'], **kw)
ax.set_xlim(1.7, 128)
ax.set_xticks([2, 8, 32, 128]); ax.set_xticklabels(['2', '8', '32', '128'])

# (b) equivariance: final KL vs step size for K=16 cutpoints, one curve per latent law
ax = axes[1]
lrs = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
laws = ['uniform', 'normal', 'normal_0.01', 'normal_100', 'lognormal', 'cauchy', 'pareto']
K = 16
def final(key):
    v = np.array(cut[key], float)
    v = v[np.isfinite(v)]
    return np.mean(v[-20:]) if len(v) else np.nan
for law in laws:
    ax.plot(lrs, [final(f'{K}|{law}|raw|{lr}') for lr in lrs], '-', lw=0.8, color=C['raw'], alpha=0.75)
    ax.plot(lrs, [final(f'{K}|{law}|width|{lr}') for lr in lrs], '-', lw=0.8, color=C['width'], alpha=0.75)
for law in laws:
    ax.plot(lrs, [final(f'{K}|{law}|quantile|{lr}') for lr in lrs], '-', lw=1.6, color=C['quantile'])
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel(r'step size $\eta$'); ax.set_ylabel('final KL to target masses')
style.panel_label(ax, '(b) Seven latent laws')
ax.set_ylim(3e-5, 3e3)
ax.legend(handles=[Line2D([], [], color=C['raw'], lw=0.8, label='raw'),
                   Line2D([], [], color=C['width'], lw=0.8, label='log-gap')],
          loc='upper left', fontsize=5.8, handlelength=1.3, borderaxespad=0.15, labelspacing=0.25, frameon=False)
ax.text(3.2e-3, 8.5e-5, 'quantile (all 7 laws)', color=C['quantile'], fontsize=6, ha='left', va='center')

# (c) separation: steps to reach the level 1 - delta of a Pareto(1.5) law
ax = axes[2]
ds = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
for m, lab in [('raw', 'raw $=$ log-gap ($K{=}1$)'), ('quantile', 'quantile')]:
    xs = [d for d in ds if tail.get(f'{m}|{d}')]
    ys = [tail[f'{m}|{d}'] for d in xs]
    ax.plot(xs, ys, '-o', ms=2.5, color=C[m], label=lab)
miss = [d for d in ds if not tail.get(f'raw|{d}')]
if miss:
    ax.plot(miss, [2e4] * len(miss), marker='^', ls='none', ms=3.5, color=C['raw'], clip_on=False)
    ax.annotate('not reached\nin $2{\\cdot}10^4$ steps', (miss[0], 2e4), xytext=(2.2e-4, 1.6e3), textcoords='data',
                fontsize=5.8, color=C['raw'], ha='center', va='center',
                arrowprops=dict(arrowstyle='-|>', lw=0.5, color=C['raw'], shrinkA=1, shrinkB=2, mutation_scale=5))
ax.set_xscale('log'); ax.set_yscale('log'); ax.invert_xaxis()
ax.set_xlabel(r'tail level $\delta$'); ax.set_ylabel('steps to reach $Q(1-\\delta)$')
style.panel_label(ax, '(c) Far thresholds')
ax.text(1.1e-1, 2.2e3, 'raw $=$\nlog-gap\n($K{=}1$)', color=C['raw'], fontsize=6, ha='left', va='bottom')
ax.text(2.5e-3, 55, 'quantile', color=C['quantile'], fontsize=6, ha='center', va='top')
ax.set_ylim(20, 3e4)

# (d) KL vs steps for K = 64 cutpoints under a Cauchy latent law (best step size of each method)
ax = axes[3]
K = 64
steps = None
for m in ['width', 'raw', 'quantile']:
    best, bestv = None, np.inf
    for lr in lrs:
        v = final(f'{K}|cauchy|{m}|{lr}')
        if np.isfinite(v) and v < bestv:
            best, bestv = lr, v
    if best is None:
        continue
    y = np.array(cut[f'{K}|cauchy|{m}|{best}'], float)
    x = np.arange(len(y)) * 10
    short = {'raw': 'raw', 'width': 'log-gap', 'quantile': 'quantile'}[m]
    ax.plot(x, y, lw=0.9 if m != 'quantile' else 1.4, color=C[m], label=f'{short} ($\\eta{{=}}${best:g})')
ax.set_yscale('log')
ax.set_xlabel('step'); ax.set_ylabel('KL to target masses')
style.panel_label(ax, '(d) $K=64$, Cauchy law')
ax.set_ylim(3e-4, 4)
ax.set_xticks([0, 1000, 2000, 3000]); ax.set_xticklabels(['0', '1k', '2k', '3k'])
ax.legend(loc='upper right', fontsize=5.8, handlelength=1.4, borderaxespad=0.1)

fig.tight_layout(w_pad=0.6)
style.fit_and_save(fig, 'fig_theory', style.FULL, 1.75, relayout=lambda f: f.tight_layout(w_pad=0.6))
print('saved')
