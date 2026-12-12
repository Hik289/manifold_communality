"""Figure: KAN benchmark. (a) performance profile over all tasks, (b) aggregate learning curves,
(c) per-task test RMSE of QuantileAdam against Adam on raw knots.  usage: python fig_kan.py ../results/kan"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import style
from analyze_kan import load, complete

style.setup()
C = style.COLOR
R = sys.argv[1] if len(sys.argv) > 1 else '../results/kan'
rows = load(R)
FAMS = [f for f in style.ORDER if sum(f in r for r in rows.values()) >= 0.5 * len(rows)]
rows = complete(rows, FAMS)
T = sorted(rows)
print('tasks', len(T), 'methods', FAMS)
SHORT = {'fixed_unif': 'Uniform grid', 'fixed': 'Quantile grid', 'refresh': 'Grid refresh', 'raw': 'Adam, raw',
         'width': 'Adam, log-gaps', 'quantile': 'QuantileAdam'}
LW = {f: (1.7 if f == 'quantile' else 1.0) for f in FAMS}
Z = {f: (4 if f == 'quantile' else 2) for f in FAMS}
W, H = style.FULL, 1.88

fig, axes = plt.subplots(1, 3, figsize=(W, H), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.0]))

# (a) performance profile: fraction of tasks on which a method is within a factor tau of the best method
ax = axes[0]
E = np.array([[rows[t][f]['test'] for f in FAMS] for t in T])
Rr = E / E.min(1, keepdims=True)
taus = np.exp(np.linspace(0, np.log(4), 600))
for i, f in enumerate(FAMS):
    prof = [(Rr[:, i] <= tau).mean() for tau in taus]
    ax.plot(taus, prof, color=C[f], lw=LW[f], zorder=Z[f])
ax.set_xscale('log')
ax.set_xticks([1, 1.5, 2, 3, 4]); ax.set_xticklabels(['1', '1.5', '2', '3', '4']); ax.minorticks_off()
ax.set_xlim(1, 4); ax.set_ylim(0, 1.02)
ax.set_xlabel(r'test RMSE within a factor $\tau$ of the best')
ax.set_ylabel('fraction of tasks')
style.panel_label(ax, f'(a) Performance profile')

# (b) geometric mean over tasks of the test RMSE relative to the selected RMSE of the uniform grid
ax = axes[1]
for f in FAMS:
    curves = []
    for t in T:
        h = rows[t][f]['hist']
        ref = rows[t]['fixed_unif']['test']
        ep = np.array([e['epoch'] for e in h])
        y = np.array([e['test']['rmse'] for e in h]) / ref
        curves.append((ep, y))
    L = min(len(c[0]) for c in curves)
    ep = curves[0][0][:L]
    G = np.exp(np.mean([np.log(np.maximum(c[1][:L], 1e-12)) for c in curves], axis=0))
    ax.plot(ep, G, color=C[f], lw=LW[f], zorder=Z[f])
ax.set_yscale('log')
ax.set_xlim(0, 2000); ax.set_xticks([0, 500, 1000, 1500, 2000])
ax.set_ylim(0.6, 6)
ax.set_yticks([0.7, 1, 2, 4]); ax.set_yticklabels(['0.7', '1', '2', '4']); ax.yaxis.set_minor_locator(plt.NullLocator())
ax.set_xlabel('epoch'); ax.set_ylabel('test RMSE / uniform grid')
ax.axhline(1.0, color='#999999', lw=0.5, ls='--', zorder=1)
style.panel_label(ax, '(b) Learning curves')

# (c) final knots of the spline on input 0 of one network, raw Adam and QuantileAdam at their selected step sizes
ax = axes[2]
import glob, json
TASK, TNAME = 'F_I.44.4', 'Feynman I.44.4'


def run_file(task, fam):
    lr = float(rows[task][fam]['lr'])
    for fn in sorted(glob.glob(f'{R}/{task}/{fam}_*.json')):
        r = json.load(open(fn))
        if r.get('best') and abs(float(r['args']['knot_lr']) - lr) < 1e-12:
            return r
    raise FileNotFoundError(task, fam)


def stacks(k, tol=1e-3):
    out = []
    for v in k:
        if out and v - out[-1][0] < tol:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((v, 1))
    return out


XL, XR = -1.35, 1.62
ax.fill_between([-1, 1], 0, 0.30, color='#ececec', lw=0, zorder=1)
ax.plot([XL, -1, -1, 1, 1, XR], [0, 0, 0.30, 0.30, 0, 0], color='#b5b5b5', lw=0.6, zorder=1)
ax.text(0, 0.15, 'inputs', ha='center', va='center', fontsize=6.3, color='#8a8a8a')
for fam, y, lab in [('raw', 0.83, 'Adam, raw'), ('quantile', 0.55, 'QuantileAdam')]:
    k = np.array(run_file(TASK, fam)['final_knots'][0])[0]
    ax.plot([XL, XR], [y, y], color='#d4d4d4', lw=0.5, zorder=2)
    for p, m in stacks(k):
        ax.plot([p, p], [y - 0.05, y + 0.05], color=C[fam], lw=1.0 if m == 1 else 1.7, zorder=3, solid_capstyle='butt')
        if m > 1:
            ax.plot(p, y + 0.085, marker='v', ms=3.0, color=C[fam], zorder=4)
            ax.text(p, y + 0.115, f'\u00d7{m}', ha='center', va='bottom', fontsize=6.0, color=C[fam])
    empty = sum(max(min(b, 1.0) - max(a, -1.0), 0.0) < 2e-4 for a, b in zip(k[:-1], k[1:]))
    ax.text(XL, y - 0.085, lab, ha='left', va='top', fontsize=6.2, color=C[fam])
    ax.text(XR, y - 0.085, f'{empty} empty', ha='right', va='top', fontsize=6.2, color=C[fam])
    print(TASK, fam, np.round(k, 3), 'empty', empty)
for xb in (-1.0, 1.0):
    ax.plot([xb, xb], [0.30, 0.97], color='#b5b5b5', lw=0.6, ls=(0, (2, 2)), zorder=1)
ax.set_xlim(XL, XR); ax.set_ylim(0, 1.0)
ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.grid(False)
ax.set_xticks([-1, 0, 1]); ax.set_xlabel('first-layer input $x$')
style.panel_label(ax, f'(c) Final knots, {TNAME}')

handles = [Line2D([], [], color=C[f], lw=LW[f] + 0.3, label=SHORT[f]) for f in FAMS]
fig.legend(handles=handles, loc='upper center', ncol=len(FAMS), fontsize=7, handlelength=1.6, columnspacing=1.3,
           bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
RECT = (0, 0, 1, 0.9)
fig.tight_layout(w_pad=1.0, rect=RECT)
style.fit_and_save(fig, 'fig_kan', W, H, relayout=lambda f: f.tight_layout(w_pad=1.0, rect=RECT))
print('saved')
