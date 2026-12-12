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
W, H = style.FULL, 1.95

fig, axes = plt.subplots(1, 3, figsize=(W, H), gridspec_kw=dict(width_ratios=[1.0, 1.0, 0.92]))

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

# (c) per task: QuantileAdam against Adam on raw knots, both relative to the uniform grid
ax = axes[2]
MK = [('F_', 'o', 'Feynman'), ('S_', 's', 'special'), ('T_', '^', 'synthetic')]
xs, ys = [], []
for pre, mk, lab in MK:
    ts = [t for t in T if t.startswith(pre)]
    if not ts:
        continue
    x = np.array([rows[t]['raw']['test'] / rows[t]['fixed_unif']['test'] for t in ts])
    y = np.array([rows[t]['quantile']['test'] / rows[t]['fixed_unif']['test'] for t in ts])
    xs += list(x); ys += list(y)
    ax.scatter(x, y, s=11, marker=mk, facecolor='none' if mk != 'o' else C['quantile'], edgecolor=C['quantile'],
               lw=0.7, alpha=0.85, zorder=3, label=lab)
xs, ys = np.array(xs), np.array(ys)
lo = min(xs.min(), ys.min()) / 1.25
hi = max(xs.max(), ys.max()) * 1.25
g = np.geomspace(lo, hi, 50)
ax.fill_between(g, g / 1.03, g * 1.03, color='#d9d9d9', lw=0, zorder=1)
ax.plot(g, g, color='#777777', lw=0.6, zorder=2)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_aspect('equal', adjustable='box')
tk = [v for v in [0.125, 0.25, 0.5, 1, 2, 4, 8] if lo <= v <= hi]
tl = [('%g' % v) for v in tk]
tkx = [v for v in tk if v >= 0.25]
ax.set_xticks(tkx); ax.set_xticklabels([('%g' % v) for v in tkx]); ax.set_yticks(tk); ax.set_yticklabels(tl)
ax.xaxis.set_minor_locator(plt.NullLocator()); ax.yaxis.set_minor_locator(plt.NullLocator())
ax.set_xlabel('Adam, raw / uniform grid'); ax.set_ylabel('QuantileAdam / uniform grid')
nb, nw = int((ys < xs / 1.03).sum()), int((ys > xs * 1.03).sum())
ax.text(0.97, 0.05, f'QuantileAdam better\nby >3%: {nb} tasks', transform=ax.transAxes, ha='right', va='bottom',
        fontsize=6.2, color=C['quantile'])
ax.text(0.04, 0.96, f'worse by >3%: {nw}', transform=ax.transAxes, ha='left', va='top', fontsize=6.2, color='#555555')
ax.legend(loc='lower right', bbox_to_anchor=(1.0, 0.17), fontsize=5.8, handletextpad=0.2, borderaxespad=0.2,
          labelspacing=0.15, markerscale=0.9, frameon=False)
style.panel_label(ax, '(c) Per task')

handles = [Line2D([], [], color=C[f], lw=LW[f] + 0.3, label=SHORT[f]) for f in FAMS]
fig.legend(handles=handles, loc='upper center', ncol=len(FAMS), fontsize=7, handlelength=1.6, columnspacing=1.3,
           bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
RECT = (0, 0, 1, 0.9)
fig.tight_layout(w_pad=1.0, rect=RECT)
style.fit_and_save(fig, 'fig_kan', W, H, relayout=lambda f: f.tight_layout(w_pad=1.0, rect=RECT))
print(f'QA better than raw by >3% on {nb}, worse on {nw} of {len(xs)}')
print('saved')
