"""Figure 1: thresholds, masses and quantile coordinates; one step of Adam in raw and in quantile coordinates."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy import stats
import style

style.setup()
C = style.COLOR
law = stats.gamma(a=2.0)
K = 7
lev = np.arange(1, K + 1) / (K + 1)
t = law.ppf(lev)
xs = np.linspace(0, 8, 600)
TINT = ['#e7f3ea', '#cfe7d6']

fig = plt.figure(figsize=(style.FULL, 1.95))
gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.35], wspace=0.32)

# ------------------------------------------------------------------ (a) thresholds on the data law
ax = fig.add_subplot(gs[0])
edges = np.concatenate([[0], t, [8]])
for i in range(K + 1):
    sel = (xs >= edges[i]) & (xs <= edges[i + 1])
    ax.fill_between(xs[sel], 0, law.pdf(xs[sel]), color=TINT[i % 2], lw=0)
ax.plot(xs, law.pdf(xs), color='#333333', lw=1.0)
for j, tj in enumerate(t):
    ax.plot([tj, tj], [0, law.pdf(tj)], color=C['quantile'], lw=0.9)
    ax.plot(tj, 0, marker='|', color=C['quantile'], ms=6, mew=1.2, clip_on=False)
ax.text(t[0], law.pdf(t[0]) + 0.03, r'$t_1$', fontsize=7, ha='center', color=C['quantile'])
ax.text(t[-1], law.pdf(t[-1]) + 0.05, r'$t_K$', fontsize=7, ha='center', color=C['quantile'])
ax.text(0.5 * (t[5] + t[6]), 0.035, r'$m_6$', fontsize=7, ha='center', color='#333333')
ax.text(5.2, 0.035, r'$m_K$', fontsize=7, ha='center', color='#333333')
ax.text(7.9, 0.33, r'data law $P$', fontsize=7, ha='right', color='#333333')
ax.text(7.9, 0.27, 'equal masses\n' + r'$m_i=\frac{1}{K+1}$', fontsize=6.3, ha='right', va='top', color='#555555')
ax.set_xlim(0, 8); ax.set_ylim(0, 0.42)
ax.set_yticks([]); ax.set_xlabel(r'threshold position $x$')
ax.spines['left'].set_visible(False)
ax.grid(False)
style.panel_label(ax, '(a) Thresholds split the data')

# ------------------------------------------------------------------ (b) the chart: levels and masses
ax = fig.add_subplot(gs[1])
ax.plot(xs, law.cdf(xs), color='#333333', lw=1.0)
for j, tj in enumerate(t):
    u = law.cdf(tj)
    ax.plot([tj, tj], [0, u], color=C['quantile'], lw=0.5, ls=(0, (2, 1.5)))
    ax.plot([tj, 8.25], [u, u], color=C['quantile'], lw=0.5, ls=(0, (2, 1.5)), clip_on=False)
ub = np.concatenate([[0], lev, [1]])
for i in range(K + 1):
    ax.add_patch(Rectangle((8.3, ub[i]), 0.55, ub[i + 1] - ub[i], facecolor=TINT[i % 2],
                           edgecolor='white', lw=0.6, clip_on=False))
ax.text(9.0, 0.5 * ub[1], r'$m_0$', fontsize=6.5, va='center', ha='left')
ax.text(9.0, 0.5 * (ub[-2] + 1), r'$m_K$', fontsize=6.5, va='center', ha='left')
ax.text(9.0, 0.5, r'$s=\mathrm{clr}(m)$', fontsize=6.5, va='center', ha='left', rotation=90)
ax.text(3.2, 0.42, r'$F(x)$', fontsize=7, color='#333333')
ax.text(7.9, 0.06, r'$u_j=F(t_j)$', fontsize=6.5, ha='right', color='#555555')
ax.set_xlim(0, 8); ax.set_ylim(0, 1.0)
ax.set_xticks([0, 2, 4, 6, 8]); ax.set_yticks([0, 0.5, 1])
ax.set_xlabel(r'threshold position $x$')
ax.grid(False)
style.panel_label(ax, '(b) Masses under the chart $F$')

# ------------------------------------------------------------------ (c) one step in two geometries
ax = fig.add_subplot(gs[2])
ax.set_xlim(0, 8); ax.set_ylim(-0.1, 2.45)
ax.set_yticks([]); ax.grid(False)
ax.spines['left'].set_visible(False)
ax.set_xlabel(r'threshold position $x$')
eta = 0.45
d = np.array([+1, -1, +1, -1, 0, 0, +1])             # Adam directions: two pairs pulled together, last knot out
y_raw, y_q = 1.72, 0.52
for y0, m, title in [(y_raw, 'raw', r'Adam on raw $t$: steps of $\eta$ in $x$'),
                     (y_q, 'quantile', r'QuantileAdam: each mass changes by at most $e^{\pm2\eta}$')]:
    ax.plot([0, 8], [y0, y0], color='#c8c8c8', lw=0.6)
    ax.text(0.0, y0 + 0.5, title, fontsize=6.6, ha='left', va='center', color=C[m])
    if m == 'raw':
        tn = t + eta * d
    else:
        mass = np.diff(np.concatenate([[0], lev, [1]]))
        sm = np.log(mass)
        sm[1] -= 2 * eta; sm[3] -= 2 * eta              # the pulled-together pairs: their masses shrink
        sm[0] += 0.5 * eta; sm[2] += 0.5 * eta; sm[4] += 0.5 * eta
        sm[7] -= 2.5 * eta                               # the tail mass shrinks: the last knot moves far out
        mm = np.exp(sm) / np.exp(sm).sum()
        tn = law.ppf(np.cumsum(mm)[:-1])
    order_bad = np.diff(tn) <= 0
    for j in range(K):
        ax.plot(t[j], y0, marker='o', ms=3.0, color='white', mec=C[m], mew=0.8, zorder=3)
        bad = (j < K - 1 and order_bad[j]) or (j > 0 and order_bad[j - 1])
        col = '#c0392b' if bad else C[m]
        ax.plot(tn[j], y0, marker='o', ms=3.0, color=col, zorder=4)
        if abs(tn[j] - t[j]) > 1e-3:
            lift = 0.16 + 0.12 * (j % 2)
            ax.add_patch(FancyArrowPatch((t[j], y0 + lift), (tn[j], y0 + lift), arrowstyle='-|>', mutation_scale=5,
                                         lw=0.6, color=col, shrinkA=0, shrinkB=0))
ax.text(1.1, y_raw - 0.24, 'order broken', fontsize=6, color='#c0392b', ha='center', va='top')
ax.text(t[-1] + 0.5 * eta, y_raw - 0.24, 'tail step tiny\nrelative to gap', fontsize=6, color='#666666', ha='center', va='top')
ax.text(1.15, y_q - 0.24, 'gaps shrink, never cross', fontsize=6, color='#666666', ha='center', va='top')
ax.text(6.6, y_q - 0.24, 'tail knot reaches far', fontsize=6, color='#666666', ha='center', va='top')
style.panel_label(ax, '(c) One step, two geometries')

style.fit_and_save(fig, 'fig_method', style.FULL, 1.95)
print('saved')
