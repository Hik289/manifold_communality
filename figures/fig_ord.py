"""Figure: ordinal regression on Kin8nm as the number of classes grows.
(a) excess test NLL of Adam on raw cutpoints and on log-gaps over QuantileAdam, (b) epoch of the best validation NLL.
usage: python fig_ord.py ../results/ordinal"""
import sys
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import style
from analyze_ord import load

style.setup()
C = style.COLOR
R = sys.argv[1] if len(sys.argv) > 1 else '../results/ordinal'
rows = load(R)
FAMS = ['raw', 'width', 'quantile']
SHORT = {'raw': 'Adam, raw', 'width': 'Adam, log-gaps', 'quantile': 'QuantileAdam'}
Cs = sorted(c for (t, c) in rows if t == 'kin8nm' and all(f in rows[('kin8nm', c)] for f in FAMS))
print('class counts', Cs)
W, H = style.COL, 1.80


def xaxis(ax):
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(FixedLocator([10, 100, 1000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(['10', '100', '1000'])
    ax.set_xlim(8, 1250)
    ax.set_xlabel('number of classes $C$', labelpad=1.5)


def draw(fig):
    fig.clf()
    axes = fig.subplots(1, 2)
    ax = axes[0]
    ax.axhspan(-3, 3, color='#ececec', zorder=0, lw=0)
    ax.text(1150, -1.9, r'$\pm3\%$ band', fontsize=6, color='#8a8a8a', va='center', ha='right')
    ax.axhline(0, color=C['quantile'], lw=1.5, zorder=2)
    for f in ['raw', 'width']:
        y = [100 * (rows[('kin8nm', c)][f]['te'] / rows[('kin8nm', c)]['quantile']['te'] - 1) for c in Cs]
        ax.plot(Cs, y, 'o-', color=C[f], ms=2.8, lw=1.15, zorder=3)
    xaxis(ax)
    ax.set_ylim(-4, 17.5)
    ax.set_ylabel(r'excess test NLL (%)', labelpad=1.5)
    style.panel_label(ax, '(a) Gap to QuantileAdam')
    ax = axes[1]
    for f in FAMS:
        y = [rows[('kin8nm', c)][f]['ep'] for c in Cs]
        ax.plot(Cs, y, 'o-', color=C[f], ms=2.8, lw=1.5 if f == 'quantile' else 1.15, zorder=3 if f == 'quantile' else 2)
    xaxis(ax)
    ax.set_ylim(0, 1750)
    ax.set_ylabel('best epoch', labelpad=1.5)
    style.panel_label(ax, '(b) Epochs to best')
    handles = [plt.Line2D([], [], color=C[f], marker='o', ms=2.8, lw=1.5 if f == 'quantile' else 1.15) for f in FAMS]
    fig.legend(handles, [SHORT[f] for f in FAMS], loc='upper center', ncol=3, fontsize=6.6, handlelength=1.6,
               columnspacing=1.2, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.0)
    fig.tight_layout(w_pad=0.9, rect=(0, 0, 1, 0.915))


fig = plt.figure(figsize=(W, H))
draw(fig)
for f in ['raw', 'width']:
    print(f, ['%.1f' % (100 * (rows[('kin8nm', c)][f]['te'] / rows[('kin8nm', c)]['quantile']['te'] - 1)) for c in Cs])
style.fit_and_save(fig, 'fig_ord', W, H, relayout=draw)
print('saved')
