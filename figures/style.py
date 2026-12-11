"""Shared plotting style for all data figures (Times/STIX, exact print widths)."""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt

COL = 3.25      # ICML column width (in)
FULL = 6.75     # ICML text width (in)

NAME = {
    'quantile': 'QuantileAdam (ours)',
    'raw': 'Adam on raw knots',
    'width': 'Adam on log-gaps',
    'refresh': 'Grid refresh',
    'fixed': 'Fixed quantile grid',
    'fixed_unif': 'Fixed uniform grid',
}
MPL_NAME = dict(NAME)
COLOR = {
    'quantile': '#0b8a3c', 'raw': '#2f6fd0', 'width': '#e09f3e', 'refresh': '#8e5ab5',
    'fixed': '#7a7a7a', 'fixed_unif': '#b0b0b0',
}
ORDER = ['fixed_unif', 'fixed', 'refresh', 'width', 'raw', 'quantile']


def setup():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'TeX Gyre Termes', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.2, 'legend.frameon': False,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.01, 'pdf.fonttype': 42,
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
    })


def panel_label(ax, s):
    ax.set_title(s, loc='left', fontweight='bold', pad=3)


def fit_and_save(fig, stem, width, height, relayout=None, tol=5e-4, iters=14, dpi=200):
    """Resize the canvas until the tight bounding box of the drawing is width x height inches (the size at
    which the paper includes the figure), so that it is placed at scale one and its fonts print at their
    nominal size; then save ../figures/<stem>.pdf and .png."""
    pad = mpl.rcParams['savefig.pad_inches']
    w, h = fig.get_size_inches()
    for _ in range(iters):
        fig.set_size_inches(w, h)
        if relayout is not None:
            relayout(fig)
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        bw, bh = bb.width + 2 * pad, bb.height + 2 * pad
        if abs(bw - width) < tol and abs(bh - height) < tol:
            break
        w += width - bw
        h += height - bh
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'), exist_ok=True)
    fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', f'{stem}.pdf'))
    fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', f'{stem}.png'), dpi=dpi)
    return bw, bh
