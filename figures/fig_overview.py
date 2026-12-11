"""Figure 1 of the paper and the README overview: writes out/fig_overview.tex (TikZ), compiles it to
figures/out/fig_overview.pdf and, with --png, rasterizes it to assets/quantileadam_overview.png (3400 px wide).

Top row: one iteration on a group of K = 5 thresholds (current thresholds, (1) quantile gradient, (2) Adam moments
in quantile coordinates, (3) multiplicative step on the masses, (4) thresholds back through the quantile function),
with the next-iteration loop.
Bottom row: (a) one step of Adam on raw thresholds against one step of QuantileAdam from the same thresholds,
(b) condition number of the Fisher matrix after diagonal scaling at equal masses, (c) equivariance under an
increasing change of variables.
Every curve is exact: a Gamma(2, 1) law in the top row, a log-logistic law with shape 1.5 in (a), cot^2(pi/(2K+2))
and K + 1 in (b), a standard normal X and phi = exp in (c).

    python3 fig_overview.py          # figures/out/fig_overview.pdf
    python3 fig_overview.py --png    # also assets/quantileadam_overview.png
"""
import math, os, random, shutil, subprocess, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []
def e(s): OUT.append(s)
def f(x): return f'{x:.2f}'

# ---------------------------------------------------------------- palette: (tile dark, tile light, stroke, panel bg)
COL = {
    'blue':   ('3F76BA', 'BBD2EE', '2B5A97', 'F0F5FB'),
    'orange': ('E4893B', 'F8D6B6', 'B5621B', 'FDF5EC'),
    'green':  ('3E9A66', 'C2E4CD', '1F7A45', 'EEF7F1'),
    'purple': ('8463BC', 'DACEF0', '5E4396', 'F5F1FB'),
    'gray':   ('8A8F98', 'DCDFE4', '5C616A', 'F5F6F8'),
}
RED = 'C0392B'
OURS = '0B8A3C'        # method colours of the data figures (style.py)
RAW = '2F6FD0'
LOGGAP = 'E09F3E'

def tile(x, y, rows, cols, cw, ch, scheme, seed, density=0.42):
    """Matrix or vector glyph with bottom-left corner (x, y), cells cw x ch."""
    dark, light, stroke, _ = COL[scheme]
    rng = random.Random(seed)
    w, h = cols * cw, rows * ch
    for i in range(rows):
        for j in range(cols):
            c = dark if rng.random() < density else light
            e(rf'\fill[fill=c{c}] ({f(x + j * cw)},{f(y + h - (i + 1) * ch)}) rectangle ++({f(cw)},{f(ch)});')
    for j in range(1, cols):
        e(rf'\draw[white, line width=0.5pt] ({f(x + j * cw)},{f(y)}) -- ++(0,{f(h)});')
    for i in range(1, rows):
        e(rf'\draw[white, line width=0.5pt] ({f(x)},{f(y + i * ch)}) -- ++({f(w)},0);')
    e(rf'\draw[c{stroke}, line width=0.55pt] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});')
    return w, h

def panel(x, y, w, h, scheme, title, sub=None, badge=None):
    _, _, stroke, bg = COL[scheme]
    e(rf'\draw[panel, draw=c{stroke}, fill=c{bg}] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});')
    tx, ty = x + 5.5, y + h - 9.4
    if badge is not None:
        e(rf'\node[badge, fill=c{stroke}] at ({f(x + 10.0)},{f(ty + 2.55)}) {{{badge}}};')
        tx = x + 17.4
    e(rf'\node[ttl, text=c{stroke}] (T) at ({f(tx)},{f(ty)}) {{{title}}};')
    if sub:
        e(rf'\node[sub, anchor=base west] at ([xshift=2.4pt]T.base east) {{{sub}}};')

def fbox(x, y, w, h, scheme):
    _, _, stroke, _ = COL[scheme]
    e(rf'\draw[fbox, draw=c{stroke}!50] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});')

def text(x, y, s, style='lab', anchor='center', extra=''):
    e(rf'\node[{style}, anchor={anchor}{extra}] at ({f(x)},{f(y)}) {{{s}}};')

def dot(x, y, color='black', r=1.25):
    e(rf'\fill[{color}] ({f(x)},{f(y)}) circle ({f(r)});')

def ring(x, y, color, r=1.35, lw=0.6):
    e(rf'\filldraw[fill=white, draw={color}, line width={lw}pt] ({f(x)},{f(y)}) circle ({f(r)});')

def polyline(pts):
    return ' -- '.join(f'({f(x)},{f(y)})' for x, y in pts)

def fill_under(xs, ys, y0, color, opacity=1.0):
    pts = [(xs[0], y0)] + list(zip(xs, ys)) + [(xs[-1], y0)]
    e(rf'\fill[{color}, fill opacity={opacity}] {polyline(pts)} -- cycle;')

# ================================================================ canvas
WIDTH, HEIGHT = 487.8, 218.0
e(r'\begin{tikzpicture}[x=1pt, y=1pt]')
e(rf'\useasboundingbox (0,0) rectangle ({f(WIDTH)},{f(HEIGHT)});')

# ---------------------------------------------------------------- top row: one iteration
TY, TH = 114.0, 103.2
PW = [74.0, 112.0, 108.0, 86.0, 86.0]
GAP = (WIDTH - 1.6 - sum(PW)) / 4
PX = [0.8]
for w in PW[:-1]:
    PX.append(PX[-1] + w + GAP)
CH, CW = 3.9, 5.4                  # vector cells: height, width
MID_Y = TY + 59.0                  # centre line of the glyphs
FB_Y, FB_H = TY + 5.0, 31.0        # formula boxes
F1_Y, F2_Y = FB_Y + 21.6, FB_Y + 9.2

K = 5
law = stats.gamma(2.0)
U0 = np.array([0.10, 0.27, 0.45, 0.70, 0.90])          # levels of the current thresholds
T0 = law.ppf(U0)
M0 = np.diff(np.concatenate([[0.0], U0, [1.0]]))       # masses m_0..m_K
D_STEP = np.array([-1.0, 0.6, 1.0, -0.8, 0.4, 1.0])    # a normalized Adam direction d
ETA = 0.45
M1 = M0 * np.exp(-ETA * D_STEP); M1 /= M1.sum()
U1 = np.cumsum(M1)[:-1]
T1 = law.ppf(U1)
XMAX = 5.6                                              # plotted range of the Gamma(2,1) law

def law_curve(x0, y0, w, h, n=160, xmax=XMAX, dist=law):
    xs = np.linspace(0, xmax, n)
    ps = dist.pdf(xs)
    sx, sy = w / xmax, h / ps.max()
    return xs, ps, sx, sy

# P0: current thresholds and the law of X
x0, w0 = PX[0], PW[0]
panel(x0, TY, w0, TH, 'blue', 'Current thresholds')
ax0, ay0, aw0, ah0 = x0 + 6.0, TY + 44.0, w0 - 12.0, 36.0
xs, ps, sx, sy = law_curve(ax0, ay0, aw0, ah0)
edges = np.concatenate([[0.0], T0, [XMAX]])
shade = ['DACEF0', 'C7B6E6']
for i in range(K + 1):
    sel = (xs >= edges[i]) & (xs <= edges[i + 1])
    xx = np.concatenate([[edges[i]], xs[sel], [edges[i + 1]]])
    fill_under(ax0 + sx * xx, ay0 + sy * law.pdf(xx), ay0, f'c{shade[i % 2]}')
e(rf'\draw[c{COL["purple"][2]}, line width=0.9pt] {polyline(zip(ax0 + sx * xs, ay0 + sy * ps))};')
for j, t in enumerate(T0):
    e(rf'\draw[c{COL["blue"][2]}, line width=0.95pt] ({f(ax0 + sx * t)},{f(ay0 - 1.6)}) -- ({f(ax0 + sx * t)},{f(ay0 + sy * law.pdf(t))});')
e(rf'\draw[axis] ({f(ax0 - 1.0)},{f(ay0)}) -- ({f(ax0 + aw0 + 1.0)},{f(ay0)});')
text(ax0 + sx * T0[0], ay0 - 5.2, r'$t_1$', 'dimt')
text(ax0 + sx * T0[-1], ay0 - 5.2, r'$t_K$', 'dimt')
text(ax0 + sx * (T0[1] + T0[3]) / 2, ay0 - 5.2, r'$\cdots$', 'dimt')
text(ax0 + sx * 2.85, ay0 + sy * law.pdf(2.85) + 6.2, r'law of $X$', 'notep', anchor='west')
fbox(x0 + 4.5, FB_Y, w0 - 9.0, FB_H, 'blue')
text(x0 + w0 / 2, F1_Y, r'$m_i=F(t_{i+1})-F(t_i)$', 'fm')
text(x0 + w0 / 2, F2_Y, r'$s=\clr(m)\in\Hy_K$', 'fm')

# P1: quantile gradient
x1, w1 = PX[1], PW[1]
panel(x1, TY, w1, TH, 'orange', 'Quantile gradient', badge=1)
glyphs = [('orange', 11, K, r'$g$', r'$K$'), ('op', r'$\oslash$', 9.0),
          ('purple', 12, K, r'$p(t)$', r'$K$'), ('op', r'$=$', 9.0),
          ('orange', 13, K, r'$h$', r'$K$'), ('arr', r'$\Sigma_{j>i}$', 17.0),
          ('orange', 14, K + 1, r'$H$', r'$K{+}1$'), ('arr', r'$I(m)$', 17.0),
          ('orange', 15, K + 1, r'$\gamma$', r'$K{+}1$')]
total = sum(CW if len(g) == 5 else g[2] for g in glyphs)
xx = x1 + (w1 - total) / 2
for g in glyphs:
    if len(g) == 5:
        scheme, sd, n, lab, dim = g
        y = MID_Y - n * CH / 2
        tile(xx, y, n, 1, CW, CH, scheme, sd)
        text(xx + CW / 2, MID_Y + (K + 1) * CH / 2 + 6.4, lab)
        text(xx + CW / 2, MID_Y - (K + 1) * CH / 2 - 5.0, dim, 'dim')
        xx += CW
    elif g[0] == 'op':
        text(xx + g[2] / 2, MID_Y, g[1], 'op')
        xx += g[2]
    else:
        e(rf'\draw[sarr] ({f(xx + 2.0)},{f(MID_Y)}) -- ({f(xx + g[2] - 2.0)},{f(MID_Y)});')
        text(xx + g[2] / 2, MID_Y + 5.2, g[1], 'tiny')
        xx += g[2]
fbox(x1 + 4.5, FB_Y, w1 - 9.0, FB_H, 'orange')
text(x1 + w1 / 2, F1_Y, r'$h_j=g_j/p(t_j),\quad H_i=\textstyle\sum_{j>i}h_j$', 'fm')
text(x1 + w1 / 2, F2_Y, r'$\gamma=m\odot\bigl(H-\inner{m}{H}\one\bigr)$', 'fm')

# P2: Adam moments in quantile coordinates
x2, w2 = PX[2], PW[2]
panel(x2, TY, w2, TH, 'blue', 'Adam moments in $s$', badge=2)
parts = [('coef', r'$\beta_1$', 8.0), ('tile', ('blue', 21, r'$\mu$'), CW), ('op', r'$+$', 8.0),
         ('coef', r'$(1{-}\beta_1)$', 22.0), ('tile', ('orange', 15, r'$\gamma$'), CW), ('op', r'$=$', 8.0),
         ('tile', ('blue', 23, r"$\mu'$"), CW), ('sp', None, 10.0), ('tile', ('blue', 27, r"$\nu'$"), CW)]
total = sum(p[2] for p in parts)
xx = x2 + (w2 - total) / 2
for kind, val, w in parts:
    if kind == 'coef':
        text(xx + w / 2, MID_Y, val, 'coef')
    elif kind == 'op':
        text(xx + w / 2, MID_Y, val, 'op')
    elif kind == 'tile':
        scheme, sd, lab = val
        tile(xx, MID_Y - (K + 1) * CH / 2, K + 1, 1, CW, CH, scheme, sd)
        text(xx + w / 2, MID_Y + (K + 1) * CH / 2 + 6.4, lab)
    xx += w
text(x2 + w2 / 2, MID_Y - (K + 1) * CH / 2 - 5.0, r'entrywise, in $\mathbb{R}^{K+1}$', 'dim')
fbox(x2 + 4.5, FB_Y, w2 - 9.0, FB_H, 'blue')
text(x2 + w2 / 2, F1_Y, r"$\nu'=\beta_2\nu+(1-\beta_2)\,\gamma^{2}$", 'fm')
text(x2 + w2 / 2, F2_Y, r"$d=\hat\mu'/\bigl(\sqrt{\hat\nu'}+\epsilon\bigr)$", 'fm')

# P3: multiplicative step on the masses
x3, w3 = PX[3], PW[3]
panel(x3, TY, w3, TH, 'green', 'Step on the masses', badge=3)
bw, bh = w3 - 26.0, 6.4
bx = x3 + 17.5
ya, yb = MID_Y + 8.0, MID_Y - 14.4
def mass_bar(y, masses, lab):
    cum = np.concatenate([[0.0], np.cumsum(masses)])
    for i in range(K + 1):
        c = COL['blue'][0] if i % 2 == 0 else COL['blue'][1]
        e(rf'\fill[c{c}] ({f(bx + bw * cum[i])},{f(y)}) rectangle ({f(bx + bw * cum[i + 1])},{f(y + bh)});')
    for i in range(1, K + 1):
        e(rf'\draw[white, line width=0.5pt] ({f(bx + bw * cum[i])},{f(y)}) -- ++(0,{f(bh)});')
    e(rf'\draw[c{COL["blue"][2]}, line width=0.55pt] ({f(bx)},{f(y)}) rectangle ++({f(bw)},{f(bh)});')
    text(bx - 6.6, y + bh / 2, lab)
    return cum
c0 = mass_bar(ya, M0, r'$m$')
c1 = mass_bar(yb, M1, r"$m'$")
for i in range(1, K + 1):
    e(rf'\draw[c{OURS}, line width=0.5pt, dash pattern=on 1.2pt off 0.9pt] ({f(bx + bw * c0[i])},{f(ya)}) -- ({f(bx + bw * c1[i])},{f(yb + bh)});')
text(bx + bw / 2, (ya + yb + bh) / 2 + 0.2, r'$\times e^{-\eta d_i}/Z$', 'tinyg', extra=', fill=cEEF7F1, inner sep=0.8pt')
text(bx + bw / 2, yb - 5.2, r'every mass stays positive', 'notes')
fbox(x3 + 4.5, FB_Y, w3 - 9.0, FB_H, 'green')
text(x3 + w3 / 2, F1_Y, r"$m_i'=m_i\,e^{-\eta d_i}/Z$", 'fm')
text(x3 + w3 / 2, F2_Y, r"$e^{-2C_\beta\eta}\le m_i'/m_i\le e^{2C_\beta\eta}$", 'fm')

# P4: thresholds back through the quantile function
x4, w4 = PX[4], PW[4]
panel(x4, TY, w4, TH, 'green', 'Back to thresholds', badge=4)
ox4, oy4 = x4 + 12.0, TY + 43.5
pw4, ph4 = w4 - 19.0, 37.0
xs4 = np.linspace(0, XMAX, 160)
e(rf'\draw[c{COL["purple"][2]}, line width=0.9pt] {polyline(zip(ox4 + pw4 * xs4 / XMAX, oy4 + ph4 * law.cdf(xs4)))};')
for j in range(K):
    xt, yu = ox4 + pw4 * T1[j] / XMAX, oy4 + ph4 * U1[j]
    e(rf'\draw[c{OURS}!75, line width=0.45pt, dash pattern=on 1.1pt off 0.9pt] ({f(ox4)},{f(yu)}) -- ({f(xt)},{f(yu)}) -- ({f(xt)},{f(oy4)});')
    dot(ox4, yu, f'c{OURS}', 1.05)
    dot(xt, oy4, f'c{COL["blue"][2]}', 1.25)
e(rf'\draw[axis, -{{Stealth[length=2.6pt,width=2.2pt]}}] ({f(ox4)},{f(oy4)}) -- ({f(ox4 + pw4 + 3.5)},{f(oy4)});')
e(rf'\draw[axis, -{{Stealth[length=2.6pt,width=2.2pt]}}] ({f(ox4)},{f(oy4)}) -- ({f(ox4)},{f(oy4 + ph4 + 4.0)});')
text(ox4 - 2.4, oy4 + ph4, r'$1$', 'tick', anchor='east')
text(ox4 - 2.4, oy4 + ph4 * U1[2], r"$u_j'$", 'tick', anchor='east')
text(ox4 + pw4 * T1[2] / XMAX + 0.4, oy4 - 4.6, r"$t_j'$", 'tick')
text(ox4 + pw4 * 3.6 / XMAX, oy4 + ph4 * law.cdf(3.6) - 6.4, r'$F$', 'labp')
fbox(x4 + 4.5, FB_Y, w4 - 9.0, FB_H, 'green')
text(x4 + w4 / 2, F1_Y, r"$t_j'=Q\bigl(\textstyle\sum_{i<j}m_i'\bigr)$", 'fm')
text(x4 + w4 / 2, F2_Y, r"$t_1'<\dots<t_K'$ for every $\eta$", 'fm')

# arrows between the top panels
for k in range(4):
    e(rf'\draw[arr] ({f(PX[k] + PW[k] + 0.5)},{f(MID_Y)}) -- ({f(PX[k + 1] - 0.5)},{f(MID_Y)});')

# next-iteration loop in the gap between the rows
LY = 107.6
e(rf'\draw[c{COL["green"][2]}, line width=0.75pt, -{{Stealth[length=3.6pt,width=3.0pt]}}, rounded corners=3pt] '
  rf'({f(PX[4] + PW[4] / 2)},{f(TY)}) -- ({f(PX[4] + PW[4] / 2)},{f(LY)}) -- ({f(PX[0] + PW[0] / 2)},{f(LY)}) -- ({f(PX[0] + PW[0] / 2)},{f(TY)});')
e(rf'\node[loop] at ({f((PX[0] + PX[4] + PW[4]) / 2)},{f(LY)}) {{next iteration:\ \ $(t,\,\mu,\,\nu)\leftarrow(t^{{\prime}},\,\mu^{{\prime}},\,\nu^{{\prime}})$,\ \ the chart $F$ follows the data}};')

# ---------------------------------------------------------------- bottom row: why quantile coordinates help
BY, BH = 15.0, 86.2
BW = [178.0, 146.0, 150.0]
BGAP = (WIDTH - 1.6 - sum(BW)) / 2
BX = [0.8, 0.8 + BW[0] + BGAP, 0.8 + BW[0] + BW[1] + 2 * BGAP]
BOX_W = 68.0
BOX_Y, BOX_H = BY + 6.0, BH - 23.0

# (a) one step of each method from the same thresholds
xa, wa = BX[0], BW[0]
panel(xa, BY, wa, BH, 'green', '(a) One step from the same thresholds')
lawa = stats.fisk(1.5)                         # log-logistic, shape 1.5: heavy right tail
Ka = 4
Ua = np.arange(1, Ka + 1) / (Ka + 1)
Ta = lawa.ppf(Ua)
ETA_A = 0.5
DIRS = np.array([1, -1, 1, 1])                 # intended direction of each threshold
Traw = Ta + 0.35 * DIRS                        # Adam on raw thresholds: every threshold moves by the same distance
dS = ETA_A * np.array([0.6, -1.0, 1.0, 0.4, -1.0])
Ma = np.exp(dS) / np.exp(dS).sum()
Tq = lawa.ppf(np.cumsum(Ma)[:-1])              # QuantileAdam: masses change by bounded factors
XA = 4.3
gx, gw = xa + 8.0, wa - BOX_W - 17.0
sxa = gw / XA
ya_axis = BY + 49.0
xsa = np.linspace(0, XA, 220)
psa = lawa.pdf(xsa)
sya = 17.0 / psa.max()
fill_under(gx + sxa * xsa, ya_axis + sya * psa, ya_axis, 'cDACEF0')
e(rf'\draw[c{COL["purple"][2]}, line width=0.85pt] {polyline(zip(gx + sxa * xsa, ya_axis + sya * psa))};')
e(rf'\draw[axis] ({f(gx - 1.0)},{f(ya_axis)}) -- ({f(gx + gw + 1.0)},{f(ya_axis)});')
for t in Ta:
    e(rf'\draw[c{COL["blue"][2]}, line width=0.6pt] ({f(gx + sxa * t)},{f(ya_axis - 1.4)}) -- ({f(gx + sxa * t)},{f(ya_axis + sya * lawa.pdf(t))});')
rows = [(BY + 33.5, Traw, RAW, 'raw'), (BY + 15.0, Tq, OURS, 'ours')]
for yr, T1r, colr, lab in rows:
    e(rf'\draw[black!25, line width=0.4pt] ({f(gx - 1.0)},{f(yr)}) -- ({f(gx + gw + 1.0)},{f(yr)});')
    for j in range(Ka):
        xa0, xa1 = gx + sxa * Ta[j], gx + sxa * T1r[j]
        bend = 'bend left=45'
        if abs(xa1 - xa0) > 1.2:
            e(rf'\draw[c{colr}, line width=0.75pt, -{{Stealth[length=2.6pt,width=2.3pt]}}] ({f(xa0)},{f(yr)}) to[{bend}] ({f(xa1)},{f(yr)});')
    for j in range(Ka):
        ring(gx + sxa * Ta[j], yr, f'c{colr}', 1.15, 0.55)
        dot(gx + sxa * T1r[j], yr, f'c{colr}', 1.15)
    text(gx + gw + 1.0, yr - 4.4, lab, 'rowlab', anchor='east', extra=f', text=c{colr}')
# the crossing of Adam on raw thresholds
xc = gx + sxa * (Ta[0] + Ta[1]) / 2
yc = BY + 33.5 + 6.6
e(rf'\draw[c{RED}, line width=0.8pt] ({f(xc - 1.9)},{f(yc - 1.9)}) -- ++(3.8,3.8) ({f(xc - 1.9)},{f(yc + 1.9)}) -- ++(3.8,-3.8);')
fb_ax = xa + wa - BOX_W - 5.0
fbox(fb_ax, BOX_Y, BOX_W, BOX_H, 'green')
cxa = fb_ax + BOX_W / 2
text(cxa, BOX_Y + BOX_H - 8.0, r'\textcolor{c' + RAW + r'}{\textbf{Adam on raw $t$}}', 'note')
text(cxa, BOX_Y + BOX_H - 17.4, r'every $t_j$ moves $\approx\eta$', 'note')
text(cxa, BOX_Y + BOX_H - 25.8, r'\textcolor{c' + RED + r'}{dense $t_j$ cross}', 'note')
text(cxa, BOX_Y + 23.4, r'\textcolor{c' + OURS + r'}{\textbf{\our{}}}', 'note')
text(cxa, BOX_Y + 13.4, r'masses $\times e^{\pm2C_\beta\eta}$', 'note')
text(cxa, BOX_Y + 4.8, r'far $t_j$ move far', 'note')

# (b) conditioning
xb, wb = BX[1], BW[1]
panel(xb, BY, wb, BH, 'blue', '(b) Conditioning', sub='Fisher matrix, equal masses')
pbx, pby = xb + 19.0, BY + 15.0
pbw, pbh = wb - BOX_W - 30.0, 44.0
Ks = 2 ** np.arange(0, 8)
lx = lambda k: pbx + pbw * math.log2(k) / 7.0
ly = lambda v: pby + pbh * math.log10(v) / 4.0
for dec in [0, 1, 2, 3, 4]:
    e(rf'\draw[black!10, line width=0.35pt] ({f(pbx)},{f(ly(10 ** dec))}) -- ({f(pbx + pbw)},{f(ly(10 ** dec))});')
e(rf'\fill[c{OURS}!14] ({f(pbx)},{f(ly(1))}) rectangle ({f(pbx + pbw)},{f(ly(2))});')
raw_k = [1.0 / math.tan(math.pi / (2 * k + 2)) ** 2 for k in Ks]
lg_k = [k + 1.0 for k in Ks]
for vals, colr, mark in [(raw_k, RAW, 'o')]:
    pts = [(lx(k), ly(v)) for k, v in zip(Ks, vals)]
    e(rf'\draw[c{colr}, line width=0.9pt] {polyline(pts)};')
    for x, y in pts:
        dot(x, y, f'c{colr}', 1.1)
pts = [(lx(k), ly(1.0)) for k in Ks]
e(rf'\draw[c{OURS}, line width=1.1pt] {polyline(pts)};')
for x, y in pts:
    dot(x, y, f'c{OURS}', 1.1)
e(rf'\draw[axis] ({f(pbx)},{f(pby)}) -- ({f(pbx + pbw)},{f(pby)});')
e(rf'\draw[axis] ({f(pbx)},{f(pby)}) -- ({f(pbx)},{f(pby + pbh)});')
for k, lab in [(1, '1'), (8, '8'), (64, '64')]:
    e(rf'\draw[black!60, line width=0.4pt] ({f(lx(k))},{f(pby)}) -- ++(0,-1.4);')
    text(lx(k), pby - 4.4, lab, 'tick')
text(pbx + pbw / 2, pby - 10.6, r'thresholds $K$', 'notes')
for dec, lab in [(0, r'$1$'), (2, r'$10^2$'), (4, r'$10^4$')]:
    e(rf'\draw[black!60, line width=0.4pt] ({f(pbx)},{f(ly(10 ** dec))}) -- ++(-1.4,0);')
    text(pbx - 2.2, ly(10 ** dec), lab, 'tick', anchor='east')
text(pbx, pby + pbh + 5.2, r'$\kappa$', 'lab')
text(lx(8) - 1.0, ly(60.0), 'raw', 'linelab', anchor='east', extra=f', text=c{RAW}')
text(lx(128) + 0.6, ly(1.0) + 1.6, 'quantile', 'linelab', anchor='south east', extra=f', text=c{OURS}')
fb_bx = xb + wb - BOX_W - 5.0
fbox(fb_bx, BOX_Y, BOX_W, BOX_H, 'blue')
cxb = fb_bx + BOX_W / 2
text(cxb, BOX_Y + BOX_H - 8.0, r'\textcolor{c' + OURS + r'}{\textbf{quantile coordinates}}', 'note')
text(cxb, BOX_Y + BOX_H - 18.6, r'$\kappa_{\mathrm Q}(m)<2$', 'fm')
text(cxb, BOX_Y + BOX_H - 27.6, r'for every $K$ and $m$', 'note')
text(cxb, BOX_Y + 18.6, r'\textcolor{c' + RAW + r'}{\textbf{raw coordinates}}', 'note')
text(cxb, BOX_Y + 7.4, r'$\kappa_{\mathrm{raw}}=\Theta(K^2)$', 'fm')

# (c) equivariance under an increasing change of variables
xc_, wc = BX[2], BW[2]
panel(xc_, BY, wc, BH, 'purple', '(c) Any units, same step')
cgx, cgw = xc_ + 8.0, wc - BOX_W - 19.0
ytop, ybot = BY + 50.0, BY + 15.5
Tc = np.array([-1.15, -0.40, 0.30, 1.10])
XL, XR = -2.7, 2.7
YL, YR = 0.0, 6.2
nx = stats.norm()
lgn = stats.lognorm(1.0)
xs_c = np.linspace(XL, XR, 200)
ys_c = np.linspace(1e-3, YR, 260)
s_top = cgw / (XR - XL)
s_bot = cgw / (YR - YL)
h_top = 15.0 / nx.pdf(0)
h_bot = 15.0 / lgn.pdf(np.exp(-1.0))
edges_t = np.concatenate([[XL], Tc, [XR]])
edges_b = np.concatenate([[YL], np.exp(Tc), [YR]])
shade_c = ['DACEF0', 'C7B6E6']
for i in range(len(Tc) + 1):
    sel = (xs_c >= edges_t[i]) & (xs_c <= edges_t[i + 1])
    xx = np.concatenate([[edges_t[i]], xs_c[sel], [edges_t[i + 1]]])
    fill_under(cgx + s_top * (xx - XL), ytop + h_top * nx.pdf(xx), ytop, f'c{shade_c[i % 2]}')
    sel = (ys_c >= edges_b[i]) & (ys_c <= edges_b[i + 1])
    yy = np.concatenate([[max(edges_b[i], 1e-3)], ys_c[sel], [edges_b[i + 1]]])
    fill_under(cgx + s_bot * (yy - YL), ybot + h_bot * lgn.pdf(yy), ybot, f'c{shade_c[i % 2]}')
e(rf'\draw[c{COL["purple"][2]}, line width=0.85pt] {polyline(zip(cgx + s_top * (xs_c - XL), ytop + h_top * nx.pdf(xs_c)))};')
e(rf'\draw[c{COL["purple"][2]}, line width=0.85pt] {polyline(zip(cgx + s_bot * (ys_c - YL), ybot + h_bot * lgn.pdf(ys_c)))};')
for t in Tc:
    xt, xb_ = cgx + s_top * (t - XL), cgx + s_bot * (math.exp(t) - YL)
    e(rf'\draw[c{COL["purple"][2]}!70, line width=0.5pt, dash pattern=on 1.3pt off 1.0pt] ({f(xt)},{f(ytop - 1.6)}) .. controls ({f(xt)},{f((ytop + ybot) / 2)}) and ({f(xb_)},{f((ytop + ybot) / 2 + 2)}) .. ({f(xb_)},{f(ybot + h_bot * lgn.pdf(math.exp(t)) + 0.5)});')
    e(rf'\draw[c{COL["blue"][2]}, line width=0.8pt] ({f(xt)},{f(ytop - 1.4)}) -- ({f(xt)},{f(ytop + h_top * nx.pdf(t))});')
    e(rf'\draw[c{COL["blue"][2]}, line width=0.8pt] ({f(xb_)},{f(ybot - 1.4)}) -- ({f(xb_)},{f(ybot + h_bot * lgn.pdf(math.exp(t)))});')
e(rf'\draw[axis] ({f(cgx - 1.0)},{f(ytop)}) -- ({f(cgx + cgw + 1.0)},{f(ytop)});')
e(rf'\draw[axis] ({f(cgx - 1.0)},{f(ybot)}) -- ({f(cgx + cgw + 1.0)},{f(ybot)});')
text(cgx + cgw + 1.0, ytop + 8.0, r'$X$', 'labp', anchor='east')
text(cgx + cgw + 1.0, ybot + 8.0, r'$\phi(X)$', 'labp', anchor='east')
fb_cx = xc_ + wc - BOX_W - 5.0
fbox(fb_cx, BOX_Y, BOX_W, BOX_H, 'purple')
cxc = fb_cx + BOX_W / 2
text(cxc, BOX_Y + BOX_H - 8.0, r'\textcolor{c5E4396}{\textbf{any increasing $\phi$}}', 'note')
text(cxc, BOX_Y + BOX_H - 18.6, r'$t\mapsto\phi(t)$', 'fm')
text(cxc, BOX_Y + BOX_H - 28.0, r'$F\mapsto F\circ\phi^{-1}$', 'fm')
text(cxc, BOX_Y + 14.6, r'same masses $m$,', 'note')
text(cxc, BOX_Y + 6.0, r'same \our{} step', 'note')

# ---------------------------------------------------------------- legend
LGY = 6.6
LEGX = float(os.environ.get('LEGX', '52.5'))
items = [('blue', 'thresholds, masses, moments'), ('orange', 'gradients'), ('purple', 'law of $X$, chart $F$')]
prev = None
for k, (scheme, lab) in enumerate(items):
    dark, light, stroke, _ = COL[scheme]
    pos = f'({f(LEGX)},{f(LGY)})' if prev is None else f'([xshift=11pt]{prev}.east)'
    e(rf'\node[inner sep=0pt, minimum size=6.6pt, anchor=west, fill=c{light}, draw=c{stroke}, line width=0.45pt] (S{k}) at {pos} {{}};')
    e(rf'\fill[c{dark}] (S{k}.south west) rectangle (S{k}.center) (S{k}.center) rectangle (S{k}.north east);')
    e(rf'\draw[c{stroke}, line width=0.45pt] (S{k}.south west) rectangle (S{k}.north east);')
    e(rf'\node[leg, anchor=west] (L{k}) at ([xshift=2.6pt]S{k}.east) {{{lab}}};')
    prev = f'L{k}'
e(rf'\draw[c{OURS}, line width=0.9pt, -{{Stealth[length=3.0pt,width=2.6pt]}}] ([xshift=11pt]{prev}.east) -- ++(14,0) coordinate (G);')
e(rf'\node[leg, anchor=west] (L8) at ([xshift=2.6pt]G) {{\our{{}}}};')
e(rf'\draw[c{RAW}, line width=0.9pt, -{{Stealth[length=3.0pt,width=2.6pt]}}] ([xshift=11pt]L8.east) -- ++(14,0) coordinate (E);')
e(rf'\node[leg, anchor=west] (L9) at ([xshift=2.6pt]E) {{Adam on raw thresholds}};')
e(r'\end{tikzpicture}')

# ================================================================ document
colors = set()
for v in COL.values():
    colors.update(v)
colors.update([RED, OURS, RAW, LOGGAP, 'C7B6E6', 'EEF7F1'])
head = r'''\RequirePackage{fix-cm}
\documentclass[border=0pt]{standalone}
\usepackage{amsmath,amssymb}
\usepackage[scaled=0.92]{helvet}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}
''' + '\n'.join(rf'\definecolor{{c{c}}}{{HTML}}{{{c}}}' for c in sorted(colors)) + r'''
\DeclareFontShape{OT1}{cmr}{m}{n}{<->cmr10}{}
\DeclareFontShape{OML}{cmm}{m}{it}{<->cmmi10}{}
\DeclareFontShape{OMS}{cmsy}{m}{n}{<->cmsy10}{}
\DeclareFontShape{OMX}{cmex}{m}{n}{<->cmex10}{}
\DeclareFontShape{OT1}{cmr}{bx}{n}{<->cmbx10}{}
\DeclareMathOperator{\clr}{clr}
\newcommand{\inner}[2]{\langle #1,#2\rangle}
\newcommand{\one}{\mathbf{1}}
\newcommand{\Hy}{\mathcal{H}}
\newcommand{\our}{QuantileAdam}
\tikzset{
  panel/.style={rounded corners=3pt, line width=0.7pt},
  fbox/.style={rounded corners=2pt, line width=0.5pt, fill=white},
  arr/.style={-{Stealth[length=4.0pt,width=3.4pt]}, line width=0.95pt, color=c2B5A97},
  sarr/.style={-{Stealth[length=3.0pt,width=2.6pt]}, line width=0.7pt, color=cB5621B},
  axis/.style={line width=0.55pt, color=black!70},
  ttl/.style={font=\sffamily\bfseries\fontsize{7.4}{8.6}\selectfont, anchor=base west},
  sub/.style={font=\sffamily\fontsize{6.0}{7.0}\selectfont, text=black!55},
  badge/.style={circle, inner sep=0pt, minimum size=8.8pt, text=white, font=\sffamily\bfseries\fontsize{6.2}{6.4}\selectfont},
  lab/.style={font=\fontsize{7.4}{8.4}\selectfont, inner sep=0.5pt},
  labp/.style={font=\fontsize{7.0}{8.0}\selectfont, inner sep=0.5pt, text=c5E4396},
  fm/.style={font=\fontsize{7.0}{8.0}\selectfont, inner sep=0.5pt},
  coef/.style={font=\fontsize{7.0}{8.0}\selectfont, inner sep=0pt},
  op/.style={font=\fontsize{8.0}{9.0}\selectfont, text=black!75},
  dim/.style={font=\fontsize{5.8}{6.6}\selectfont, text=black!55},
  dimt/.style={font=\fontsize{6.4}{7.2}\selectfont, text=c2B5A97, inner sep=0.5pt},
  tiny/.style={font=\fontsize{5.6}{6.4}\selectfont, text=cB5621B, inner sep=0.3pt},
  tinyg/.style={font=\fontsize{6.0}{6.8}\selectfont, text=c1F7A45},
  tick/.style={font=\fontsize{6.2}{7.0}\selectfont, text=black!75, inner sep=0.5pt},
  note/.style={font=\sffamily\fontsize{6.0}{7.0}\selectfont, text=black!70},
  notes/.style={font=\sffamily\fontsize{5.6}{6.6}\selectfont, text=black!60},
  notep/.style={font=\sffamily\fontsize{5.8}{6.8}\selectfont, text=c5E4396},
  rowlab/.style={font=\sffamily\bfseries\fontsize{5.9}{6.9}\selectfont, inner sep=0.3pt},
  linelab/.style={font=\sffamily\bfseries\fontsize{5.8}{6.8}\selectfont, inner sep=0.3pt},
  loop/.style={font=\sffamily\fontsize{6.4}{7.4}\selectfont, text=c1F7A45, fill=white, inner xsep=3.5pt, inner ysep=1.2pt},
  leg/.style={font=\sffamily\fontsize{6.3}{7.3}\selectfont, text=black!78},
}
\thickmuskip=3.5mu plus 2mu\medmuskip=2.5mu plus 1mu\thinmuskip=2.2mu
\begin{document}
'''
doc = head + '\n'.join(OUT) + '\n\\end{document}\n'
OUTDIR = os.path.join(HERE, 'out')
os.makedirs(OUTDIR, exist_ok=True)
TEX = os.path.join(OUTDIR, 'fig_overview.tex')
open(TEX, 'w').write(doc)
print('masses before', np.round(M0, 3), 'after', np.round(M1, 3), 'ratio range',
      np.round((M1 / M0).min(), 3), np.round((M1 / M0).max(), 3))
print('(a) thresholds', np.round(Ta, 2), 'raw', np.round(Traw, 2), 'ours', np.round(Tq, 2))
if '--no-compile' not in sys.argv:
    build = os.path.join(OUTDIR, 'build')
    os.makedirs(build, exist_ok=True)
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-output-directory', build, TEX],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:]); sys.exit(1)
    pdf = os.path.join(HERE, 'out', 'fig_overview.pdf')
    shutil.copy(os.path.join(build, 'fig_overview.pdf'), pdf)
    print('wrote figures/fig_overview.pdf')
    if '--png' in sys.argv:
        import fitz
        page = fitz.open(pdf)[0]
        page.get_pixmap(dpi=round(72 * 3400 / page.rect.width), alpha=False).save(
            os.path.join(HERE, '..', 'assets', 'quantileadam_overview.png'))
        print('wrote figures/fig_overview.png')
