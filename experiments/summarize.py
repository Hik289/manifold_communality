"""Summarize the logged runs in results/ as Markdown tables.

Every number is computed from the JSON records written by the training entry points: for each task and method the
step size of the thresholds is the one with the best validation metric, and the reported metric is the test metric
at the epoch with the best validation metric.

    python experiments/summarize.py                 # every group of results that is present
    python experiments/summarize.py kan ordinal     # selected groups: controlled, kan, ablation, ordinal
    python experiments/summarize.py --results DIR   # records in DIR/{controlled,kan,kan_ablation,ordinal}
"""
import argparse
import glob
import json
import math
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def geo(values):
    values = list(values)
    return math.exp(sum(math.log(v) for v in values) / len(values))


def change(ratio):
    """Relative change of a ratio of errors, as a signed percentage."""
    c = 100 * (ratio - 1)
    return '0%' if abs(c) < 0.5 else f'{c:+.0f}%'.replace('-', '−')


SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def sci(v):
    """1.3·10⁴ style; plain for values in [1, 100)."""
    e = int(math.floor(math.log10(v)))
    return f'{v:.1f}' if e in (0, 1) else f'{v / 10 ** e:.1f}·10{str(e).translate(SUP)}'


def bold(s, on):
    return f'**{s}**' if on else s


def table(header, rows, align=None):
    align = align or ['l'] + ['r'] * (len(header) - 1)
    sep = [':--' if a == 'l' else '--:' for a in align]
    out = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(sep) + ' |']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


# ===================================================================================== Kolmogorov-Arnold networks
KAN_FAMS = ['fixed_unif', 'fixed', 'refresh', 'width', 'raw', 'quantile']
KAN_NAME = {'fixed_unif': 'Fixed uniform grid', 'fixed': 'Fixed equal-mass grid', 'refresh': 'Grid refresh',
            'width': 'Adam, log-gaps', 'raw': 'Adam, raw knots', 'quantile': '**BinMass**'}
SUITES = [('F_', 'Feynman'), ('S_', 'Special'), ('T_', 'Synthetic')]


def kan_family(name):
    return name if name in ('fixed_unif', 'fixed', 'refresh') else name.split('_')[0]


def load_kan(path):
    """{task: {family: record of the run with the best validation RMSE}}"""
    rows = {}
    for d in sorted(glob.glob(os.path.join(path, '*'))):
        if not os.path.isdir(d):
            continue
        best = {}
        for fn in glob.glob(os.path.join(d, '*.json')):
            r = json.load(open(fn))
            name = os.path.basename(fn)[:-5]
            fam = kan_family(name)
            b = r.get('best') or {}
            te, va = b.get('test'), b.get('val')
            if te is None or va is None or not (math.isfinite(te) and math.isfinite(va)):
                continue
            if fam not in best or va < best[fam]['val']:
                best[fam] = dict(test=te, val=va, lr=name.split('_')[1] if '_' in name and fam != 'fixed_unif' else '',
                                 stats=r.get('kopt_stats'), kstats=r.get('knot_stats'))
        if best:
            rows[os.path.basename(d)] = best
    return {t: r for t, r in rows.items() if all(f in r for f in KAN_FAMS)}


def summarize_kan(path):
    rows = load_kan(path)
    tasks = sorted(rows)
    suites = [(name, [t for t in tasks if t.startswith(pre)]) for pre, name in SUITES]
    suites = [(n, ts) for n, ts in suites if ts] + [('All', tasks)]
    G = {(f, n): geo(rows[t][f]['test'] / rows[t]['fixed_unif']['test'] for t in ts) for f in KAN_FAMS for n, ts in suites}
    wins = {f: sum(min(KAN_FAMS, key=lambda g: rows[t][g]['test']) == f for t in tasks) for f in KAN_FAMS}

    def crossings(f):
        c = statistics.median([(rows[t][f].get('stats') or {}).get('crossings', 0) or 0 for t in tasks])
        return '0' if c == 0 else (sci(c) if c >= 1000 else f'{c:.0f}')

    def empty(f):
        v = [rows[t][f]['kstats'][0]['empty_core_frac'] for t in tasks if rows[t][f].get('kstats')]
        return f'{100 * sum(v) / len(v):.0f}%'

    best = {n: min(G[(f, n)] for f in KAN_FAMS) for n, _ in suites}
    body = []
    for f in KAN_FAMS:
        body.append([KAN_NAME[f]] + [bold(f'{G[(f, n)]:.2f}', abs(G[(f, n)] - best[n]) < 5e-4) for n, _ in suites]
                    + [bold(wins[f], wins[f] == max(wins.values())), crossings(f), empty(f)])
    cross = {f: statistics.median([(rows[t][f].get('stats') or {}).get('crossings', 0) or 0 for t in tasks])
             for f in ('quantile', 'raw')}
    emp = {f: [rows[t][f]['kstats'][0]['empty_core_frac'] for t in tasks if rows[t][f].get('kstats')]
           for f in ('quantile', 'raw')}
    emp = {f: sum(v) / len(v) for f, v in emp.items()}
    body.append(['*BinMass vs. Adam, raw*'] + [change(G[('quantile', n)] / G[('raw', n)]) for n, _ in suites]
                + [f"{wins['quantile'] - wins['raw']:+d}".replace('-', '−'),
                   change(cross['quantile'] / cross['raw']) if cross['raw'] else '0',
                   change(emp['quantile'] / emp['raw']) if emp['raw'] else '0'])
    print(f'### Kolmogorov–Arnold networks ({len(tasks)} tasks)\n')
    print('Test RMSE divided by that of the fixed uniform grid, geometric mean over the tasks of each suite (lower is '
          'better). Wins: tasks on which the method has the lowest test RMSE. Knot crossings: median number of knot '
          'reorderings per run. Empty intervals: first-layer knot intervals without training inputs at the end of '
          'training.\n')
    print(table(['Method'] + [f'{n} ({len(ts)})' for n, ts in suites] + ['Wins', 'Knot crossings', 'Empty intervals'],
                body))
    print()


# ===================================================================================== ablations on the KAN benchmark
ABLATIONS = [('M16', 'quantile_1e-2', 'Chart table with M = 16 levels (default 64)'),
             ('M256', 'quantile_1e-2', 'Chart table with M = 256 levels'),
             ('rho0.001', 'quantile_1e-2', 'Chart weight ρ = 0.001 (default 0.01)'),
             ('rho0.1', 'quantile_1e-2', 'Chart weight ρ = 0.1'),
             ('natural', 'quantile_1e-2', 'Adam on the natural gradient γᵢ/mᵢ'),
             ('init_mass', 'quantile_1e-2', 'Start from the equal-mass grid'),
             ('raw_init_mass', 'raw_3e-3', 'Adam, raw knots: start from the equal-mass grid')]


def summarize_ablation(path, base_path):
    def test_err(fn):
        if not os.path.exists(fn):
            return None
        te = (json.load(open(fn)).get('best') or {}).get('test')
        return te if te is not None and math.isfinite(te) else None

    body = [['**BinMass** (default)', '1.00', '0', '0']]
    for var, base, desc in ABLATIONS:
        ratios = []
        for d in sorted(glob.glob(os.path.join(path, '*'))):
            a = test_err(os.path.join(d, var + '.json'))
            b = test_err(os.path.join(base_path, os.path.basename(d), base + '.json'))
            if a is not None and b is not None:
                ratios.append(a / b)
        if ratios:
            body.append([desc, f'{geo(ratios):.2f}', sum(r < 0.97 for r in ratios), sum(r > 1.03 for r in ratios)])
    print(f'### Ablations on the KAN benchmark\n')
    print('Ratio: geometric mean over the tasks of the test RMSE of the variant divided by that of the default '
          'configuration at the same knot step size (for the last row, of raw Adam). Better, worse: tasks on which '
          'the variant is more than 3% better or worse.\n')
    print(table(['Variant', 'Ratio', 'Better', 'Worse'], body))
    print()


# ===================================================================================== ordinal regression
ORD_FAMS = ['fixed', 'raw', 'width', 'quantile']
ORD_NAME = {'california': 'California', 'house_16H': 'House-16H', 'kin8nm': 'Kin8nm', 'sulfur': 'Sulfur',
            'superconduct': 'Superconduct', 'MiamiHousing2016': 'Miami housing', 'wine': 'Wine quality'}
ORD_ORDER = list(ORD_NAME)


def load_ordinal(path):
    """{(data set, requested classes): {family: record of the run with the best validation NLL}}"""
    rows = {}
    for d in sorted(glob.glob(os.path.join(path, '*_C*'))):
        task, C = os.path.basename(d).rsplit('_C', 1)
        best = {}
        for fn in glob.glob(os.path.join(d, '*.json')):
            r = json.load(open(fn))
            fam = os.path.basename(fn)[:-5].split('_')[0]
            b = r['best']
            va, te = b['va']['nll'], b['te']['nll']
            if not (math.isfinite(va) and math.isfinite(te)):
                continue
            if fam not in best or va < best[fam]['va']:
                best[fam] = dict(va=va, te=te, ep=b['ep'], ncls=len(r['cuts'][0]) + 1 if r.get('cuts') else None)
        if best:
            rows[(task, int(C))] = best
    return {k: r for k, r in rows.items() if all(f in r for f in ORD_FAMS)}


def summarize_ordinal(path):
    rows = load_ordinal(path)
    key = lambda k: (ORD_ORDER.index(k[0]) if k[0] in ORD_ORDER else 99, k[1])
    main = sorted([k for k in rows if k[1] in (7, 50, 200)], key=key)
    body, prev = [], None
    for k in main:
        v = {f: rows[k][f]['te'] for f in ORD_FAMS}
        lo = min(v.values())
        body.append([ORD_NAME.get(k[0], k[0]) if k[0] != prev else '', rows[k]['quantile']['ncls'] or k[1]]
                    + [bold(f'{v[f]:.3f}', abs(v[f] - lo) < 5e-4) for f in ORD_FAMS])
        prev = k[0]
    for lab, C in [('≈ 50', 50), ('≈ 200', 200)]:
        ks = [k for k in main if k[1] == C]
        if ks:
            body.append([f'*Change against Adam, raw, C {lab}*', '']
                        + [change(geo(rows[k][f]['te'] / rows[k]['raw']['te'] for k in ks)) for f in ORD_FAMS])
    print('### Ordinal regression\n')
    print('Test negative log-likelihood (nats, lower is better) of a cumulative-logit model; C: number of classes. '
          'Last rows: change of every method against Adam on raw cutpoints, geometric mean over the data sets.\n')
    print(table(['Data set', 'C', 'Fixed cutpoints', 'Adam, raw', 'Adam, log-gaps', '**BinMass**'], body))
    print()
    sweep = sorted([k for k in rows if k[0] == 'kin8nm'], key=key)
    if len(sweep) > 3:
        body = []
        for k in sweep:
            r = rows[k]
            body.append([k[1], f"{100 * (r['raw']['te'] / r['quantile']['te'] - 1):+.1f}%",
                         f"{100 * (r['width']['te'] / r['quantile']['te'] - 1):+.1f}%", r['raw']['ep'], r['quantile']['ep']])
        print('### Number of classes (Kin8nm)\n')
        print('Excess test NLL of Adam on raw cutpoints and on log-gaps over BinMass, and the epoch of the best '
              'validation NLL.\n')
        print(table(['Classes', 'Adam, raw', 'Adam, log-gaps', 'Best epoch, raw', 'Best epoch, BinMass'], body))
        print()


# ===================================================================================== controlled problems
LAWS = [('uniform', 'U(−1,1)'), ('normal', 'N(0,1)'), ('normal_0.01', 'N(0,10⁻⁴)'), ('normal_100', 'N(0,10⁴)'),
        ('lognormal', 'Log-normal'), ('cauchy', 'Cauchy'), ('pareto', 'Pareto')]
CUT_METH = [('raw', 'Adam, raw'), ('width', 'Adam, log-gaps'), ('quantile', '**BinMass**')]
CUT_LRS = ['0.001', '0.003', '0.01', '0.03', '0.1', '0.3']


def summarize_controlled(path):
    fn = os.path.join(path, 'fisher_kappa.json')
    if os.path.exists(fn):
        r = json.load(open(fn))
        Ks = sorted({int(k.split('|')[1]) for k in r if k.startswith('uniform|')})
        body = [[K, f"{r[f'uniform|{K}']['raw']:.1f}", f"{r[f'uniform|{K}']['loggap']:.1f}",
                 f"**{r[f'uniform|{K}']['quantile']:.2f}**"] for K in Ks]
        print('### Fisher conditioning\n')
        print('Condition number of the Fisher matrix of bin membership after diagonal scaling, at the equal masses of '
              'K thresholds under a uniform law (in raw coordinates the value is the same for every law).\n')
        print(table(['K', 'Raw thresholds', 'Log-gaps', '**Mass coordinates**'], body))
        print()
    fn = os.path.join(path, 'cutpoints.json')
    if os.path.exists(fn):
        r = json.load(open(fn))

        def final(v):
            v = [x for x in v if x is not None and math.isfinite(x)]
            return sum(v[-20:]) / len(v[-20:]) if v else math.inf

        body = []
        for K in (16, 64):
            vals = {m: [min(final(r[f'{K}|{law}|{m}|{lr}']) for lr in CUT_LRS) for law, _ in LAWS] for m, _ in CUT_METH}
            lo = [min(vals[m][i] for m, _ in CUT_METH) for i in range(len(LAWS))]
            for m, name in CUT_METH:
                v = vals[m]
                body.append([f'K = {K}' if m == 'raw' else '', name]
                            + [bold(sci(v[i]), v[i] == lo[i]) for i in range(len(LAWS))]
                            + [f'{max(v) / min(v):.0f}' if max(v) / min(v) >= 100 else f'{max(v) / min(v):.1f}'])
        print('### Cutpoints under seven latent laws\n')
        print('Final KL(c‖m) to the target masses after 3000 Adam steps, at the best of six step sizes for each method '
              'and law. Spread: largest over smallest entry of a row; BinMass is invariant to the law.\n')
        print(table(['', 'Method'] + [n for _, n in LAWS] + ['Spread'], body, ['l', 'l'] + ['r'] * (len(LAWS) + 1)))
        print()
    fn = os.path.join(path, 'tail.json')
    if os.path.exists(fn):
        r = json.load(open(fn))
        ds = sorted({float(k.split('|')[1]) for k in r}, reverse=True)
        fmt = lambda v: 'not reached' if v is None else f'{v:,}'
        body = [[f'{d:g}', fmt(r[f'raw|{d:g}']), bold(fmt(r[f'quantile|{d:g}']), True)] for d in ds]
        print('### A far threshold\n')
        print('Steps for one threshold to move from the median to the level 1 − δ of a Pareto law with index 1.5 (Adam, '
              'step size 0.03, at most 10⁵ steps). With one threshold, log-gaps coincide with raw coordinates.\n')
        print(table(['δ', 'Adam, raw', '**BinMass**'], body))
        print()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('groups', nargs='*', default=['controlled', 'kan', 'ablation', 'ordinal'])
    ap.add_argument('--results', default=os.path.join(ROOT, 'results'))
    a = ap.parse_args()
    R = a.results
    have = lambda d: os.path.isdir(os.path.join(R, d))
    if 'controlled' in a.groups and have('controlled'):
        summarize_controlled(os.path.join(R, 'controlled'))
    if 'kan' in a.groups and have('kan'):
        summarize_kan(os.path.join(R, 'kan'))
    if 'ablation' in a.groups and have('kan_ablation') and have('kan'):
        summarize_ablation(os.path.join(R, 'kan_ablation'), os.path.join(R, 'kan'))
    if 'ordinal' in a.groups and have('ordinal'):
        summarize_ordinal(os.path.join(R, 'ordinal'))
