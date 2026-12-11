"""KAN benchmark: select each method's knot learning rate on validation, summarize test RMSE, write the main table,
LaTeX macros and the per-task appendix table, and draw the results figure.

usage: python analyze_kan.py ../results/kan [tag]
"""
import json, glob, os, math, sys, collections
import numpy as np

FAMS = ['fixed_unif', 'fixed', 'refresh', 'raw', 'width', 'quantile']
LABEL = {'fixed_unif': 'Fixed uniform grid', 'fixed': 'Fixed quantile grid', 'refresh': 'Grid refresh',
         'raw': 'Adam, raw knots', 'width': 'Adam, log-gaps', 'quantile': r'\textbf{\our{} (ours)}'}
SUITES = [('F_', 'Feynman'), ('S_', 'Special'), ('T_', 'Synthetic')]


def family(name):
    return name if name in ('fixed_unif', 'fixed', 'refresh') else name.split('_')[0]


def load(R):
    rows = {}
    for d in sorted(glob.glob(os.path.join(R, '*'))):
        if not os.path.isdir(d):
            continue
        best = {}
        for f in glob.glob(os.path.join(d, '*.json')):
            try:
                r = json.load(open(f))
            except Exception:
                continue
            name = os.path.basename(f)[:-5]
            fam = family(name)
            b = r.get('best') or {}
            te, va = b.get('test'), b.get('val')
            if te is None or va is None or not (math.isfinite(te) and math.isfinite(va)):
                continue
            if fam not in best or va < best[fam]['val']:
                best[fam] = dict(test=te, val=va, lr=name.split('_')[1] if '_' in name and fam not in
                                 ('fixed_unif',) else '', epoch=b.get('epoch'), hist=r.get('hist'),
                                 stats=r.get('kopt_stats'), kstats=r.get('knot_stats'), time=r.get('time'))
        if best:
            rows[os.path.basename(d)] = best
    return rows


def complete(rows, fams=FAMS):
    return {t: r for t, r in rows.items() if all(f in r for f in fams)}


def geo(vals):
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def summarize(rows):
    out = {}
    for pre, name in SUITES + [('', 'All')]:
        T = [t for t in rows if t.startswith(pre)]
        if not T:
            continue
        gm = {f: geo([rows[t][f]['test'] / rows[t]['fixed_unif']['test'] for t in T]) for f in FAMS}
        wins = collections.Counter(min(FAMS, key=lambda f: rows[t][f]['test']) for t in T)
        base = {t: min(rows[t][f]['test'] for f in FAMS if f != 'quantile') for t in T}
        ratio = {t: rows[t]['quantile']['test'] / base[t] for t in T}
        rawr = {t: rows[t]['quantile']['test'] / rows[t]['raw']['test'] for t in T}
        out[name] = dict(n=len(T), gm=gm, wins=wins, ratio=ratio, gm_best=geo(list(ratio.values())),
                         better=sum(v < 0.97 for v in ratio.values()), worse=sum(v > 1.03 for v in ratio.values()),
                         raw_better=sum(v < 0.97 for v in rawr.values()), raw_worse=sum(v > 1.03 for v in rawr.values()))
    return out


def print_summary(S):
    for name, s in S.items():
        print(f"[{name}] n={s['n']}  " + '  '.join(f"{f}={s['gm'][f]:.3f}" for f in FAMS))
        print(f"      wins {dict(s['wins'])}   vs best baseline: geo {s['gm_best']:.3f}, >3% better {s['better']}, "
              f">3% worse {s['worse']}   vs raw: better {s['raw_better']}, worse {s['raw_worse']}")


if __name__ == '__main__':
    R = sys.argv[1]
    rows = load(R)
    present = [f for f in FAMS if sum(f in r for r in rows.values()) >= 0.5 * len(rows)]
    FAMS[:] = present
    rows = complete(rows)
    print('complete tasks:', len(rows))
    S = summarize(rows)
    print_summary(S)
