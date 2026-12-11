"""Ordinal regression: select each method's cutpoint learning rate on validation NLL, write the main-text table
and the appendix table.  usage: python analyze_ord.py ../results/ordinal"""
import json, glob, os, sys, math, collections

FAMS = ['fixed', 'raw', 'width', 'quantile']
HEAD = {'fixed': 'Fixed', 'raw': 'Raw', 'width': 'Log-gaps', 'quantile': r'\textbf{\our{}}'}
NAME = {'california': 'California', 'house_16H': 'House-16H', 'kin8nm': 'Kin8nm', 'sulfur': 'Sulfur',
        'superconduct': 'Superconduct', 'MiamiHousing2016': 'Miami housing', 'wine': 'Wine quality'}
ORDER = ['california', 'house_16H', 'kin8nm', 'sulfur', 'superconduct', 'MiamiHousing2016', 'wine']


def load(R):
    rows = {}
    for d in sorted(glob.glob(os.path.join(R, '*_C*'))):
        task, C = os.path.basename(d).rsplit('_C', 1)
        best = {}
        for f in glob.glob(os.path.join(d, '*.json')):
            try:
                r = json.load(open(f))
            except Exception:
                continue
            fam = os.path.basename(f)[:-5].split('_')[0]
            b = r['best']
            va, te = b['va']['nll'], b['te']['nll']
            if not (math.isfinite(va) and math.isfinite(te)):
                continue
            if fam not in best or va < best[fam]['va']:
                best[fam] = dict(va=va, te=te, mae=b['te']['mae'], acc=b['te']['acc'], rps=b['te']['rps'],
                                 ep=b['ep'], lr=r['args']['cut_lr'], stats=r.get('stats'),
                                 ncls=len(r['cuts'][0]) + 1 if r.get('cuts') else None)
        if best:
            rows[(task, int(C))] = best
    return rows


def keyorder(k):
    return (ORDER.index(k[0]) if k[0] in ORDER else 99, k[1])


def main_table(rows, out):
    lines = []
    keys = sorted([k for k in rows if all(f in rows[k] for f in FAMS)], key=keyorder)
    gains = collections.defaultdict(list)
    for k in keys:
        v = {f: rows[k][f]['te'] for f in FAMS}
        best = min(v.values())
        ncls = rows[k]['quantile'].get('ncls') or k[1]
        name = NAME.get(k[0], k[0]) + f' ({ncls})'
        cells = [(r'\textbf{%.3f}' % v[f]) if abs(v[f] - best) < 5e-4 else '%.3f' % v[f] for f in FAMS]
        row = name + ' & ' + ' & '.join(cells) + r'\\'
        lines.append(row)
        for f in ['raw', 'width']:
            gains[f].append(v['quantile'] - v[f])
    tex = '\n'.join(lines)
    open(out, 'w').write(tex + '\n')
    return keys, gains


if __name__ == '__main__':
    R = sys.argv[1]
    rows = load(R)
    for k in sorted(rows, key=keyorder):
        r = rows[k]
        print(f'{k[0]:18s} C={k[1]:4d} ' + '  '.join(
            f"{f}={r[f]['te']:.4f}(lr {r[f]['lr']:g},ep {r[f]['ep']})" if f in r else f'{f}=--' for f in FAMS))
    keys, gains = main_table(rows, '/dev/null')
    for f, g in gains.items():
        print(f'quantile - {f}: mean {sum(g) / len(g):+.4f}  better by >0.01: {sum(x < -0.01 for x in g)}  '
              f'worse by >0.01: {sum(x > 0.01 for x in g)}  n={len(g)}')
