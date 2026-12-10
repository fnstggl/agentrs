"""Aggregate toy_libra result JSONs: python analyze.py results/main [results/adv ...]"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np

ORDER = ['frozen', 'prior', 'macro', 'macro_g', 'libra_syn', 'libra', 'libra_c', 'libra_cg', 'rawmem_eq', 'rawmem_inf', 'rawsim_eq', 'rawsim_inf']


def load(dirs):
    runs = []
    for d in dirs:
        for f in sorted(glob.glob(f'{d}/*.json')):
            runs.append(json.load(open(f)))
    return runs


def table(runs, tag):
    groups = defaultdict(list)
    for r in runs:
        groups[(r['kind'], r.get('p_noise'))].append(r)
    out = []
    for (kind, pn), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        levels = sorted({x['level'] for r in rs for x in r['recs'] if x['tag'] == tag})
        if not levels:
            continue
        methods = [m for m in ORDER if any(x['method'] == m for r in rs for x in r['recs'])]
        out.append(f'\n### {kind}  p_noise={pn}  [{tag}]  seeds={sorted(r["seed"] for r in rs)}')
        out.append('| method | ' + ' | '.join(f'L{l} solve (mean ± sd over seeds)' for l in levels) +
                   ' | ' + ' | '.join(f'L{l} median decision compute' for l in levels) + ' |')
        out.append('|' + '---|' * (1 + 2 * len(levels)))
        for m in methods:
            cells, comp = [], []
            for l in levels:
                per_seed, dcs = [], []
                for r in rs:
                    x = [y for y in r['recs'] if y['tag'] == tag and y['method'] == m and y['level'] == l]
                    if x:
                        per_seed.append(np.mean([y['solved'] for y in x]))
                        dcs += [y['decision_compute'] for y in x]
                cells.append(f'{np.mean(per_seed):.2f} ± {np.std(per_seed):.2f}' if per_seed else '-')
                comp.append(f'{np.median(dcs):,.0f}' if dcs else '-')
            out.append(f'| {m} | ' + ' | '.join(cells) + ' | ' + ' | '.join(comp) + ' |')
    return '\n'.join(out)


def libsizes(runs):
    groups = defaultdict(lambda: defaultdict(list))
    for r in runs:
        for m, li in r['lib'].items():
            g = groups[(r['kind'], r.get('p_noise'))][m]
            g.append((li['size'] - 16, li.get('cache', 0), li['offline_compute'], r['timing'].get(m, 0.0)))
    out = ['\n### library growth (non-primitive entries, cached programs, offline retry compute, wall s) - mean']
    for k, d in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        out.append(f'{k}: ' + '; '.join(f'{m}: abs={np.mean([a for a, _, _, _ in v]):.1f} '
                                          f'cache={np.mean([c for _, c, _, _ in v]):.1f} '
                                          f'offline={np.mean([o for _, _, o, _ in v]):,.0f} '
                                          f'wall={np.mean([w for _, _, _, w in v]):.0f}s'
                                          for m, v in d.items()))
    for r in runs:
        for m, li in r['lib'].items():
            pass
    return '\n'.join(out)


def paired(runs, a, b, tag='stream'):
    """per-seed paired difference of overall solve rate (all levels pooled) a - b"""
    groups = defaultdict(list)
    for r in runs:
        xa = [y['solved'] for y in r['recs'] if y['tag'] == tag and y['method'] == a]
        xb = [y['solved'] for y in r['recs'] if y['tag'] == tag and y['method'] == b]
        if xa and xb:
            groups[(r['kind'], r.get('p_noise'))].append(np.mean(xa) - np.mean(xb))
    return {k: (round(float(np.mean(v)), 3), round(float(np.min(v)), 3), round(float(np.max(v)), 3), len(v))
            for k, v in groups.items()}


def bits_and_compute(runs):
    """Compounding signature: code length (bits) of the MAP solution under the learner's prior at solve time vs the
    same solution's length under the uniform 16-primitive code (4 bits/primitive); and lifetime compute."""
    groups = defaultdict(lambda: defaultdict(list))
    life = defaultdict(lambda: defaultdict(list))
    for r in runs:
        k = (r['kind'], r.get('p_noise'))
        for y in r['recs']:
            if y['tag'] == 'stream' and y.get('map_bits') is not None and y['solved']:
                groups[k][(y['method'], y['level'])].append((y['map_bits'], 4.0 * y['map_inl'], y['map_tokens']))
        for m in {y['method'] for y in r['recs']}:
            dc = sum(y['decision_compute'] for y in r['recs'] if y['tag'] == 'stream' and y['method'] == m)
            off = r['lib'].get(m, {}).get('offline_compute', 0)
            life[k][m].append(dc + off)
    out = ['\n### bits of solved stream programs under own prior vs uniform-primitive code (mean), tokens']
    for k, d in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        out.append(f'{k}: ' + '; '.join(f'{m}/L{l}: {np.mean([a for a, _, _ in v]):.1f} vs {np.mean([b for _, b, _ in v]):.1f} '
                                         f'({np.mean([c for _, _, c in v]):.1f} tok, n={len(v)})'
                                         for (m, l), v in sorted(d.items())))
    out.append('\n### lifetime compute (stream decisions + offline retries), mean over seeds, primitive applications')
    for k, d in sorted(life.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        out.append(f'{k}: ' + '; '.join(f'{m}: {np.mean(v):,.0f}' for m, v in sorted(d.items())))
    return '\n'.join(out)


def accessibility(runs, methods=('frozen', 'macro', 'libra', 'libra_c')):
    """D5-lite: retention-probe decision compute for level-1 concepts vs how long ago the concept was last seen."""
    out = ['\n### accessibility: level-1 retention probes, median decision compute by age (tasks since last seen)']
    groups = defaultdict(lambda: defaultdict(list))
    for r in runs:
        k = (r['kind'], r.get('p_noise'))
        n = max([y['i'] for y in r['recs'] if y['tag'] == 'stream'], default=-1) + 1
        last = {}
        for y in r['recs']:
            if y['tag'] == 'stream':
                last[y['cid']] = y['i']
        for y in r['recs']:
            if y['tag'] == 'retention' and y['level'] == 1 and y['method'] in methods:
                age = n - last.get(y['cid'], 0)
                groups[k][(y['method'], 'old' if age > 40 else 'recent')].append((y['decision_compute'], y['solved']))
    for k, d in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        out.append(f'{k}: ' + '; '.join(f'{m}/{a}: median {np.median([c for c, _ in v]):,.0f} '
                                         f'solved {np.mean([s for _, s in v]):.2f} (n={len(v)})'
                                         for (m, a), v in sorted(d.items())))
    return '\n'.join(out)


if __name__ == '__main__':
    runs = load(sys.argv[1:])
    for tag in ('stream', 'retention', 'novel'):
        print(table(runs, tag))
    print(libsizes(runs))
    print(bits_and_compute(runs))
    print(accessibility(runs))
    for a, b in [('libra_c', 'frozen'), ('libra_c', 'rawmem_eq'), ('libra_c', 'rawmem_inf'), ('libra_c', 'macro'),
                 ('libra', 'libra_syn'), ('libra', 'frozen'), ('macro', 'frozen')]:
        for tag in ('stream', 'retention', 'novel'):
            print(f'paired {a} - {b} [{tag}] (mean, min, max, n):', paired(runs, a, b, tag))
