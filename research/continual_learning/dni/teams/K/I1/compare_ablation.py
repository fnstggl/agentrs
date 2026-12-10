"""Team K critic: compare K's ablation runs (results/ here) with I1's stored main runs, per seed, paired.

Run: taskset -c 103 /workspace/venvs/clr/bin/python compare_ablation.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
I1M = os.path.join(HERE, '..', '..', 'I1', 'results', 'main')
KR = os.path.join(HERE, 'results')


def rate(recs, m, tag, lvl=None):
    x = [r['solved'] for r in recs if r['method'] == m and r['tag'] == tag and (lvl is None or r['level'] == lvl)]
    return float(np.mean(x)) if x else float('nan')


rows = {}
for s in range(5):
    fn = f'curriculum_p0.5_s{s}_B50000.json'
    a = json.load(open(os.path.join(I1M, fn)))['recs']
    b = json.load(open(os.path.join(KR, fn)))['recs']
    # determinism check: rawmem on level-1 tasks does not depend on m_ret, so must match I1's run exactly
    l1a = [(r['i'], r['solved'], r['decision_compute']) for r in a if r['method'] == 'rawmem_eq' and r['level'] == 1 and r['tag'] == 'stream']
    l1b = [(r['i'], r['solved'], r['decision_compute']) for r in b if r['method'] == 'rawmem_eq' and r['level'] == 1 and r['tag'] == 'stream']
    print(f'seed {s}: rawmem_eq L1 identical between I1 run (m_ret=2) and K run (m_ret=1): {l1a == l1b}')
    for tag, lvl in (('stream', 3), ('stream', 2), ('stream', 1), ('retention', 3), ('novel', 3), ('novel', 2), ('stream', None)):
        k = (tag, lvl)
        rows.setdefault(k, []).append(dict(
            libra_c=rate(a, 'libra_c', tag, lvl), libra=rate(a, 'libra', tag, lvl), macro=rate(a, 'macro', tag, lvl),
            cacheonly=rate(b, 'cacheonly', tag, lvl), rawmem_eq_m2=rate(a, 'rawmem_eq', tag, lvl),
            rawmem_eq_m1=rate(b, 'rawmem_eq', tag, lvl), rawmem_inf_m2=rate(a, 'rawmem_inf', tag, lvl)))
print()
for (tag, lvl), rs in rows.items():
    print(f'[{tag} L{lvl if lvl else "all"}] mean over 5 seeds (per-seed list)')
    for m in rs[0]:
        v = [r[m] for r in rs]
        print(f'    {m:14s} {np.mean(v):.3f}  {np.round(v, 2).tolist()}')
    for x, y in (('libra_c', 'cacheonly'), ('rawmem_eq_m1', 'rawmem_eq_m2'), ('cacheonly', 'rawmem_eq_m1')):
        d = [r[x] - r[y] for r in rs]
        print(f'    paired {x} - {y}: mean {np.mean(d):+.3f}  min {np.min(d):+.3f}  max {np.max(d):+.3f}')
