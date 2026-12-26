"""A15 (cross-examination): (i) style calibration for A14: Opus vs Haiku right-program size in REACHABLE families;
(ii) attack on search_selfmodel: is 'repair of a program that reproduced >= 1 example' (6.5% vs fresh 0.83%) a within-
family effect or family selection?; (iii) attack on hypothesis_prior's EarlyVerdict: what follows a lone consistent
answer -- is it right, and what did waiting buy?"""
import sys, json, ast; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict
import numpy as np
R = rows()
out = {}
# (i) node counts are not in the calltable; use chars as the size proxy (available for all rows)
reach = defaultdict(bool)
for r in R:
    if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS: reach[r['fam']] |= r['right_output']
ro = defaultdict(list); rh = defaultdict(list)
for r in R:
    if r['right_output'] and r['has_prog'] and reach[r['fam']]:
        (ro if r['model'] == 'opus' else rh)[r['fam']].append(r['chars'])
both = [f for f in ro if f in rh]
ratio = [np.median(ro[f]) / np.median(rh[f]) for f in both]
print('reachable families with right programs from both models:', len(both), '; Opus/Haiku median-chars ratio per family:', [round(x, 2) for x in ratio])
dead_ratio = []
for f in range(24):
    if reach[f]: continue
    o = [r['chars'] for r in R if r['fam'] == f and r['model'] == 'opus' and r['right_output']]
    h = [r['chars'] for r in R if r['fam'] == f and r['model'] == 'haiku' and r['has_prog'] and not (r['lines'] <= 3 and r['mean_score'] == 0)]
    if o and h: dead_ratio.append(np.median(o) / np.median(h))
print('dead families: Opus-right / Haiku-attempt median-chars ratio:', [round(x, 2) for x in dead_ratio])
out['style_ratio_reachable'] = [float(x) for x in ratio]; out['ratio_dead'] = [float(x) for x in dead_ratio]
# (ii) repair after >=1 example reproduced vs fresh, within family (Haiku-only arms)
H = [r for r in R if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS and r['purpose'] == 'carc_derive']
conv = defaultdict(list)
for r in H: conv[(r['arm'], r['rep'], r['fam'], r['conv'])].append(r)
cell = defaultdict(lambda: {'fresh': [0, 0], 'rep_pass': [0, 0], 'rep_zero': [0, 0]})
for v in conv.values():
    v.sort(key=lambda r: r['order'])
    for i, r in enumerate(v):
        if i == 0: k = 'fresh'
        else: k = 'rep_pass' if v[i - 1]['n_exact'] >= 1 else 'rep_zero'
        cell[r['fam']][k][0] += 1; cell[r['fam']][k][1] += r['right_output']
pool = {k: [sum(c[k][1] for c in cell.values()), sum(c[k][0] for c in cell.values())] for k in ('fresh', 'rep_pass', 'rep_zero')}
print('pooled P(right):', {k: f'{v[0]}/{v[1]} = {v[0]/v[1]:.4f}' for k, v in pool.items()})
d = {f: c['rep_pass'][1] / c['rep_pass'][0] - c['fresh'][1] / c['fresh'][0] for f, c in cell.items() if c['rep_pass'][0] >= 3 and c['fresh'][0] >= 3}
print('within-family rep_pass - fresh:', fmt(boot(d)), 'families', len(d), 'up', sum(x > 0 for x in d.values()), 'down', sum(x < 0 for x in d.values()))
# reweight fresh to the family mix of rep_pass calls (direct standardisation)
w = {f: c['rep_pass'][0] for f, c in cell.items()}
std_fresh = sum(w[f] * c['fresh'][1] / max(1, c['fresh'][0]) for f, c in cell.items()) / sum(w.values())
print(f'fresh P(right) standardised to the family mix of rep_pass calls: {std_fresh:.4f}')
out['repair'] = {'pool': pool, 'within': boot(d), 'fresh_std': std_fresh}
# (iii) EarlyVerdict: lone ('single') submissions in traces -- correctness, calls spent waiting, and whether the waiting
# changed the answer (the submitted program's answer vs the first lone answer cannot be told from traces; use counts)
for pre in ['tA', 'tB', 'tBnr', 'tRexp', 'tRgen']:
    T = traces(pre)
    s = [(sub, t) for _, _, t in T for sub in t['submits'] if sub['kind'] == 'single']
    print(pre, 'single submits', len(s), 'right', sum(x['correct'] for x, _ in s), 'mean calls at submit', round(np.mean([x['calls'] for x, _ in s]), 1) if s else None)
json.dump(out, open(OUT / 'a15_xexam.json', 'w'), indent=1, default=float)
