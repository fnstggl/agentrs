"""A4: reply length (completion tokens) as a mediator of the arm effects. Within-family relation of reply length to
correctness/consistency/pair score, and the B-A difference stratified by (family, round-1 vs repair, length bin)."""
import sys; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict
R = [r for r in rows() if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS and r['purpose'] == 'carc_derive']
# global length bins from arm A
import numpy as np
L = np.array([r['completion_tokens'] or 0 for r in R])
qs = list(np.quantile(L, [0.25, 0.5, 0.75]))
print('length quartile cuts', [round(q) for q in qs])
def lb(r):
    x = r['completion_tokens'] or 0
    return sum(x > q for q in qs)
res = {}
for arm in HAIKU_ARMS:
    rr = [r for r in R if r['arm'] == arm]
    by = defaultdict(lambda: [0, 0, 0, 0.0])
    for r in rr:
        b = by[lb(r)]; b[0] += 1; b[1] += r['correct']; b[2] += r['consistent']; b[3] += r['mean_score']
    res[arm] = {str(k): {'n': v[0], 'p_correct': v[1] / v[0], 'p_cons': v[2] / v[0], 'score': v[3] / v[0]} for k, v in sorted(by.items())}
    print(arm, ' '.join(f"Q{k}: n={v[0]} corr={100*v[1]/v[0]:.1f} cons={100*v[2]/v[0]:.1f} sc={v[3]/v[0]:.3f}" for k, v in sorted(by.items())))
# within-family: per family, correlation sign of length and score in arm A (round 1 only, to avoid repair confound)
for arm in ['A', 'B']:
    pos = neg = 0
    for f in range(24):
        rr = [r for r in R if r['arm'] == arm and r['fam'] == f and r['round'] == 1]
        if len(rr) < 6: continue
        x = np.array([r['completion_tokens'] or 0 for r in rr], float); y = np.array([r['mean_score'] for r in rr])
        if y.std() == 0 or x.std() == 0: continue
        c = np.corrcoef(x, y)[0, 1]
        pos += c > 0; neg += c < 0
    print(arm, 'round-1 within-family corr(length, mean pair score): positive in', pos, 'negative in', neg)
# stratified B-A (and others - A): strata fam x (round==1) x length bin; weight = A's count
def strat(arm2, metric):
    cell = defaultdict(lambda: {'A': [0, 0.0], arm2: [0, 0.0]})
    for r in R:
        if r['arm'] not in ('A', arm2): continue
        c = cell[(r['fam'], r['round'] == 1, lb(r))][r['arm']]
        c[0] += 1; c[1] += float(r[metric])
    fams = defaultdict(lambda: [0.0, 0.0])
    for (f, r1, b), d in cell.items():
        if d['A'][0] and d[arm2][0]:
            w = d['A'][0] + d[arm2][0]
            fams[f][0] += w * (d[arm2][1] / d[arm2][0] - d['A'][1] / d['A'][0]); fams[f][1] += w
    num = {f: v[0] for f, v in fams.items()}; den = {f: v[1] for f, v in fams.items()}
    return ratio_boot(num, den)
def raw(arm2, metric):
    num, den = defaultdict(float), defaultdict(float)
    for r in R:
        if r['arm'] not in ('A', arm2): continue
        pass
    fa = defaultdict(lambda: {'A': [0, 0.0], arm2: [0, 0.0]})
    for r in R:
        if r['arm'] in ('A', arm2):
            c = fa[r['fam']][r['arm']]; c[0] += 1; c[1] += float(r[metric])
    d = {f: v[arm2][1] / v[arm2][0] - v['A'][1] / v['A'][0] for f, v in fa.items() if v['A'][0] and v[arm2][0]}
    return boot(d)
out = {}
for arm2 in ['B', 'B_noR3', 'R_exp', 'R_gen']:
    for metric in ['correct', 'consistent', 'mean_score']:
        a, b = raw(arm2, metric), strat(arm2, metric)
        out[f'{arm2}-A {metric}'] = {'raw': a, 'stratified_len_round_fam': b}
        print(f'{arm2}-A {metric:11s} raw (family mean diff) {fmt(a)}   stratified by fam x round1 x length-bin {fmt(b)}')
json.dump({'bins': res, 'contrasts': out}, open(OUT / 'a4_length.json', 'w'), indent=1)
