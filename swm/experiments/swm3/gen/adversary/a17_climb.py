"""A17: is there a hill-climbing signal for incremental program growth? (i) reachable families: does a partial example
score >= 0.5 at some reply predict a RIGHT reply later in the same conversation (vs < 0.5)? (ii) dead families: do
conversations raise their example score across rounds, and how high do they get?"""
import sys; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict
import numpy as np
R = [r for r in rows() if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS and r['purpose'] == 'carc_derive']
reach = defaultdict(bool)
for r in R: reach[r['fam']] |= r['right_output']
conv = defaultdict(list)
for r in R: conv[(r['arm'], r['rep'], r['fam'], r['conv'])].append(r)
hi = [0, 0]; lo = [0, 0]; fam_hi = defaultdict(lambda: [0, 0]); fam_lo = defaultdict(lambda: [0, 0])
imp = [0, 0]; best_dead = defaultdict(float); last_dead = []
for (a, rep, f, c), v in conv.items():
    v.sort(key=lambda r: r['order'])
    if reach[f]:
        for i, r in enumerate(v[:-1]):
            if r['right_output']: break
            later = any(x['right_output'] for x in v[i + 1:])
            b, fb = (hi, fam_hi[f]) if (r['mean_score'] >= 0.5 and not r['consistent']) else (lo, fam_lo[f])
            b[0] += 1; b[1] += later; fb[0] += 1; fb[1] += later
    else:
        if len(v) >= 2:
            imp[0] += 1; imp[1] += max(x['mean_score'] for x in v[1:]) > v[0]['mean_score'] + 0.05
        for x in v: best_dead[f] = max(best_dead[f], x['mean_score'])
print(f'reachable: P(a later right reply in the conversation | inconsistent reply with ex-score >= .5) = {hi[1]}/{hi[0]} = {hi[1]/hi[0]:.3f}; | score < .5: {lo[1]}/{lo[0]} = {lo[1]/lo[0]:.3f}')
d = {f: fam_hi[f][1] / fam_hi[f][0] - fam_lo[f][1] / fam_lo[f][0] for f in fam_hi if fam_hi[f][0] >= 3 and fam_lo[f][0] >= 3}
print('  within-family difference:', fmt(boot(d)), 'families', len(d))
print(f'dead: conversations whose later replies beat round-1 example score by > .05: {imp[1]}/{imp[0]} = {imp[1]/imp[0]:.3f}')
print('dead: best example score per family:', sorted(round(v, 2) for v in best_dead.values()))
json.dump({'reach_hi': hi, 'reach_lo': lo, 'within': boot(d) if d else None, 'dead_improve': imp,
           'dead_best': sorted(best_dead.values())}, open(OUT / 'a17_climb.json', 'w'), indent=1)
