"""A8: what is the modal wrong output (identity copy of the test input? a consistent reading?), and the family-level
distribution of per-call P(right output) pooled over the Haiku arms (how many families are at p ~ 0)."""
import sys, hashlib, json; sys.path.insert(0, '.'); sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/transfer')
import common  # noqa
from common_adv import *
from collections import defaultdict, Counter
import numpy as np
from proposals import instance_data
from frozen_eval import selection
order = {t: i for i, t in enumerate(selection('D24'))}
data = {order[t]: v for t, v in instance_data('D24').items()}
idkey = {f: hashlib.sha1(json.dumps(v[1]).encode()).hexdigest()[:10] for f, v in data.items()}
R = [r for r in rows() if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS]
inst = defaultdict(list)
for r in R: inst[(r['arm'], r['rep'], r['fam'])].append(r)
ident = cons_modal = 0; n = 0; share_cons = []
for (a, rep, f), rr in inst.items():
    allv = [r for r in rr if r['test_out_key']]
    cw = Counter(r['test_out_key'] for r in allv if not r['right_output'])
    if not cw: continue
    k, c = cw.most_common(1)[0]; n += 1
    ident += k == idkey[f]
    cons_modal += any(r['consistent_avail'] and r['test_out_key'] == k for r in rr)
print(f'instances {n}: modal wrong output == test input (identity) in {ident}; produced by some consistent program in {cons_modal}')
idshare = np.mean([sum(r['test_out_key'] == idkey[r['fam']] for r in rr) / len(rr) for rr in inst.values()])
print(f'mean share of proposals whose test output is the unchanged test input: {idshare:.3f}')
# family-level pooled P(right) over Haiku arms
fam = defaultdict(lambda: [0, 0, 0])
for r in R:
    fam[r['fam']][0] += 1; fam[r['fam']][1] += r['right_output']; fam[r['fam']][2] += r['correct']
ps = sorted((v[1] / v[0], f, v[0]) for f, v in fam.items())
print('families with 0 right outputs in all Haiku arms:', sum(p == 0 for p, _, _ in ps), 'of 24; calls each ~', int(np.mean([c for _, _, c in ps])))
print('per-family P(right) pooled (sorted):', [round(p, 3) for p, _, _ in ps])
def solve_p(p, B=19): return 1 - (1 - p) ** B
print('predicted solve from pooled p (B=19):', round(float(np.mean([solve_p(p) for p, _, _ in ps])), 3))
for mult in [1.5, 2, 3]:
    print(f'  if every family p x{mult}: predicted solve {np.mean([solve_p(min(1, p * mult)) for p, _, _ in ps]):.3f}')
json.dump({'modal_wrong_identity': ident, 'modal_wrong_consistent': cons_modal, 'n': n, 'identity_share': float(idshare),
           'fam_p_right_sorted': [round(p, 4) for p, _, _ in ps]}, open(OUT / 'a8_collapse.json', 'w'), indent=1)
