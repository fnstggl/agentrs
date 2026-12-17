"""A11: evidence timing. Round-1 (fresh-conversation) replies only, so repair rounds do not confound: P(right) and
P(abstain) with 2 vs 3 examples available, within family (families with round-1 calls at both n)."""
import sys; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict
R = [r for r in rows() if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS and r['round'] == 1 and r['purpose'] == 'carc_derive']
def triv(r): return r['has_prog'] and r['lines'] <= 3 and r['mean_score'] == 0
fam = defaultdict(lambda: {2: [0, 0, 0, 0], 3: [0, 0, 0, 0]})
for r in R:
    if r['n_avail'] in (2, 3):
        v = fam[r['fam']][r['n_avail']]; v[0] += 1; v[1] += r['right_output']; v[2] += triv(r); v[3] += r['consistent_avail']
both = {f: v for f, v in fam.items() if v[2][0] and v[3][0]}
d = {f: v[3][1] / v[3][0] - v[2][1] / v[2][0] for f, v in both.items()}
a = {f: v[3][2] / v[3][0] - v[2][2] / v[2][0] for f, v in both.items()}
p2 = sum(v[2][1] for v in both.values()) / sum(v[2][0] for v in both.values())
p3 = sum(v[3][1] for v in both.values()) / sum(v[3][0] for v in both.values())
print(f'families with round-1 calls at n=2 and n=3: {len(both)}; calls {sum(v[2][0] for v in both.values())} / {sum(v[3][0] for v in both.values())}')
print(f'pooled round-1 P(right): n=2 {p2:.4f}  n=3 {p3:.4f}')
print(f'within-family diff (3 - 2) P(right): {fmt(boot(d))}; up {sum(x > 0 for x in d.values())} down {sum(x < 0 for x in d.values())}')
print(f'within-family diff (3 - 2) P(abstain): {fmt(boot(a))}')
json.dump({'n_fams': len(both), 'p2': p2, 'p3': p3, 'diff': boot(d), 'abstain_diff': boot(a)}, open(OUT / 'a11_evidence.json', 'w'), indent=1)
