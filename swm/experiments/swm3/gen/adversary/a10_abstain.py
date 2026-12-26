"""A10: ABSTENTION. Trivial placeholder replies (<= 3-line program returning the input; the reply says it cannot
determine the rule). Arm contrasts with family-clustered intervals, persistence within a conversation, what follows an
abstention (repair) vs a fresh conversation, Opus, and a per-family counterfactual."""
import sys; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict, Counter
import numpy as np
ALL = rows()
def triv(r): return r['has_prog'] and r['lines'] <= 3 and r['mean_score'] == 0
out = {}
R = [r for r in ALL if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS]
fam = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))   # arm -> fam -> [calls, trivial, nontrivial, right among nontrivial]
for r in R:
    v = fam[r['arm']][r['fam']]; t = triv(r)
    v[0] += 1; v[1] += t; v[2] += (not t); v[3] += (r['right_output'] and not t)
for a in HAIKU_ARMS:
    s = ratio_boot({f: v[1] for f, v in fam[a].items()}, {f: v[0] for f, v in fam[a].items()})
    p = ratio_boot({f: v[3] for f, v in fam[a].items()}, {f: v[2] for f, v in fam[a].items()})
    out[a] = {'abstain_share': s, 'p_right_given_attempt': p}
    print(f'{a:7s} abstention share {fmt(s)}   P(right | attempt) {fmt(p)}')
for a in ['B', 'B_noR3', 'R_exp', 'R_gen']:
    d = {f: fam[a][f][1] / fam[a][f][0] - fam['A'][f][1] / fam['A'][f][0] for f in fam['A']}
    e = {f: (fam[a][f][3] / max(1, fam[a][f][2])) - (fam['A'][f][3] / max(1, fam['A'][f][2])) for f in fam['A']}
    up = sum(v > 0 for v in d.values()); dn = sum(v < 0 for v in d.values())
    out[a + '-A'] = {'abstain': boot(d), 'p_right_attempt': boot(e), 'fams_up_down': (up, dn)}
    print(f'{a}-A: abstention share {fmt(boot(d))} (families up {up} / down {dn});  P(right|attempt) {fmt(boot(e))}')
# persistence and what follows an abstention
conv = defaultdict(list)
for r in R: conv[(r['arm'], r['rep'], r['fam'], r['conv'])].append(r)
after = defaultdict(lambda: [0, 0, 0])   # prev state -> [n, trivial next, right next]
for v in conv.values():
    v.sort(key=lambda r: r['order'])
    for a_, b in zip(v, v[1:]):
        k = 'after_abstain' if triv(a_) else 'after_attempt'
        after[k][0] += 1; after[k][1] += triv(b); after[k][2] += b['right_output']
first = [r for r in R if r['round'] == 1]
after['round1'] = [len(first), sum(triv(r) for r in first), sum(r['right_output'] for r in first)]
for k, (n, t, c) in after.items():
    print(f'{k:14s} n={n:5d}  P(abstain)={t/n:.3f}  P(right)={c/n:.4f}')
out['transitions'] = {k: list(v) for k, v in after.items()}
# instances: abstention share vs solved
inst = defaultdict(list)
for r in R: inst[(r['arm'], r['rep'], r['fam'])].append(r)
hi = [rr[0]['solved'] for rr in inst.values() if sum(triv(r) for r in rr) / len(rr) > 0.5]
lo = [rr[0]['solved'] for rr in inst.values() if sum(triv(r) for r in rr) / len(rr) <= 0.5]
print(f'instances with >50% abstentions: {len(hi)}, solved {np.mean(hi):.3f}; others {len(lo)}, solved {np.mean(lo):.3f}')
# Opus
O = [r for r in ALL if r['model'] == 'opus']
print(f'Opus replies {len(O)}: abstention share {sum(triv(r) for r in O)/len(O):.3f}; Haiku in esc arms {np.mean([triv(r) for r in ALL if r["model"]=="haiku" and r["arm"] in ("A_esc","B_esc")]):.3f}')
# per-family counterfactual: abstentions replaced by attempts at the family's own P(right|attempt) (an upper bound:
# a forced guess is probably worse than a voluntary attempt), B = 19 calls
for a in ['A', 'B']:
    obs = np.mean([1 - (1 - v[3] / v[0]) ** 19 for v in fam[a].values()])
    cf = np.mean([1 - (1 - (v[3] / v[2] if v[2] else 0)) ** 19 for v in fam[a].values()])
    print(f'{a}: modelled solve now {obs:.3f}; if no abstention (attempt rate p) {cf:.3f}')
    out[a + '_counterfactual'] = (obs, cf)
json.dump(out, open(OUT / 'a10_abstain.json', 'w'), indent=1, default=float)
