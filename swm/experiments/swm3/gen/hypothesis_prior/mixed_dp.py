"""Accuracy of rankers at the MIXED real decision points (a right and a wrong answer both live), leave-family-out."""
import json, sys
from collections import defaultdict, Counter
sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/gen/hypothesis_prior')
from decisions import decision_points
from contexts import contexts
from rank_lofo import fit, score
dps, _ = decision_points()
cx = contexts()
mixed = [d for d in dps if any(a['y'] for a in d['answers']) and any(not a['y'] for a in d['answers'])]
SETS = {'length': ['log_chars'], 'agree': ['agree'], 'static+agree': ['log_chars', 'loops', 'big_literals', 'cmp_const', 'agree'],
        'all_small': ['log_chars', 'loops', 'big_literals', 'cmp_const', 'n_eq_ex', 'agree', 'repair']}
out = {'mixed_points': len(mixed), 'families': len({d['fam'] for d in mixed}),
       'per_family_points': dict(Counter(d['fam'] for d in mixed)), 'logged_right': sum(d['correct'] for d in mixed),
       'answers_per_point': round(sum(len(d['answers']) for d in mixed) / len(mixed), 2)}
for nm, fs in SETS.items():
    right = 0.0
    fam_right = Counter()
    for d in mixed:
        tr = [c for c in cx if c['fam'] != d['fam']]
        w, mu, sd, _ = fit(tr, fs)
        sc = [(score(a, w, mu, sd, fs), a['y']) for a in d['answers']]
        top = max(s for s, _ in sc)
        tied = [y for s, y in sc if abs(s - top) < 1e-12]
        right += sum(tied) / len(tied)
        fam_right[d['fam']] += sum(tied) / len(tied)
    out[nm] = {'right': round(right, 2), 'per_family': {k: round(v, 2) for k, v in fam_right.items()}}
logged = Counter()
for d in mixed:
    logged[d['fam']] += d['correct']
out['logged_per_family'] = dict(logged)
# how are answers at mixed points ranked by length: is the right one longer?
lon = sum(1 for d in mixed for a in d['answers'] if a['y'] and a['log_chars'] >= max(b['log_chars'] for b in d['answers']))
out['right_is_longest'] = lon
print(json.dumps(out, indent=1))
json.dump(out, open('/home/user/agentrs/swm/results/swm3/gen/hypothesis_prior/mixed_decisions.json', 'w'), indent=1)
