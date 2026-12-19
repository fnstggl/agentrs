"""Lone ('single') submissions: (1) can a prior learned honestly (other families' submitted verdicts) tell right from
wrong singles? (2) how many calls passed between the lone answer first being live and its submission (the wait for
a second agreeing member), i.e. how much earlier a verdict could have arrived."""
import json, math, sys
from collections import Counter, defaultdict
sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/gen/hypothesis_prior')
from decisions import decision_points
from common_hp import load, auc, boot_auc_pooled
import sim
dps, _ = decision_points()
rows, inst, cons = load()
FE = ['log_chars', 'loops', 'big_literals', 'cmp_const', 'n_eq_ex']
sim.FE = FE
sing = [d for d in dps if d['kind'] == 'single' and d['answers']]
sc, ys, fams = [], [], []
for d in sing:
    tr = [a for e in dps if e['fam'] != d['fam'] for a in e['answers'] if a['submitted']]
    m, _ = sim.logit_fit([[a[k] for k in FE] for a in tr], [a['y'] for a in tr])
    a = next((a for a in d['answers'] if a['submitted']), d['answers'][0])
    sc.append(m([a[k] for k in FE])); ys.append(int(d['correct'])); fams.append(d['fam'])
out = {'singles': len(sing), 'right': sum(ys), 'families': len(set(fams)),
       'honest_prior_auc': round(auc(sc, ys), 3), 'ci': boot_auc_pooled(sc, ys, fams, n=1000)}
waits = []
for d in sing:
    rs = inst[d['key']]
    a = next((a for a in d['answers'] if a['submitted']), None)
    if a is None:
        continue
    first = min(r['order'] for r in rs if r['test_out_key'] == a['key'] and len(r['pair_exact']) >= d['bought']
                and all(r['pair_exact'][:d['bought']]))
    waits.append((d['calls'] - first - 1, d['correct'], 20 - d['calls']))
out['calls_waited_mean'] = round(sum(w for w, _, _ in waits) / len(waits), 2)
out['calls_waited_wrong_mean'] = round(sum(w for w, c, _ in waits if not c) / max(1, sum(1 for _, c, _ in waits if not c)), 2)
out['calls_left_at_wrong_single_mean'] = round(sum(l for _, c, l in waits if not c) / max(1, sum(1 for _, c, _ in waits if not c)), 2)
out['wrong_singles_with_0_calls_left'] = sum(1 for _, c, l in waits if not c and l <= 0)
print(json.dumps(out, indent=1))
json.dump(out, open('/home/user/agentrs/swm/results/swm3/gen/hypothesis_prior/singles.json', 'w'), indent=1)
