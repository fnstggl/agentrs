"""(a) program-level prior: L2 logistic regression on consistent programs (consistent_avail), leave-FAMILY-out;
pooled AUC and within-instance AUC with family-clustered bootstrap intervals. Plus a check of first-message diversity."""
import json, math, sys
from collections import defaultdict, Counter
sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/gen/hypothesis_prior')
from common_hp import load, auc, within_auc, within_auc_parts, boot_ratio, boot_auc_pooled
from sim import logit_fit
import sim
rows, inst, cons = load()
cons = [c for c in cons if c.get('run_ok', True)]
for c in cons:
    c['log_chars'] = math.log(1 + c['chars'])
SETS = {'static': ['log_chars', 'loops', 'big_literals', 'cmp_const'],
        'static+behaviour': ['log_chars', 'loops', 'big_literals', 'cmp_const', 'n_eq_ex', 'eq_gain', 'agree_prior'],
        'with_time': ['log_chars', 'loops', 'big_literals', 'cmp_const', 'n_eq_ex', 'eq_gain', 'agree_prior', 'repair', 'na3']}
out = {}
for nm, fs in SETS.items():
    sim.FE = fs
    sc = [None] * len(cons)
    for f in sorted({c['fam'] for c in cons}):
        tr = [c for c in cons if c['fam'] != f]
        m, _ = logit_fit([[c[k] for k in fs] for c in tr], [c['y'] for c in tr])
        for i, c in enumerate(cons):
            if c['fam'] == f:
                sc[i] = m([c[k] for k in fs])
    ys = [c['y'] for c in cons]; fams = [c['fam'] for c in cons]; grp = [(c['run'], c['step']) for c in cons]
    wa, npairs = within_auc(sc, ys, grp)
    out[nm] = {'pooled_auc': round(auc(sc, ys), 3), 'pooled_ci': boot_auc_pooled(sc, ys, fams, n=400),
               'within_auc': round(wa, 3), 'within_ci': boot_ratio(within_auc_parts(sc, ys, grp, fams)), 'pairs': npairs}
    print(nm, out[nm])
# first-message diversity: distinct first messages among the round-1 calls of one wave, by examples shown
div = defaultdict(list)
for (run, st), rs in inst.items():
    r1 = [r for r in rs if r['round'] == 1 and r['model'] == 'haiku']
    by_n = defaultdict(set); cnt = Counter()
    for r in r1:
        by_n[r['n_shown']].add(r['first_msg']); cnt[r['n_shown']] += 1
    for n, s in by_n.items():
        div[n].append((len(s), cnt[n]))
out['first_message_diversity'] = {str(n): {'instances': len(v), 'distinct_first_messages': sum(a for a, _ in v),
                                           'round1_calls': sum(b for _, b in v)} for n, v in sorted(div.items())}
print(out['first_message_diversity'])
json.dump(out, open('/home/user/agentrs/swm/results/swm3/gen/hypothesis_prior/lofo_logit.json', 'w'), indent=1)
