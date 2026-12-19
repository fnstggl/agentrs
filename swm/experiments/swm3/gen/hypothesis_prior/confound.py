"""Is 'longer consistent programs are more often right' just 'written with more information'? Program-level pairs
(right vs wrong consistent program of the same decision context), stratified by what the writer had seen: the number
of examples available at writing time and first reply vs repair. Family-clustered bootstrap."""
import json, math, sys
from collections import defaultdict
sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/gen/hypothesis_prior')
from common_hp import load, boot_ratio
rows, inst, cons = load()
byk = {(c['run'], c['step'], c['order']): c for c in cons}
res = {}
for strat in ('none', 'n_avail', 'n_avail+repair', 'same_conv_excluded'):
    per = defaultdict(lambda: [0.0, 0])
    for (run, st), rs in inst.items():
        for stage in (2, 3):
            if stage == 2:
                cand = [r for r in rs if min(r['n_avail'], r['n_pos']) == 2 and r['consistent_avail']]
            else:
                if rs[0]['n_pos'] < 3:
                    continue
                cand = [r for r in rs if len(r['pair_exact']) >= 3 and all(r['pair_exact'][:3])]
            cand = [r for r in cand if r['test_out_key']]
            P = [r for r in cand if r['right_output']]
            N = [r for r in cand if not r['right_output']]
            for p in P:
                for q in N:
                    if strat in ('n_avail', 'n_avail+repair') and min(p['n_avail'], p['n_pos']) != min(q['n_avail'], q['n_pos']):
                        continue
                    if strat == 'n_avail+repair' and (p['round'] > 1) != (q['round'] > 1):
                        continue
                    if strat == 'same_conv_excluded' and p['conv'] == q['conv']:
                        continue
                    a, b = math.log(1 + p['chars']), math.log(1 + q['chars'])
                    per[rs[0]['fam']][0] += 1.0 if a > b else 0.5 if a == b else 0.0
                    per[rs[0]['fam']][1] += 1
    w = sum(v[0] for v in per.values()); n = sum(v[1] for v in per.values())
    fw = sum(1 for v in per.values() if v[0] / v[1] > 0.5); fl = sum(1 for v in per.values() if v[0] / v[1] < 0.5)
    res[strat] = dict(auc=round(w / n, 3), ci=boot_ratio(dict(per)), pairs=n, families=len(per), fam_up=fw, fam_down=fl)
    print(strat, res[strat])
# the same within one conversation: does a conversation's later (repaired) program get longer AND righter?
up = n = 0
for (run, st), rs in inst.items():
    byc = defaultdict(list)
    for r in rs:
        if r['has_prog']:
            byc[r['conv']].append(r)
    for c, v in byc.items():
        for a, b in zip(v, v[1:]):
            n += 1
            up += b['chars'] > a['chars']
print('consecutive replies in a conversation: later longer', up, 'of', n)
res['repair_lengthens'] = [up, n]
json.dump(res, open('/home/user/agentrs/swm/results/swm3/gen/hypothesis_prior/length_confound.json', 'w'), indent=1)
