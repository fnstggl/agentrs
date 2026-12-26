"""A16: dynamic value of EarlyVerdict+CEGIS. For instances whose first submission was a lone ('single') answer: call
index of the first program consistent with the examples available at call time, calls left then, whether that answer
was right; and the within-family repair rate after a partial pass (A15) as the per-call rate of the freed calls."""
import sys; sys.path.insert(0, '.')
from common_adv import *
from collections import defaultdict
import numpy as np
R = [r for r in rows() if r['model'] == 'haiku' and r['arm'] in HAIKU_ARMS]
inst = defaultdict(list)
for r in R: inst[(r['run'].split('_p')[0], r['step'], r['run'])].append(r)
tr = {}
for pre in ['tA', 'tB', 'tBnr', 'tRexp', 'tRgen']:
    for run, rep, t in traces(pre): tr[(run, t['step'])] = t
res = defaultdict(list)
for (_, step, run), rr in inst.items():
    t = tr.get((run, step))
    if not t or not t['submits'] or t['submits'][0]['kind'] != 'single': continue
    rr.sort(key=lambda r: r['order'])
    first = next((r for r in rr if r['consistent_avail']), None)
    if first is None: continue
    arm = rr[0]['arm']
    res[arm].append((first['order'], t['submits'][0]['calls'], bool(t['submits'][0]['correct']), first['right_output'], t['solved']))
gain = {}
for arm, v in res.items():
    wrong = [x for x in v if not x[2]]
    freed = [x[1] - x[0] - 1 for x in wrong]
    p = 0.064
    exp_extra = sum(1 - (1 - p) ** max(0, f) for f in freed) - 0  # optimistic: freed calls at the partial-repair rate
    solved_anyway = sum(x[4] for x in wrong)
    gain[arm] = {'single_first': len(v), 'wrong': len(wrong), 'first_consistent_call_mean': float(np.mean([x[0] for x in v])),
                 'submit_call_mean': float(np.mean([x[1] for x in v])), 'freed_calls_mean_when_wrong': float(np.mean(freed)) if freed else 0,
                 'wrong_but_solved_later_anyway': solved_anyway, 'optimistic_extra_solves': exp_extra, 'n_instances': 48}
    print(arm, gain[arm])
tot = sum(g['optimistic_extra_solves'] - g['wrong_but_solved_later_anyway'] * 0 for g in gain.values())
print('optimistic extra solve points per arm:', {a: round(100 * g['optimistic_extra_solves'] / 48, 1) for a, g in gain.items()})
json.dump(gain, open(OUT / 'a16_early.json', 'w'), indent=1)
