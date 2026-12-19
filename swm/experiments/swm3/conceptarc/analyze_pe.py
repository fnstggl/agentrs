"""Amendment 11 analysis (counts only): part engine with EXP parts vs empty library vs memoryless, HELD_B / HELD_C."""
import json, random, collections, sys
PFX = sys.argv[1] if len(sys.argv) > 1 else 'pe'
from pathlib import Path
D = Path('/home/user/carc/ca100')
L = lambda n: {r['tid']: r for r in map(json.loads, (D / f'{n}.jsonl').read_text().splitlines())}
acc = lambda r: sum(r['right']) / 10
def boot(d):
    rng = random.Random(0); v = list(d.values()); ms = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(4000))
    return [round(sum(v) / len(v), 4), round(ms[100], 4), round(ms[3900], 4)]
out = {}
for s, fresh in (('held_B', 'heldB_fresh'), ('held_C', 'heldC_fresh')):
    E, Z, F = L(f'{PFX}_exp_{s}'), L(f'{PFX}_empty_{s}'), L(fresh)
    ts = sorted(set(E) & set(Z) & set(F))
    row = {'n': len(ts)}
    for lab, R in (('engine+EXP parts', E), ('engine empty', Z), ('memoryless', F)):
        row[lab] = {'acc': round(sum(acc(R[t]) for t in ts) / len(ts), 3), 'usd': round(sum(R[t]['usd'] for t in ts) / len(ts), 5),
                    'calls': round(sum(R[t]['calls'] for t in ts) / len(ts), 2),
                    'cheap_share': round(sum(R[t].get('path', 'llm') in ('parts', 'narrow_action', 'narrow_pred', 'narrow_pred_action') for t in ts) / len(ts), 3),
                    'paths': dict(collections.Counter(R[t].get('path') for t in ts))}
    row['EXP - empty'] = {'acc': boot({t: acc(E[t]) - acc(Z[t]) for t in ts}), 'usd': boot({t: E[t]['usd'] - Z[t]['usd'] for t in ts})}
    row['EXP - memoryless'] = {'acc': boot({t: acc(E[t]) - acc(F[t]) for t in ts}), 'usd': boot({t: E[t]['usd'] - F[t]['usd'] for t in ts})}
    cheapE = [t for t in ts if E[t]['path'] != 'full']
    row['cheap-path tasks (EXP)'] = {'n': len(cheapE), 'acc': round(sum(acc(E[t]) for t in cheapE) / max(1, len(cheapE)), 3),
                                     'usd': round(sum(E[t]['usd'] for t in cheapE) / max(1, len(cheapE)), 5)}
    out[s] = row
    print('==', s, 'n', len(ts))
    for k, v in row.items():
        if k != 'n': print('  ', k, v)
json.dump(out, open(f'/home/user/agentrs/swm/results/swm3/conceptarc/ca100_{PFX}.json', 'w'), indent=1)
