"""A6: LEARNED-INVARIANCE EVIDENCE. Can experience tell which symmetries g preserve a rule (f(g x) = g f(x)), so that
augmented example pairs (g x_i, g y_i) act as extra evidence that rejects consistent-but-wrong programs?

1. prior from experience: equivariance rate of each g over the 25 stream families' verified programs on their suites;
2. the same rate over D24 families, using their correct programs (any arm) as proxies of the true rule;
3. selection power on D24: within-family, do correct consistent programs pass more of the learned g's than
   consistent-but-wrong ones? (pairwise within-family AUC, family-clustered bootstrap)
4. evidence value: among programs consistent with the 2 examples available at call time and WRONG on the test, the
   share rejected by the augmented checks vs by the real 3rd example (and the share of correct ones falsely rejected).
Experimenter-only; writes counts only."""
import sys, json, re, random, hashlib
sys.path.insert(0, '.'); sys.path.insert(0, '/home/user/agentrs/swm/experiments/swm3/transfer')
import common  # noqa
from common_adv import *
from collections import defaultdict
from swm2.carc.sandbox import run_programs
from swm2.carc.learner import extract_program
from swm2.carc.stores import CarcStores
from proposals import instance_data
from frozen_eval import selection

def rot90(g): return [list(r) for r in zip(*g[::-1])]
def tr(g): return [list(r) for r in zip(*g)]
GEOM = {'rot90': rot90, 'rot180': lambda g: rot90(rot90(g)), 'rot270': lambda g: rot90(rot90(rot90(g))),
        'flipLR': lambda g: [r[::-1] for r in g], 'flipUD': lambda g: [list(r) for r in g[::-1]], 'transpose': tr,
        'antitr': lambda g: rot90(rot90(tr(g)))}
def cperm(seed):
    rng = random.Random(seed); p = list(range(1, 10)); rng.shuffle(p); m = {0: 0, **{i + 1: p[i] for i in range(9)}}
    return lambda g: [[m[v] for v in r] for r in g]
COLOR = {'cperm1': cperm(1), 'cperm2': cperm(2)}
G = {**GEOM, **COLOR}
GN = list(G)

def aug_pass(sources, pairs):
    """-> per source: dict g -> bool (h(g x_i) == g y_i for every pair)."""
    grids, idx = [], []
    for gname in GN:
        for i, (x, y) in enumerate(pairs):
            grids.append(G[gname](x)); idx.append((gname, i))
    res = run_programs(sources, grids)
    out = []
    for per in res:
        d = {g: True for g in GN}
        for (gname, i), (got, err) in zip(idx, per):
            if err is not None or got != G[gname](pairs[i][1]):
                d[gname] = False
        out.append(d)
    return out

WORK = RUNS
# --- 1. stream prior
st = json.loads((WORK / 'f200r_ours' / 'final-state.json').read_text())['stores']
S = CarcStores(st)
lib = S.lib_source()
stream = {}
for task in st['ensembles'] if 'ensembles' in st else []:
    pass
tasks = [t for t in S.state['status']]
for t in tasks:
    ens = S.ensemble(t)
    if not ens: continue
    demos = S.demos(t)
    srcs = [((e.get('lib') or '') + '\n\n' + e['program']) if e.get('lib') else e['program'] for e in ens[:3]]
    ps = aug_pass(srcs, demos)
    # family is g-equivariant if the majority of its verified members pass g
    stream[t] = {g: sum(p[g] for p in ps) / len(ps) for g in GN}
prior = {g: sum(v[g] >= 0.5 for v in stream.values()) / len(stream) for g in GN}
print('stream families', len(stream), 'equivariance rate per g:', {g: round(v, 2) for g, v in prior.items()})

# --- 2/3/4. D24 programs
order = {t: i for i, t in enumerate(selection('D24'))}
data = instance_data('D24')
fam_data = {order[t]: v for t, v in data.items()}
R = rows()
want = defaultdict(list)
for r in R:
    if r['consistent'] or r['consistent_avail']:
        want[(r['run'], r['step'])].append(r)
libs = {'B': lib, 'B_noR3': lib, 'B_esc': lib}
progs = defaultdict(dict)    # fam -> src -> label dict
for (run, step), rr in want.items():
    calls = [json.loads(x) for x in (WORK / run / 'calls.jsonl').read_text().splitlines() if x.strip()]
    blk = [c for c in calls if (c.get('ctx') or {}).get('step') == step]
    if not blk:
        continue
    for r in rr:
        c = blk[r['order']]
        p = extract_program(c.get('reply') or '')
        if not p: continue
        src = (libs[r['arm']] + '\n\n' + p) if r['arm'] in libs else p
        d = progs[r['fam']].setdefault(src, {'consistent': False, 'correct': False, 'c2': False, 'c2_right': False,
                                             'n_pos': r['n_pos'], 'arms': set()})
        d['arms'].add(r['arm'])
        d['consistent'] |= r['consistent']; d['correct'] |= r['correct']
        if r['n_avail'] == 2 and r['consistent_avail']:
            d['c2'] = True; d['c2_right'] |= r['right_output']
print('families with consistent programs', len(progs), 'programs', sum(len(v) for v in progs.values()))
fam_out = {}
for f, pd in sorted(progs.items()):
    pairs, tin, tout = fam_data[f]
    srcs = list(pd)
    n_final = max(d['n_pos'] for d in pd.values())
    ex = pairs[:n_final]
    ps_final = aug_pass(srcs, ex)
    ps_two = aug_pass(srcs, pairs[:2])
    third = run_programs(srcs, [pairs[2][0]]) if len(pairs) > 2 else None
    recs = []
    for i, s in enumerate(srcs):
        d = pd[s]
        recs.append({'consistent': d['consistent'], 'correct': d['correct'], 'c2': d['c2'], 'c2_right': d['c2_right'],
                     'pass_final': ps_final[i], 'pass_two': ps_two[i],
                     'third_ok': (third[i][0][1] is None and third[i][0][0] == pairs[2][1]) if third else None})
    fam_out[f] = recs
    print('fam', f, 'programs', len(srcs), 'consistent', sum(r['consistent'] for r in recs), 'correct', sum(r['correct'] for r in recs), flush=True)
json.dump({'prior': prior, 'stream': {str(i): v for i, v in enumerate(stream.values())},
           'fams': {str(f): v for f, v in fam_out.items()}}, open('/tmp/claude-0/s/454347990715/scratchpad/a6_raw.json', 'w'))
