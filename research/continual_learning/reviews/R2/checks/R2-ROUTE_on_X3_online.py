"""R2-ROUTE check on X3 (VFML): END-TO-END online routing accuracy on X3's own main benchmark run (seed 0, rule v2),
reconstructed at zero compute from X3's saved artefacts (no re-run):
  - results/main_s0_v2.json  final.FML.events  (all 179 spawn/switch/merge events of the run; < 400 so complete)
  - results/fml_s0_v2_prov.json                (provenance -> majority TRUE mechanism of every final version)
  - mechworld.make_stream(0, 100)              (true context per 100-step segment)
The active version of variable j at step t is what the agent would use to predict s'_j online (fml.predict with
assign=None). A step is correctly routed for j if the active version's majority mechanism equals the true one.
Merged-away versions inherit the label of the version that absorbed them.
This is the routing quantity that X3's past/unseen tables do NOT measure (they use a fresh, context-pure 30-step
evaluator window per context).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.join(HERE, "..", "..", "..", "proposals", "X3", "proto")
sys.path.insert(0, PROTO)
from mechworld import make_stream  # noqa: E402

d = json.load(open(os.path.join(PROTO, "results", "main_s0_v2.json")))
ev = d['final']['FML']['events']
assert len(ev) < 400, 'event log truncated'
prov = json.load(open(os.path.join(PROTO, "results", "fml_s0_v2_prov.json")))
stream = make_stream(0, 100)
lab = {}
for key, tids in prov.items():
    g, k = map(int, key.split(':'))
    lab[(g, k)] = int(np.bincount([stream[t // 100][g] for t in tids]).argmax())
for t, g, kind, k in ev:
    if kind == 'merge':
        gone, keep = k if isinstance(k, list) else eval(k)
        lab.setdefault((g, gone), lab.get((g, keep)))
T, J = 10000, 6
active = np.full((T, J), -1)
cur = [None] * J
evs = sorted(ev, key=lambda e: e[0])
i = 0
for t in range(T):
    while i < len(evs) and evs[i][0] <= t:
        _, g, kind, k = evs[i]
        if kind in ('spawn', 'switch'):
            cur[g] = k
        elif kind == 'merge':
            gone, keep = k if isinstance(k, list) else eval(k)
            if cur[g] == gone:
                cur[g] = keep
        i += 1
    for g in range(J):
        active[t, g] = -1 if cur[g] is None else cur[g]
truth = np.array([[stream[t // 100][g] for g in range(J)] for t in range(T)])
ok = np.array([[active[t, g] >= 0 and lab.get((g, int(active[t, g]))) == truth[t, g] for g in range(J)]
               for t in range(T)])
since = np.zeros((T, J), int)
for g in range(J):
    last = 0
    for t in range(T):
        if t > 0 and truth[t, g] != truth[t - 1, g]:
            last = t
        since[t, g] = t - last
res = dict(per_var_online_acc=ok[20:].mean(0).round(4).tolist(), all6_online_acc=float(ok[20:].all(1).mean()),
           mean_online_acc=float(ok[20:].mean()))
bins = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 100), (100, 10_000)]
changed = since < 10_000
res['acc_vs_steps_since_own_switch'] = {f'{a}-{b}': float(ok[20:][(since[20:] >= a) & (since[20:] < b)].mean())
                                         for a, b in bins}
# per-segment: steps after a segment boundary until all variables are correctly routed
lat = []
for s in range(1, 100):
    o = ok[s * 100:(s + 1) * 100].all(1)
    L = next((t for t in range(100) if o[t:].all()), None)
    lat.append(L)
lat_arr = np.array([100 if L is None else L for L in lat])
res['segments_never_fully_routed'] = int(sum(L is None for L in lat))
res['latency_all6_median_mean'] = [float(np.median(lat_arr)), float(lat_arr.mean())]
res['var3_note'] = 'var 3 true versions 0 and 1 share library version 3:1 (merged), so var-3 accuracy is capped'
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(HERE, 'R2-ROUTE_on_X3_online.json'), 'w'), indent=1)
