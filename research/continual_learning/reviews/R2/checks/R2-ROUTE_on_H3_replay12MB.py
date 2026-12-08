"""R2-ROUTE check on H3: is "replay at matched memory" (PROPOSAL §4.3: perm replay 0.585 vs kns-ridge-m2 0.741) matched
to kns-ridge-m2's TOTAL persistent footprint? H3's replay budget = bytes of a saturated protector (exp_streams.py:40-42,
2 097 samples, 1.77 MB total), whereas kns-ridge-m2 persists 12.04 MB (router 10.50 MB + protector 0.86 MB + weights
0.68 MB; results/streams/perm__kns-ridge-m2__0.json resources). This runs H3's own replay learner, H3's perm stream
and run configuration (exp_streams.py STREAMS['perm'], RunConfig(eval_every=10, curve_points=4, max_eval=200)),
seeds 0-2 (argv[1]), with the replay budget raised so that the total persistent bytes equal kns-ridge-m2's 12.04 MB.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "proposals", "H3", "proto"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from clr import streams as S  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, run_stream  # noqa: E402
from learners import H3Learner  # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
seed = SEED
stream = S.digits_permuted(100, seed=seed)
kns_bytes = 12040416
weights_bytes = 85002 * 8
budget = (kns_bytes - weights_bytes) // (8 * 64 + 8)
L = H3Learner(name=f"replay[{budget}]", replay_budget=budget, in_dim=64, out_dim=10, classification=True, seed=seed,
              lr=1e-3, hidden=(256, 256))
cfg = RunConfig(seed=seed, eval_every=10, curve_points=4, max_eval=200, epochs=2, batch_size=32)
t0 = time.time()
r = run_stream(L, stream, BOUNDARIES, cfg)
final = r.R[-1]
just = [c[-1] for c in r.curves]
out = dict(seed=seed, replay_budget=budget, persistent_bytes=L.resources()['persistent_bytes'],
           ACC_final=float(np.mean(final)), worst_task_final=float(np.min(final)),
           just_trained_mean=float(np.mean(just)), forgetting_max=float(np.max(np.array(just) - final)),
           wall_s=round(time.time() - t0, 1),
           reference_H3_seed0={'kns-ridge-m2': 'see results/streams/perm__kns-ridge-m2__0.json',
                               'replay[2097]': 'see results/streams/perm__replay__0.json'})
ref = {}
for name in ('kns-ridge-m2', 'replay'):
    d = json.load(open(os.path.join(ROOT, 'proposals', 'H3', 'results', 'streams', f'perm__{name}__{seed}.json')))
    R = np.array(d['result']['R']); ref[name] = dict(ACC_final=float(np.nanmean(R[-1])), worst=float(np.nanmin(R[-1])),
                                                    persistent_bytes=d['result']['resources'][-1]['persistent_bytes'])
out['H3_same_seed'] = ref
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, f'R2-ROUTE_on_H3_replay12MB_s{seed}.json'), 'w'), indent=1)
