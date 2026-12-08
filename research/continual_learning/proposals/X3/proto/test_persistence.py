"""Fresh-process persistence + exactness check for a saved FML library (directive Part 1 sec. 16 / sec. 6).

1. Load the library saved by run_main.py --save_fml PREFIX in a NEW python process (no shared state).
2. Re-identify and re-predict the reference contexts; compare with predictions made in the training process.
3. Exactness: rebuild every version's sufficient statistics in batch from the raw transition log and the version's
   provenance list; compare with the incrementally accumulated statistics.
Usage: python test_persistence.py results/fml_s0
"""
import json
import re
import sys

import numpy as np
import torch

from fml import MechLibrary
from mechworld import MechWorld
from run_main import CtxData

torch.set_num_threads(1)
prefix = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
lib = MechLibrary.load(prefix + '.npz')
ref = json.load(open(prefix + '_refpred.json'))
world = MechWorld(seed)
cdata = CtxData(world, seed)
maxdiff = 0.0
for key, pred in ref.items():
    c = tuple(int(x) for x in re.findall(r"\((\d+)\)|(?<![\w(])(\d+)", key) for x in x if x) if "np." in key else tuple(json.loads(key))
    (IS, IA, IS2), (PS, PA, PMU) = cdata(c)
    p2 = lib.predict(PS, PA, lib.identify(IS, IA, IS2))
    maxdiff = max(maxdiff, float(np.max(np.abs(p2 - np.array(pred)))))
raw = np.load(prefix + '_raw.npy')
prov = json.load(open(prefix + '_prov.json'))
J, A = 6, 2
worst = 0.0
nver = 0
for key, ids in prov.items():
    gi, k = map(int, key.split(':'))
    v = lib.versions[gi][k]
    X = raw[np.array(ids, dtype=int)]
    S, Aa, S2 = X[:, :J], X[:, J:J + A], X[:, J + A:]
    Phi = lib.fb(S, Aa)  # (nP,n,F)
    Y = S2[:, lib.groups[gi]]
    G = Phi.transpose(0, 2, 1) @ Phi
    H = Phi.transpose(0, 2, 1) @ Y
    rel = max(np.max(np.abs(G - v['G'])) / np.max(np.abs(G)), np.max(np.abs(H - v['H'])) / np.max(np.abs(H)),
              abs(float((Y ** 2).sum()) - float(v['yy'].sum())) / float((Y ** 2).sum()), abs(len(ids) - v['n']))
    worst = max(worst, rel); nver += 1
out = dict(fresh_process_max_abs_pred_diff=maxdiff, n_ref_contexts=len(ref), batch_vs_incremental_max_rel_diff=worst,
           n_versions_checked=nver, n_transitions_in_log=int(len(raw)))
print(json.dumps(out))
json.dump(out, open(prefix + '_persistence_check.json', 'w'))
