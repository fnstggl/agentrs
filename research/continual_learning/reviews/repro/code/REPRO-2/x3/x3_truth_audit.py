"""REPRO-2 item 6: does the ground-truth context ('truth=' argument of MechLibrary.observe, passed by run_main.py)
influence any learning decision?  Run the builder's FML twice on the same stream, once with truth and once with
truth=None, and compare every version's sufficient statistics and the event log bitwise."""
import json
import os
import sys

import numpy as np

X3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "proposals", "X3", "proto")
sys.path.insert(0, os.path.abspath(X3))
import torch  # noqa: E402

torch.set_num_threads(1)
from fml import MechLibrary  # noqa: E402
from mechworld import MechWorld, OUExplorer, make_stream  # noqa: E402

seed, nseg, seglen = int(sys.argv[1]), int(sys.argv[2]), 100
out_path = sys.argv[3]
world = MechWorld(seed)
stream = make_stream(seed, nseg)
libs = {"truth": MechLibrary(cp_decide=True), "none": MechLibrary(cp_decide=True)}
rng = np.random.default_rng(30_000 + seed)
pol = OUExplorer(np.random.default_rng(40_000 + seed))
s = rng.uniform(-1, 1, world.J)
tid = 0
for ctx in stream:
    for t in range(seglen):
        if tid % 40 == 0:
            s = rng.uniform(-1, 1, world.J)
        a = pol()
        s2 = world.step(s[None], a[None], ctx, rng)[0]
        libs["truth"].observe(s, a, s2, truth=np.array(ctx), tid=tid)
        libs["none"].observe(s, a, s2, truth=None, tid=tid)
        s = s2; tid += 1
A, B = libs["truth"], libs["none"]
same_ids = all(sorted(A.versions[g]) == sorted(B.versions[g]) for g in range(6))
maxdiff = 0.0
if same_ids:
    for g in range(6):
        for k in A.versions[g]:
            for f in ("G", "H", "yy"):
                maxdiff = max(maxdiff, float(np.max(np.abs(np.asarray(A.versions[g][k][f]) -
                                                           np.asarray(B.versions[g][k][f])))))
res = dict(seed=seed, nseg=nseg, transitions=tid, same_version_ids=same_ids, stats_max_abs_diff=maxdiff,
           events_identical=A.events == B.events, n_events=len(A.events), modules=A.n_modules(),
           active_identical=A.active == B.active)
print(json.dumps(res))
json.dump(res, open(out_path, "w"))
