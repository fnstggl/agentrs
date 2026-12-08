"""Fresh-process persistence check (directive Part 1 §16, steps 3-5): load the saved AEN ledger+evidence in a
NEW python process, re-derive the weights from the evidence alone, predict, and compare with the predictions
written by the training process. Usage: restart_check.py <state.npz> <probe.npz> <out.json>"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aen import AEN  # noqa: E402

state, probe, out = sys.argv[1:4]
z = np.load(probe)
m = AEN.load(state, solver="cg")  # cold-start CG; a sparse LU had catastrophic fill-in at D~5e4
pred = m.predict(z["X"])
ref = z["pred"]
res = {"pid": os.getpid(), "solver": m.last_solve_info, "n_probe": int(len(ref)), "max_abs_diff": float(np.max(np.abs(pred - ref))),
       "max_rel_diff": float(np.max(np.abs(pred - ref)) / (np.max(np.abs(ref)) + 1e-300)),
       "mse_vs_target_reloaded": float(np.mean((pred - z["f"]) ** 2)),
       "mse_vs_target_original": float(np.mean((ref - z["f"]) ** 2)), "n_features": int(m.n_feat)}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res))
