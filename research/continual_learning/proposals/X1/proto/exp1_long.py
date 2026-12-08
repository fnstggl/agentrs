"""Exp1b: long horizon (1000 task shifts, 40 recurring regions) for AEN-0 only.
Measures growth of the ledger/evidence vs. experience and error at checkpoints. Usage: exp1_long.py <seed>"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aen import AEN, TilingFamily  # noqa: E402
from common import eval_all, save_json  # noqa: E402
from streams import stream_lowdim  # noqa: E402

seed = int(sys.argv[1])
T = 1000
S = stream_lowdim(seed, n_tasks=T)
tasks, d = S["tasks"], S["d"]
widths = [0.5, 0.25, 0.125, 0.0625]
fam = TilingFamily("base", np.eye(d), np.zeros(d), np.ones(d), widths, 4, seed=seed * 101 + 1)
m = AEN([fam], lam=1.0)
rows = []
t0 = time.time()
checkpoints = {10, 40, 100, 200, 400, 700, 1000}
probe = tasks[:100]  # evaluate on the first 100 tasks' test sets (covers all 40 regions)
for t, task in enumerate(tasks, start=1):
    m.observe(task["Xtr"], task["ytr"])
    mem = m.memory()
    row = {"t": t, "n_samples": m.n, "n_features": mem["n_features"], "A_nnz_upper": mem["A_nnz_upper"],
           "evidence_floats": mem["evidence_floats"], "raw_log_floats_equiv": m.n * (d + 1)}
    if t in checkpoints:
        e = eval_all(m.predict, probe)
        row["probe_mse_first100"] = float(np.mean(e)); row["probe_mse_worst"] = float(np.max(e))
        row["solve"] = m.last_solve_info
        print(row, round(time.time() - t0, 1), flush=True)
    rows.append(row)
save_json({"seed": seed, "widths": widths, "rows": rows, "sec": time.time() - t0},
          os.path.join(HERE, "results", f"exp1_long_seed{seed}.json"))
