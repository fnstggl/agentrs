"""Team K: routing accuracy only (no training) of the nearest-centroid task router on perm-100, seeds 0 and 1.
With routing accuracy r, NC-route final = r * (own-column acc) + (1 - r) * (misrouted acc); r = 1 makes it equal the
fresh-ORACLE column accuracy. Run from dni/teams: taskset -c 103 timeout 110 /workspace/venvs/clr/bin/python -I K/A/nc_route_perm100.py"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "dni", "teams", "A"))
import numpy as np, torch
torch.set_num_threads(1)
import alab
from dni.lab import streams
for seed in (0, 1):
    t0 = time.time()
    tasks = alab.prep_tasks(streams.mnist_shift(seed=seed, n_tasks=100, kind="perm", per_task=1000), "mnist")
    C = torch.stack([t["x_cal"][:100].flatten(1).mean(0) for t in tasks])
    X = torch.cat([t["x_val"].flatten(1) for t in tasks]); Y = torch.cat([torch.full((len(t["y_val"]),), t["id"]) for t in tasks])
    r = (torch.cdist(X, C).argmin(1) == Y).float()
    per = r.view(100, -1).mean(1)
    print(f"perm-100 seed {seed}: nearest-centroid routing acc {r.mean():.5f} (min per task {per.min():.3f}), "
          f"{int((1 - r).sum())} misrouted of {len(r)}; {time.time() - t0:.0f}s")
