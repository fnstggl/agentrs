"""Shared helpers for H1 experiments: thread caps, a lean continual-evaluation loop, CI aggregation, JSON output."""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))           # research/continual_learning
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
RESULTS = os.path.abspath(os.path.join(HERE, "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

import numpy as np  # noqa: E402

from clr.metrics import mean_ci  # noqa: E402


def save_json(name: str, obj) -> str:
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return path


def ci(vals) -> dict:
    m, lo, hi = mean_ci(list(vals))
    return {"mean": m, "lo": lo, "hi": hi, "n": len(list(vals)), "values": [float(v) for v in vals]}


def peak_rss_gb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def continual_eval(learner, tasks, heldout=(), eval_every: int = 10, diag: bool = True, batch: int = 0,
                   max_eval: int = 0) -> dict:
    """Train on tasks in order (whole task as one batch unless `batch`>0). Records
    diag[t] = score on task t right after training t (if diag), rows R[k] over all trained tasks at checkpoints,
    held-out scores at checkpoints, wall time, resources."""
    T = len(tasks)
    dg = np.full(T, np.nan)
    rows, held_rows, ev = [], [], []
    t0 = time.time()

    def sc(task):
        x, y = (task.x_test, task.y_test) if not max_eval else (task.x_test[:max_eval], task.y_test[:max_eval])
        import dataclasses
        sub = dataclasses.replace(task, x_test=x, y_test=y)
        return sub.score(learner.predict(x))

    for t, task in enumerate(tasks):
        if batch:
            for s in range(0, len(task.x_train), batch):
                learner.observe(task.x_train[s:s + batch], task.y_train[s:s + batch])
        else:
            learner.observe(task.x_train, task.y_train)
        learner.end_task(None)
        if diag:
            dg[t] = sc(task)
        if (t + 1) % eval_every == 0 or t == T - 1:
            row = np.full(T, np.nan)
            for i in range(t + 1):
                row[i] = sc(tasks[i])
            rows.append(row)
            held_rows.append([sc(h) for h in heldout])
            ev.append(t)
    R = np.vstack(rows)
    fin = R[-1]
    best = np.nanmax(np.vstack([R, dg[None]]) if diag else R, axis=0)
    out = {"learner": getattr(learner, "name", "?"), "T": T, "eval_rows": ev, "R": R, "diag": dg,
           "acc_final": float(np.mean(fin)), "acc_final_min": float(np.min(fin)),
           "learning_acc": float(np.nanmean(dg)) if diag else float("nan"),
           "forgetting_mean": float(np.mean((best - fin)[:-1])) if T > 1 else 0.0,
           "forgetting_max": float(np.max((best - fin)[:-1])) if T > 1 else 0.0,
           "heldout_rows": held_rows, "heldout_final": float(np.mean(held_rows[-1])) if heldout else float("nan"),
           "wall_s": time.time() - t0, "resources": learner.resources(), "peak_rss_gb": peak_rss_gb()}
    return out
