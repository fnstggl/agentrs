"""R2-PROT on H3: the exact-anchor + task-agnostic router combination (kns-ridge-m2) end-to-end (Prop C1, §11 A vs C).

H3 reports anchor exactness with the STORED context (audit_report uses the anchor's own context id = oracle routing).
Here, over a 100-task class-incremental stream (H3's cig setting: 2 classes/task, d=32, 2x256, Adam 1e-3, 10 epochs,
2 anchors/task, binary keys, exact cumulative ridge router on 1024 random ReLU features), every 10 tasks we measure on
ALL anchors so far:
  - stored-computation deviation (context given)                       -> what H3 audits
  - end-to-end deviation and argmax flips (router decides the context) -> what a user of the model gets
  - anchors whose route differs from their own context, and route churn since the previous check
and at the end the per-task test accuracy (forgetting) and the router's test routing accuracy.

Run (from research root):
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONPATH=src taskset -c 49 /workspace/venvs/clr/bin/python reviews/R2/checks/R2-PROT_on_H3_router.py [seed]
Output: reviews/R2/checks/R2-PROT_on_H3_router_s<seed>.json (+ .out)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
H3 = os.path.join(ROOT, "proposals", "H3", "proto")
sys.path.insert(0, H3)
sys.path.insert(0, os.path.join(ROOT, "src"))
torch.set_num_threads(1)
from learners import H3Learner  # noqa: E402
from clr import streams as S  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, run_stream  # noqa: E402


class Watch:
    def __init__(self, L, every=10):
        self.L, self.name, self.every, self.t, self.log, self.prev_routes = L, L.name, every, 0, [], None

    def observe(self, x, y, task_id=None):
        self.L.observe(x, y, task_id)

    def predict(self, x, task_id=None):
        return self.L.predict(x, task_id)

    def resources(self):
        return self.L.resources()

    def end_task(self, task_id=None):
        self.L.end_task(task_id)
        self.t += 1
        if self.t % self.every:
            return
        L = self.L
        P = np.concatenate([a[0] for a in L.audit])
        C = np.concatenate([np.full(len(a[0]), a[1]) for a in L.audit])
        REF = np.concatenate([a[2] for a in L.audit])
        with torch.no_grad():
            stored = np.concatenate([L.net.forward(a[0], a[1]).numpy() for a in L.audit])
        e2e = L.predict(P)
        routes = L.route(P)
        sc = np.maximum(np.abs(REF).max(1), 1e-12)
        rec = {"tasks_seen": self.t, "anchors": int(len(P)),
               "stored_max_rel_dev": float((np.abs(stored - REF).max(1) / sc).max()),
               "e2e_max_rel_dev": float((np.abs(e2e - REF).max(1) / sc).max()),
               "e2e_rows_rel_dev_gt_1e-9": int(((np.abs(e2e - REF).max(1) / sc) > 1e-9).sum()),
               "e2e_argmax_flips": int((e2e.argmax(1) != REF.argmax(1)).sum()),
               "route_wrong": int((routes != C).sum()),
               "route_churn_since_prev": None if self.prev_routes is None else
               int((routes[:len(self.prev_routes)] != self.prev_routes).sum())}
        self.prev_routes = routes
        self.log.append(rec)
        print(json.dumps(rec), flush=True)


def main(seed=0):
    t0 = time.time()
    st = S.gaussian_class_incremental(100, 2, 32, seed=seed)
    L = H3Learner(st.in_dim, st.out_dim, True, "kns-ridge-m2", seed=seed, lr=1e-3, hidden=(256, 256),
                  protect="exact", protect_set=2, key_kind="binary", router="ridge")
    W = Watch(L, every=10)
    r = run_stream(W, st, BOUNDARIES, RunConfig(seed=seed, epochs=10, batch_size=32, eval_every=100, curve_points=1,
                                                 max_eval=200))
    final = r.R[-1]
    just = np.array([c[-1] for c in r.curves])
    forg = just - final
    out = {"seed": seed, "anchor_log": W.log, "final_acc_mean": float(final.mean()), "final_acc_min": float(final.min()),
           "worst_task_drop_vs_just_trained": float(forg[:-1].max()),
           "tasks_with_drop_gt_0.1": int((forg[:-1] > 0.1).sum()),
           "routing_acc_test": L.routing_accuracy(st.tasks), "wall_s": time.time() - t0}
    print(json.dumps({k: v for k, v in out.items() if k != "anchor_log"}), flush=True)
    p = os.path.join(HERE, f"R2-PROT_on_H3_router_s{seed}.json")
    with open(p + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
