"""RES-F-MOMENTS: optimiser-moment handling under exact null-space projection (Q-IMPLN-1, Q-B-2; DIRECTIVE §18).

Stream: class-incremental Gaussians (clr.streams.gaussian_class_incremental, 20 tasks x 2 classes, 32-d), the setting of
R2-PROT's plasticity check; BOUNDARIES setting (end_task at true boundaries = when protection is committed; labelled
boundary-aware condition). Learner: clr.protect.constrained.TransactionalLearner, MLP 2x256 float64, Adam lr 1e-3,
10 epochs, batch 32, train_on="event" (one step per presented batch, H3 semantics), 10 protected anchors per task.

Variants (projection x moment handling at each constraint change):
  disp/reset   committed displacement projected, raw gradients feed the moments, moments reset at end_task (= H3)
  disp/carry   same, moments carried across the constraint change
  both/reset   gradient projected before the moments AND committed displacement projected (R2-PROT 'both')
  both/carry   'both', moments carried (stale momentum in newly protected directions removed only at commit)
  both/project 'both', first moment projected onto the new null space at the constraint change, v kept
  grad/reset   gradient-only projection, NO validation (Adam makes it inexact: measures the leak, Prop. A2)
  grad/txn     gradient-only projection + transactional validation (tol 1e-9): every leaking step rolled back
  none/reset   unconstrained Adam (fine-tuning reference)
Metrics: final ACC, just-trained ACC, anchor drift (max rel, bitwise), rollbacks, per-site gradient energy removed and
committed/proposed displacement ratio per task (section 18 monitors).
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch  # noqa: E402

torch.set_num_threads(1)
from clr import streams as S  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, run_stream  # noqa: E402
from clr.metrics import summarize  # noqa: E402
from clr.protect.constrained import TransactionalLearner  # noqa: E402

OUT = os.path.join(ROOT, "results", "RES-F", "MOMENTS")
VARIANTS = {"disp/reset": ("disp", "reset", True), "disp/carry": ("disp", "carry", True),
            "both/reset": ("both", "reset", True), "both/carry": ("both", "carry", True),
            "both/project": ("both", "project", True), "grad/reset": ("grad", "reset", False),
            "grad/txn": ("grad", "reset", True), "none/reset": ("none", "reset", False)}
SEEDS = (0, 1, 2)
N_TASKS = 20


def run(variant: str, seed: int) -> dict:
    proj, mom, val = VARIANTS[variant]
    st = S.gaussian_class_incremental(N_TASKS, 2, 32, seed=seed)
    L = TransactionalLearner(st.in_dim, st.out_dim, "classification", hidden=(256, 256), proj=proj, lr=1e-3,
                             steps=1, batch=32, protect_n=10, moments=mom, validate=val, tol=1e-9, seed=seed,
                             train_on="event", protect_rule="none" if proj == "none" else "segment_first",
                             name=f"txn[{variant}]")
    t0 = time.time()
    r = run_stream(L, st, BOUNDARIES, RunConfig(seed=seed, epochs=10, batch_size=32, eval_every=1, curve_points=4,
                                                max_eval=200))
    sm = summarize(r)
    out = {"variant": variant, "seed": seed, "summary": {k: v for k, v in sm.items() if k != "resources_final"},
           "R": r.R.tolist(), "anchor_drift": L.anchor_drift(), "rollbacks": L.n_rollbacks, "commits": L.n_commits,
           "history": L.history, "monitors_final": L.monitors(), "wall_s": time.time() - t0}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    for seed in SEEDS:
        for v in VARIANTS:
            name = f"{v.replace('/', '-')}__{seed}"
            p = os.path.join(OUT, name + ".json")
            if os.path.exists(p + ".DONE"):
                continue
            print("start", name, time.strftime("%H:%M:%S"), flush=True)
            try:
                res = run(v, seed)
                with open(p + ".tmp", "w") as f:
                    json.dump(res, f, default=float)
                os.replace(p + ".tmp", p)
                open(p + ".DONE", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
                s = res["summary"]
                print("done", name, round(res["wall_s"], 1), "acc", round(s["acc_final"], 3), "jt",
                      round(s["learning_acc"], 3), "drift", res["anchor_drift"].get("max_rel"), "rb", res["rollbacks"],
                      flush=True)
            except Exception:
                open(p + ".FAILED", "w").write(traceback.format_exc())
                print("FAILED", name, traceback.format_exc()[-500:], flush=True)


if __name__ == "__main__":
    main()
