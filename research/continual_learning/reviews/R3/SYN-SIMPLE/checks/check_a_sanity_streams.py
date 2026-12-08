"""Feasibility check A (SYN-SIMPLE): REX vs reservoir replay on the IMPL-N sanity streams (NOT E-B families).

Question: does an exact ridge readout on a replay-trained, versioned encoder remove the class-incremental failure of
plain replay (cls: replay 0.646 vs analytic RF 0.990, results/baselines_sanity) and keep replay's level on the
compositional regression stream (comp: replay 0.760, analytic 0.772, joint 0.782)?  Same protocol as
results/baselines_sanity/run_sanity.py (BOUNDARIES setting, batch 16, epochs 5, lr 3e-3, Adam, MLP 128-128); REX never
uses boundaries.  Dev-only feasibility evidence [EMP-ours, single team, 3 seeds], not an evaluator result.

    PYTHONPATH=src taskset -c 54 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      /workspace/venvs/clr/bin/python reviews/R3/SYN-SIMPLE/checks/check_a_sanity_streams.py [cls|comp] [arm...]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

torch.set_num_threads(1)
from clr import BOUNDARIES, RunConfig, run_stream, streams  # noqa: E402
from clr.neural_replay import Replay  # noqa: E402
from rex import REX  # noqa: E402

OUT = os.path.join(HERE, "out_a")
os.makedirs(OUT, exist_ok=True)
CFG = dict(batch_size=16, epochs=5, eval_every=1, curve_points=8)


def make_stream(name, seed):
    if name == "cls":
        return streams.gaussian_class_incremental(n_tasks=20, seed=seed), []
    s, held = streams.split_heldout(streams.compositional_nonlinear(n_tasks=50, seed=seed))
    return s, held


def arms(name):
    M = 200 if name == "cls" else 500           # the sanity comparison's budgets
    return {
        "replay": lambda st, s: Replay(st.in_dim, st.out_dim, st.kind, budget=M, lr=3e-3, seed=s),
        "replay_all": lambda st, s: Replay(st.in_dim, st.out_dim, st.kind, budget=10 ** 6, lr=3e-3, seed=s),
        "rex": lambda st, s: REX(st.in_dim, st.out_dim, st.kind, archive=M, lr=3e-3, steps=1, seed=s,
                                 commit_every=20, lam_phi=1.0),
        "rex_nogate": lambda st, s: REX(st.in_dim, st.out_dim, st.kind, archive=M, lr=3e-3, steps=1, seed=s,
                                        commit_every=20, lam_phi=1.0, gate=False),
        "rex_frozen_v0": lambda st, s: REX(st.in_dim, st.out_dim, st.kind, archive=M, lr=3e-3, steps=1, seed=s,
                                           commit_every=0, lam_phi=1.0),
    }


def main():
    name = sys.argv[1]
    want = sys.argv[2:] or list(arms(name))
    for arm in want:
        for seed in (0, 1, 2):
            path = os.path.join(OUT, f"{name}__{arm}__{seed}.json")
            if os.path.exists(path):
                continue
            st, held = make_stream(name, seed)
            L = arms(name)[arm](st, seed)
            t0 = time.time()
            r = run_stream(L, st, BOUNDARIES, RunConfig(seed=seed, **CFG))
            R = r.R
            final = R[-1]
            T = R.shape[1]
            forg = [max(0.0, np.nanmax(R[i:, i]) - final[i]) for i in range(T - 1)]
            rec = {"stream": name, "arm": arm, "seed": seed, "final": float(np.mean(final)),
                   "min_task": float(np.min(final)), "forget_mean": float(np.mean(forg)),
                   "forget_max": float(np.max(forg)),
                   "learn": float(np.mean([c[-1] for c in r.curves])),
                   "heldout": float(np.mean([t.score(L.predict(t.x_test)) for t in held])) if held else None,
                   "resources": {k: (v if not isinstance(v, (np.floating, np.integer)) else v.item())
                                 for k, v in L.resources().items() if not isinstance(v, (dict, list))},
                   "wall_s": time.time() - t0}
            if hasattr(L, "log"):
                rec["gate_log_tail"] = L.log["gate"][-5:]
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(rec, f, indent=1, default=float)
            os.replace(tmp, path)
            print(name, arm, seed, f"final={rec['final']:.3f} min={rec['min_task']:.3f} "
                  f"forg={rec['forget_mean']:.3f} learn={rec['learn']:.3f} held={rec['heldout']} "
                  f"bytes={rec['resources'].get('persistent_bytes')} wall={rec['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
