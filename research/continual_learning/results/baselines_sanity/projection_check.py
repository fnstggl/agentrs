#!/usr/bin/env python
"""Measures what tests/test_neural.py asserts about OGD / GPM projections (directive §8), and prints the numbers.

Setup: task 0 = linear regression with inputs in a random 3-d subspace of R^8; task 1 = full-dimensional inputs, a
different linear target. Learners: linear model (hidden=()) and a 1-hidden-layer MLP (64 ReLU), float64, threshold 1
(GPM) / all-output gradients of every task-0 training sample (OGD). After task 0 the protected outputs are recorded;
after 60 steps on task 1 we report: max |change of task-0 outputs| on the protected (training) inputs and on held-out
task-0 inputs, the relative component of the applied displacement inside the protected subspace (mean / max over
steps), and how much task 1 was learned. Output: projection_check.json next to this file.

  PYTHONPATH=src python results/baselines_sanity/projection_check.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))

from clr.core import Stream, Task  # noqa: E402
from clr.neural import GPM, OGD, set_threads  # noqa: E402


def subspace_stream(in_dim=8, sub=3, n=24, seed=0) -> Stream:
    r = np.random.default_rng(seed)
    U = np.linalg.qr(r.standard_normal((in_dim, sub)))[0]
    W0, W1 = r.standard_normal((in_dim, 2)), r.standard_normal((in_dim, 2))
    x0, x0t = r.standard_normal((n, sub)) @ U.T, r.standard_normal((n, sub)) @ U.T
    x1, x1t = r.standard_normal((n, in_dim)), r.standard_normal((n, in_dim))
    return Stream("subspace", [Task(0, "regression", x0, x0 @ W0, x0t, x0t @ W0),
                               Task(1, "regression", x1, x1 @ W1, x1t, x1t @ W1)], in_dim, 2, "regression")


def measure(L, s: Stream, steps=60) -> dict:
    t0, t1 = s.tasks
    for i in range(0, len(t0.x_train), 8):
        L.observe(t0.x_train[i:i + 8], t0.y_train[i:i + 8])
    L.end_task()
    p_tr, p_te = L.predict(t0.x_train), L.predict(t0.x_test)
    l_before = float(((L.predict(t1.x_train) - t1.y_train) ** 2).mean())
    for k in range(steps):
        i = (8 * k) % len(t1.x_train)
        L.observe(t1.x_train[i:i + 8], t1.y_train[i:i + 8])
    cur = L.diagnostics(t0.x_test)["protected_component_current"]
    return {"drift_protected_inputs": float(np.abs(L.predict(t0.x_train) - p_tr).max()),
            "drift_heldout_task0_inputs": float(np.abs(L.predict(t0.x_test) - p_te).max()),
            "displacement_component_ratio_mean": cur["ratio_mean"], "displacement_component_ratio_max": cur["ratio_max"],
            "task1_train_mse_before": l_before,
            "task1_train_mse_after": float(((L.predict(t1.x_train) - t1.y_train) ** 2).mean()),
            "saturation": L.saturation_log[-1]}


def main():
    set_threads(2)
    out = {}
    for seed in range(3):
        s = subspace_stream(seed=seed)
        for hidden in ((), (64,)):
            for cls in (GPM, OGD):
                extra = dict(threshold=1.0, gpm_samples=64) if cls is GPM else dict(ogd_samples=64, outputs="all")
                for proj, opt, lr in (("disp", "adam", 0.05), ("grad", "adam", 0.05), ("grad", "sgd", 0.05),
                                      ("disp", "sgd_mom", 0.05), ("grad", "sgd_mom", 0.05)):
                    o = "sgd" if opt.startswith("sgd") else "adam"
                    mom = 0.9 if opt == "sgd_mom" else 0.0
                    L = cls(8, 2, "regression", proj=proj, hidden=hidden, optimizer=o, momentum=mom, lr=lr,
                            dtype="float64", seed=seed, **extra)
                    key = f"{cls.__name__}|hidden={list(hidden)}|proj={proj}|opt={opt}|seed={seed}"
                    out[key] = measure(L, s)
                    m = out[key]
                    print(f"{key:55s} drift(prot)={m['drift_protected_inputs']:.2e} "
                          f"drift(heldout t0)={m['drift_heldout_task0_inputs']:.2e} "
                          f"ratio max={m['displacement_component_ratio_max']:.2e} "
                          f"t1 mse {m['task1_train_mse_before']:.2f}->{m['task1_train_mse_after']:.2f}")
    with open(os.path.join(HERE, "projection_check.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
