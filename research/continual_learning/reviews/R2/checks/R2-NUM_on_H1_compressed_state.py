"""R2-NUM check on H1 T2 (storage wall): for DENSE relu features of a 1-D input, V = span{z z^T} is a space of
piecewise-quadratic functions with D-1 knots, so K = dim V is O(D), not D(D+1)/2. T2(a) then gives an exact state of
K + Dm + 1 numbers. This script builds that state and checks that it reproduces the joint ridge solution.
(The first attempt, part c2 of R2-NUM_on_H1_solvers.py, took the basis from N(0,1) samples only, which leave the outer
knot intervals unexplored; reconstruction then failed: 0.076 prediction error. Kept there as a record.)

Run (from research root):
  PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /workspace/venvs/clr/bin/python reviews/R2/checks/R2-NUM_on_H1_compressed_state.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from clr.analytic import FeatureMap  # noqa: E402

OUT = {"rows": []}
for Dk in [40, 160]:
    fm = FeatureMap("relu", 1, Dk - 1, seed=1, scale=1.0, bias=True)
    knots = np.sort(-fm.b / fm.W[0])
    edges = np.concatenate([[knots[0] - 10.0], knots, [knots[-1] + 10.0]])
    rng = np.random.default_rng(0)
    # 6 points inside every knot interval (quadratic pieces need 3; 6 for safety), incl. the two unbounded ends
    Xb = np.concatenate([rng.uniform(a, b, size=6) for a, b in zip(edges[:-1], edges[1:])])[:, None]
    iu = np.triu_indices(Dk)
    Zb = fm(Xb)
    Pm = (Zb[:, :, None] * Zb[:, None, :])[:, iu[0], iu[1]]
    U, sv, Vt = np.linalg.svd(Pm, full_matrices=False)
    K = int(np.sum(sv / sv[0] > 1e-11))
    Vb = Vt[:K]
    for scale_h in [1.0, 3.0]:
        Xh = rng.standard_normal((20000, 1)) * scale_h
        Yh = np.sin(2 * Xh) + 0.1 * rng.standard_normal((20000, 1))
        Zh = fm(Xh)
        S = Zh.T @ Zh; Bv = Zh.T @ Yh
        coords = Vb @ S[iu]                    # K numbers: the compressed exact statistic
        s_rec = Vb.T @ coords
        S_rec = np.zeros((Dk, Dk)); S_rec[iu] = s_rec; S_rec = S_rec + S_rec.T - np.diag(np.diag(S_rec))
        lam = 1e-3
        W_full = np.linalg.solve(S + lam * np.eye(Dk), Bv)
        W_rec = np.linalg.solve(S_rec + lam * np.eye(Dk), Bv)
        Xq = np.linspace(-4 * scale_h, 4 * scale_h, 801)[:, None]
        row = {"D": Dk, "K_full": int(len(iu[0])), "K_exact_numerical": K, "piecewise_quadratic_bound_3*D": 3 * Dk,
               "history_input_std": scale_h,
               "state_numbers_full(S packed + B + n)": int(len(iu[0]) + Dk + 1),
               "state_numbers_compressed(K + B + n)": int(K + Dk + 1),
               "S_reconstruction_max_rel": float(np.max(np.abs(S_rec - S)) / np.max(np.abs(S))),
               "pred_max_abs_diff_full_vs_compressed": float(np.max(np.abs(fm(Xq) @ (W_full - W_rec)))),
               "pred_scale": float(np.max(np.abs(fm(Xq) @ W_full)))}
        OUT["rows"].append(row)
        print(json.dumps(row), flush=True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "R2-NUM_on_H1_compressed_state.json"), "w") as f:
    json.dump(OUT, f, indent=1)
