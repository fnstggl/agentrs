"""R2-NUM check on H1 T7 (bit-exact protection in the routed block memory): what happens when the "canonical query
path" assumption is violated? H1 measured last-bit differences (<= 8.9e-16 for routed) between batched and single
queries. The router itself is a floating-point computation, r(x) = bits of sign(x P): if x P is computed with a
different summation order (batch vs single row, different BLAS kernel), an input within rounding distance of a
hyperplane can be routed to a DIFFERENT block, i.e. an O(1) change instead of a last-bit change.

Run (from research root):
  PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /workspace/venvs/clr/bin/python reviews/R2/checks/R2-NUM_on_H1_routing_flip.py

Uses H1's own RoutedBlockMemory / LSHRouter (read-only import). Three input families:
  random      x ~ N(0, I)                                  (H1's E9 inputs)
  near_plane  x = g - (g.p1) p1 + delta p1, |delta| ~ 1e-17 |g| (adversarial: within rounding of hyperplane 1)
  lattice     integer-valued inputs (discrete states), x in {-2..2}^d
For each: route every x alone (1-row matmul), inside a batch of 4,096, and with a different column/K order
(sum of two half-dot-products, emulating a different blocking); count disagreements; for disagreeing protected
queries, the prediction change.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "H1", "proto"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from hdam import RoutedBlockMemory  # noqa: E402

t0 = time.time()
IN, BITS, B = 64, 8, 64
rng = np.random.default_rng(2026)
L = RoutedBlockMemory(IN, 1, BITS, B, "relu", 1e-3, 0)
Xs = rng.standard_normal((20000, IN)); Ys = rng.standard_normal((20000, 1))
L.observe(Xs, Ys)
L.protect(range(L.nb))  # protect everything: any change of prediction is a protection failure
P = L.router.P
p1 = P[:, 0] / np.linalg.norm(P[:, 0])


def route_split(x):
    """same router, but x P summed as (first half) + (second half) of the input coordinates."""
    h = IN // 2
    v = x[:, :h] @ P[:h] + x[:, h:] @ P[h:]
    return (v > 0).astype(np.int64) @ L.router.pow


def families(n=4096):
    g = rng.standard_normal((n, IN))
    near = g - np.outer(g @ p1, p1)
    near = near + np.outer(rng.standard_normal(n) * 1e-17 * np.linalg.norm(g, axis=1), p1)
    lat = rng.integers(-2, 3, size=(n, IN)).astype(float)
    return {"random": g, "near_plane": near, "lattice": lat}


OUT = {"D": L.D, "bits": BITS, "block_dim": B, "families": {}}
for name, X in families().items():
    r_batch = L.router(X)
    r_single = np.array([L.router(X[i:i + 1])[0] for i in range(len(X))])
    r_split = route_split(X)
    v = X @ P
    p_batch = L.predict(X)[:, 0]
    p_single = np.array([L.predict(X[i:i + 1])[0, 0] for i in range(len(X))])
    dis = np.flatnonzero(r_batch != r_single)
    dis2 = np.flatnonzero(r_batch != r_split)
    # the prediction a query would get if routed by the split-order router (different block)
    Zl = L.floc(X)
    p_split = np.einsum("nb,nbm->nm", Zl, L.Wl[r_split])[:, 0]
    OUT["families"][name] = {
        "n": int(len(X)),
        "min_abs_projection_over_norm": float(np.min(np.abs(v) / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-300))),
        "route_batch_vs_single_disagree": int(len(dis)),
        "route_batch_vs_split_order_disagree": int(len(dis2)),
        "pred_batch_vs_single_bitwise_diff": int(np.sum(p_batch != p_single)),
        "pred_batch_vs_single_max_abs": float(np.max(np.abs(p_batch - p_single))),
        "pred_change_when_split_router_disagrees_max_abs": float(np.max(np.abs(p_batch - p_split)[dis2])) if len(dis2) else 0.0,
        "pred_scale": float(np.max(np.abs(p_batch))),
    }
    print(name, OUT["families"][name], flush=True)

OUT["cpu_seconds"] = time.process_time(); OUT["wall_seconds"] = time.time() - t0
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "R2-NUM_on_H1_routing_flip.json"), "w") as f:
    json.dump(OUT, f, indent=1)
