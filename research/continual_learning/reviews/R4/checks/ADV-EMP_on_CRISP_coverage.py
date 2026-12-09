"""ADV-EMP (Round 4) counterexample check on CRISP's coverage bound G4 (m/(m+1), "distribution-free and dimension-free"),
on the Case-1 invariant G2 ("every observed point lies, from the moment it is observed, inside the box of some region"),
and on what both mean for sealed-mode retention — using the design's prototypes (reviews/R3/SYN-WILD/checks/crisp0.py
and crisp0b.py, read-only): CRISP-0 sealed (pre-registered W2-sealed) and CRISP-0c sealed (Crisp0b, seal_revert=True).

Smallest world (E-B7 in miniature, regression k = 1, batch 16, dev seeds 6-7):
  capability A (40 batches = 640 rows): x ~ D_A truncated to x_1 <= 2.5, where the truth is EXACTLY affine;
  capability B (40 batches): x ~ N(4 e_1, I) truncated to x_1 >= 3.5, where the truth adds a nonlinear term;
  truth f(x) = w.x + b + clip(x_1 - 2.5, 0, 1) * h(x), h = sinusoids + pair products (E-B7's h).
D_A and the delivery order are varied:
  iid     D_A = N(0, I_d), rows in i.i.d. order (the exchangeable case G4 is about)
  sorted  D_A = N(0, I_d), the same 640 rows delivered sorted along a random direction (a sweep: within-capability
          temporal correlation; the marginal is unchanged)
  t3      D_A = Student-t(3) / sqrt(3) per coordinate, i.i.d. order (heavy tails)
  d in {4, 16}.
Measured (the evaluator side keeps every stream row; the learner never sees them twice):
  coverage of 2,000 fresh i.i.d. draws of D_A by A's region boxes at the end of A (G4 claims >= 640/641 = 0.998 under
  exchangeability with a calibration-independent score);
  G2: fraction of A's stream rows outside every region box at the end of A, and at the end of the run whether the
  learner's evidence matrix equals the statistics recomputed from all stream rows on the final basis (Case-1 exactness);
  retention of A on fresh inputs after B: bitwise-unchanged fraction, max |delta f|, normalised forgetting (R^2 drop),
  split by covered / uncovered inputs; B's acquisition R^2.

    PYTHONPATH=src taskset -c <cpu> env OMP_NUM_THREADS=1 ... python reviews/R4/checks/ADV-EMP_on_CRISP_coverage.py
Outputs reviews/R4/checks/ADV-EMP_out/cov_<var>_<delivery>_d<d>_s<seed>.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "reviews", "R3", "SYN-WILD", "checks"))
from crisp0 import Crisp0  # noqa: E402
from crisp0b import Crisp0b  # noqa: E402

OUT = os.path.join(HERE, "ADV-EMP_out")
os.makedirs(OUT, exist_ok=True)
NB, B = 40, 16
B_MU, B_LO, TAG = 4.0, 3.5, ""      # "near" (CLI): B ~ N(3.5 e_1, I) truncated to x_1 >= 2.5 (no gap to A's support)


class Truth:
    def __init__(self, d, seed):
        r = np.random.default_rng(seed + 900)
        self.w = r.standard_normal(d) / (2 * math.sqrt(d))
        self.b = float(r.standard_normal() * 0.2)
        U = r.standard_normal((6, d))
        self.U = U / np.linalg.norm(U, axis=1, keepdims=True)
        self.p = r.uniform(0, 2 * np.pi, 6)
        self.a = r.standard_normal(6) * math.sqrt(2 / 6)
        self.pairs = [tuple(sorted(r.choice(d, 2, replace=False).tolist())) for _ in range(2)]

    def __call__(self, X):
        h = np.sin(3.0 * X @ self.U.T + self.p) @ self.a
        for i, j in self.pairs:
            h = h + 0.5 * X[:, i] * X[:, j]
        return (X @ self.w + self.b + np.clip(X[:, 0] - 2.5, 0, 1) * h)[:, None]


def draw_A(r, n, d, kind):
    out = []
    while sum(len(o) for o in out) < n:
        if kind == "t3":
            X = r.standard_t(3, (2 * n, d)) / math.sqrt(3)
        else:
            X = r.standard_normal((2 * n, d))
        out.append(X[X[:, 0] <= 2.5])
    return np.concatenate(out)[:n]


def draw_B(r, n, d):
    out = []
    while sum(len(o) for o in out) < n:
        X = r.standard_normal((2 * n, d))
        X[:, 0] += B_MU
        out.append(X[X[:, 0] >= B_LO])
    return np.concatenate(out)[:n]


def build(var, d, seed):
    if var == "W2-sealed":
        return Crisp0(d, 1, shared="affine", mode="sealed", grow=True, certify=True, seed=seed)
    if var == "0c-sealed":
        return Crisp0b(d, 1, shared="affine", mode="sealed", grow=True, certify=True, seed=seed, seal_revert=True)
    raise ValueError(var)


def in_boxes(X, boxes):
    m = np.zeros(len(X), bool)
    for lo, hi in boxes:
        m |= np.all((X >= lo) & (X <= hi), axis=1)
    return m


def r2(P, Y):
    return float(1 - np.mean((P - Y) ** 2) / np.var(Y))


def run(var, kind, d, seed):
    path = os.path.join(OUT, f"cov{TAG}_{var}_{kind}_d{d}_s{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    t0 = time.time()
    f = Truth(d, seed)
    r = np.random.default_rng(seed + 31)
    XA = draw_A(r, NB * B, d, "t3" if kind == "t3" else "gauss")
    if kind == "sorted":
        v = r.standard_normal(d)
        v /= np.linalg.norm(v)
        XA = XA[np.argsort(XA @ v)]
    XB = draw_B(r, NB * B, d)
    YA = f(XA) + 0.02 * r.standard_normal((len(XA), 1))
    YB = f(XB) + 0.02 * r.standard_normal((len(XB), 1))
    L = build(var, d, seed)
    for i in range(NB):
        L.observe(XA[i * B:(i + 1) * B], YA[i * B:(i + 1) * B])
    boxes_A = [rg.box() for rg in L.regions]
    W_A, nb_A = L.W.copy(), len(L.blocks)
    stream_out_A = float(np.mean(~in_boxes(XA, boxes_A)))
    rf = np.random.default_rng(seed + 77)
    XF = draw_A(rf, 2000, d, "t3" if kind == "t3" else "gauss")
    YF = f(XF)
    P_snap = L.predict(XF)
    cov = in_boxes(XF, boxes_A)
    for i in range(NB):
        L.observe(XB[i * B:(i + 1) * B], YB[i * B:(i + 1) * B])
    P_end = L.predict(XF)
    same = np.all(P_snap == P_end, axis=1)
    # Case-1 exactness: recompute the statistics from every stream row on the final basis
    Xall = np.concatenate([XA, XB])
    Yall = np.concatenate([YA, YB])
    Phi = L.phi(Xall)
    A_re, B_re = Phi.T @ Phi, Phi.T @ Yall
    nz_past = 0
    for b in L.blocks:
        if not b.is_global:
            nz_past += int(np.sum(b.gate(XA)))
    res = {"variant": var, "delivery": kind, "d": d, "seed": seed, "B_mu": B_MU, "B_lo": B_LO,
           "m_A": int(len(XA)), "conformal_claim": len(XA) / (len(XA) + 1.0),
           "n_regions_end_A": len(boxes_A), "coverage_fresh_A": float(np.mean(cov)),
           "stream_rows_A_outside_every_box_end_A": stream_out_A,
           "stream_rows_A_inside_some_local_gate_end": nz_past,
           "evidence_A_max_abs_err": float(np.max(np.abs(A_re - L.A))),
           "evidence_A_rel_err": float(np.max(np.abs(A_re - L.A)) / np.max(np.abs(A_re))),
           "evidence_B_rel_err": float(np.max(np.abs(B_re - L.B)) / np.max(np.abs(B_re))),
           "A_bitwise_unchanged_frac": float(np.mean(same)),
           "A_bitwise_unchanged_frac_covered": float(np.mean(same[cov])) if cov.any() else None,
           "A_bitwise_unchanged_frac_uncovered": float(np.mean(same[~cov])) if (~cov).any() else None,
           "A_max_abs_change": float(np.max(np.abs(P_snap - P_end))),
           "A_r2_snap": r2(P_snap, YF), "A_r2_end": r2(P_end, YF),
           "A_forgetting": max(0.0, r2(P_snap, YF) - r2(P_end, YF)),
           "A_mse_change_uncovered": (float(np.mean((P_end[~cov] - YF[~cov]) ** 2) - np.mean((P_snap[~cov] - YF[~cov]) ** 2))
                                      if (~cov).any() else None),
           "B_r2_end": r2(L.predict(XB[-200:]), f(XB[-200:])),
           "local_blocks": sum(not b.is_global for b in L.blocks), "seal_batch": L.log.get("seal_batch"),
           "growth_batches": [g["batch"] for g in L.log["growth_events"]], "wall_s": time.time() - t0}
    with open(path + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    os.replace(path + ".tmp", path)
    return res


if __name__ == "__main__":
    if "near" in sys.argv[1:]:
        B_MU, B_LO, TAG = 3.5, 2.5, "near"
    for var in ("0c-sealed", "W2-sealed"):
        for d in (4, 16):
            for kind in ("iid", "sorted", "t3"):
                for s in (6, 7):
                    try:
                        x = run(var, kind, d, s)
                    except Exception:
                        print("FAILED", var, kind, d, s, traceback.format_exc()[-600:], flush=True)
                        continue
                    print(f"{TAG} {var} {kind} d={d} s={s}: cov={x['coverage_fresh_A']:.3f} (claim {x['conformal_claim']:.3f}) "
                          f"streamOut={x['stream_rows_A_outside_every_box_end_A']:.3f} pastInGate={x['stream_rows_A_inside_some_local_gate_end']} "
                          f"evidErr={x['evidence_A_rel_err']:.2e} bit={x['A_bitwise_unchanged_frac']:.3f} "
                          f"(cov {x['A_bitwise_unchanged_frac_covered']}, uncov {x['A_bitwise_unchanged_frac_uncovered']}) "
                          f"forg={x['A_forgetting']:.4f} maxd={x['A_max_abs_change']:.3g} B={x['B_r2_end']:.3f} "
                          f"blocks={x['local_blocks']} seal={x['seal_batch']} regions={x['n_regions_end_A']} "
                          f"wall={x['wall_s']:.0f}s", flush=True)
