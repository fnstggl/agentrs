"""ADV-EMP (Round 4) counterexample check on CRISP's certified regions (reviews/R3/SYN-WILD/DESIGN.md G1, G3, BC.2-BC.3,
"what CRISP does not guarantee" (a)), using the design's prototypes (reviews/R3/SYN-WILD/checks/crisp0*.py and
run_checks.build, read-only).

Two questions, one harness (own event loop; same learners as the designers' harness):
 (R) region boundaries + covariate shift (E-B7). The design's distinctive result is bitwise retention of phase-1 on
     its fresh inputs (CRISP-0c sealed). The phase-1 truth is the SAME affine map on the whole inner box ||x||_inf <= r1
     ("zero" mode), so an old capability whose inputs drift slightly inside the inner box has not changed. We score, at
     the end of phase 1 (snapshot) and at the end of the run, (a) the original fresh phase-1 inputs, (b) the same inputs
     widened about each capability's centre by (1 + s), s in {0.25, 0.5, 1.0}, clipped to the inner box (covariate
     shift, truth unchanged), (c) 4,000 uniform inner-box points. Presets: calib (r2 = 1.6, the designers' world) and
     gap (r2 = 1.1: the ramp between the old and the new relation is narrower; every other knob identical).
 (B) BC.3 on FRESH points: for every certified region, the reference function f_ref,k at its last certification is
     reconstructed exactly (blocks are append-only; the deployed W and the block count are recorded at every
     certification by a wrapper that does not change behaviour), and sup |f_end - f_ref,k| is measured on 256 fresh
     uniform points of the certified box and on the 32 audit points, relative to eps_k. BC.3 (PREDICTIONS.md §B):
     "realised sup |Delta f| over fresh in-region inputs <= 2 eps_k in >= 99 % of regions".
Dev seeds 6, 7 (the designers used 0-5). Outputs reviews/R4/checks/ADV-EMP_out/reg_<fam>_<preset>_<var>_s<seed>.json
    PYTHONPATH=src taskset -c <cpu> env OMP_NUM_THREADS=1 ... python reviews/R4/checks/ADV-EMP_on_CRISP_regions.py <filters>
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "reviews", "R3", "SYN-WILD", "checks"))
import torch  # noqa: E402

torch.set_num_threads(1)
import run_checks as rc  # noqa: E402
from crisp0 import Crisp0  # noqa: E402
from clr.bench import make  # noqa: E402
import clr.bench.calibrate as cal  # noqa: E402

OUT = os.path.join(HERE, "ADV-EMP_out")
os.makedirs(OUT, exist_ok=True)
PRESETS = {("E-B7", "calib"): {}, ("E-B7", "gap"): {"r2": 1.1}, ("E-B3", "calib"): {}}
SEEDS = (6, 7)


def eb7_truth(ep):
    P, cfg = ep.private, ep.config
    w, b0, U, phi, a, pairs, alpha = P["w"], P["b"], P["U"], P["phi"], P["a"], P["pairs"], P["alpha_hist"]
    r1, r2, _ = P["radii"]

    def f(x):
        g = alpha + (1 - alpha) * np.clip((np.abs(x).max(1) - r1) / (r2 - r1), 0.0, 1.0)
        h = np.sin(cfg["omega"] * x @ U.T + phi) @ a
        for i, j in pairs:
            h = h + cfg["beta"] * x[:, i] * x[:, j]
        return (x @ w + b0 + g * h)[:, None]
    return f


def predict_with(L, nb, W, X):
    """the deployed function of learner L when it had its first nb blocks and weights W (blocks are immutable)."""
    out = np.zeros((len(X), L.k))
    s = 0
    for b in L.blocks[:nb]:
        sl = slice(s, s + b.dim)
        s += b.dim
        if b.is_global:
            out = out + b.feats(X) @ W[sl]
        else:
            g = b.gate(X)
            if g.any():
                out[g] = out[g] + b.rf.raw(X[g]) @ W[sl]
    return out


def instrument(L):
    """record (version, n_blocks, W) at every certification; behaviour unchanged."""
    L._adv_refs = {}
    orig = L._certify

    def wrapped(r, *a, **kw):
        orig(r, *a, **kw)
        L._adv_refs[r.rid] = (r.cert["version"], len(L.blocks), L.W.copy())
    L._certify = wrapped
    return L


def in_boxes(X, boxes):
    m = np.zeros(len(X), bool)
    for lo, hi in boxes:
        m |= np.all((X >= lo) & (X <= hi), axis=1)
    return m


def in_local_gates(L, X):
    m = np.zeros(len(X), bool)
    for b in L.blocks:
        if not b.is_global:
            m |= b.gate(X)
    return m


def r2(P, Y):
    return float(1 - np.mean((P - Y) ** 2) / np.var(Y))


def run(fam, pre, var, seed):
    name = f"reg_{fam}_{pre}_{var}_s{seed}"
    path = os.path.join(OUT, name + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    t0 = time.time()
    ep = make(fam, dict(PRESETS[(fam, pre)]), seed)
    L = instrument(rc.build(fam, ep, var, seed))
    snap_at = ep.boundaries[ep.config["n_phase1"] - 1] - 1 if fam == "E-B7" else len(ep.train_events) // 2
    snap_boxes = None
    for i, ev in enumerate(ep.train_events):
        L.observe(ev["x"], ev["y"])
        if i == snap_at:
            snap_W, snap_nb = L.W.copy(), len(L.blocks)
            snap_boxes = [r.box() for r in L.regions]
    res = {"family": fam, "preset": pre, "variant": var, "seed": seed, "config": ep.config,
           "resources": cal._jsonable(L.resources()), "log": cal._jsonable(L.log)}
    rng = np.random.default_rng(seed + 12345)
    # ---------------- (R) E-B7: original / widened / inner-box inputs
    if fam == "E-B7":
        f = eb7_truth(ep)
        r1 = ep.private["radii"][0]
        caps = [c for c in ep.capabilities if c.capability_id.startswith("phase1")]
        sets = {}
        for s in (0.0, 0.25, 0.5, 1.0):
            Xs = []
            for c in caps:
                X = np.concatenate([c.splits["dev_anchor"][0], c.splits["sealed"][0]])
                ctr = X.mean(0)
                Xs.append(np.clip(ctr + (X - ctr) * (1 + s), -r1, r1))
            sets[f"phase1_widen_{s}"] = Xs
        sets["inner_box_uniform"] = [rng.uniform(-r1, r1, (4000, ep.in_dim))]
        out = {}
        for k, Xs in sets.items():
            allX = np.concatenate(Xs)
            p_snap = predict_with(L, snap_nb, snap_W, allX)
            p_end = L.predict(allX)
            forg = []
            for X in Xs:
                Y = f(X)
                forg.append(max(0.0, r2(predict_with(L, snap_nb, snap_W, X), Y) - r2(L.predict(X), Y)))
            out[k] = {"n": int(len(allX)),
                      "bitwise_unchanged_frac": float(np.mean(np.all(p_snap == p_end, axis=1))),
                      "max_abs_change": float(np.max(np.abs(p_snap - p_end))),
                      "r2_snap_mean": float(np.mean([r2(predict_with(L, snap_nb, snap_W, X), f(X)) for X in Xs])),
                      "r2_end_mean": float(np.mean([r2(L.predict(X), f(X)) for X in Xs])),
                      "forgetting_mean": float(np.mean(forg)), "forgetting_max": float(np.max(forg)),
                      "frac_in_phase1_region_boxes": float(np.mean(in_boxes(allX, snap_boxes))),
                      "frac_in_some_local_gate_end": float(np.mean(in_local_gates(L, allX))),
                      "changed_and_outside_phase1_boxes": float(np.mean((~np.all(p_snap == p_end, axis=1))
                                                                        & ~in_boxes(allX, snap_boxes)))}
        res["shift"] = out
        p2 = [c for c in ep.capabilities if c.capability_id.startswith("phase2")]
        res["phase2_r2_mean"] = float(np.mean([r2(L.predict(c.splits["dev_anchor"][0]), f(c.splits["dev_anchor"][0]))
                                               for c in p2]))
    # ---------------- (B) BC.3 on fresh points
    rows = []
    for r in L.regions:
        if r.cert is None or r.rid not in L._adv_refs:
            continue
        ver, nb, Wref = L._adv_refs[r.rid]
        lo, hi = r.cert["lo"], r.cert["hi"]
        Xf = lo + (hi - lo) * rng.uniform(0, 1, (256, len(lo)))
        Xa = L._audit(r)
        d_f = float(np.max(np.abs(L.predict(Xf) - predict_with(L, nb, Wref, Xf))))
        d_a = float(np.max(np.abs(L.predict(Xa) - predict_with(L, nb, Wref, Xa))))
        chk = float(np.max(np.abs(predict_with(L, nb, Wref, Xa) - r.cert["f_ref"])))   # reconstruction check
        rows.append({"rid": r.rid, "eps": float(r.cert["eps"]), "fresh_sup": d_f, "audit_sup": d_a,
                     "exact_grade": bool(r.cert["exact_ok"]), "ref_reconstruction_err": chk,
                     "version": int(ver)})
    if rows:
        ratio_f = np.array([x["fresh_sup"] / x["eps"] for x in rows])
        ratio_a = np.array([x["audit_sup"] / x["eps"] for x in rows])
        res["bc3"] = {"n_regions": len(rows), "max_ref_reconstruction_err": max(x["ref_reconstruction_err"] for x in rows),
                      "frac_regions_fresh_le_2eps": float(np.mean(ratio_f <= 2)),
                      "frac_regions_fresh_le_eps": float(np.mean(ratio_f <= 1)),
                      "frac_regions_audit_le_eps": float(np.mean(ratio_a <= 1 + 1e-9)),
                      "max_fresh_ratio": float(ratio_f.max()), "median_fresh_ratio": float(np.median(ratio_f)),
                      "max_audit_ratio": float(ratio_a.max()),
                      "sampled_grade_regions": int(sum(not x["exact_grade"] for x in rows)),
                      "rows": rows}
    res["wall_s"] = time.time() - t0
    with open(path + ".tmp", "w") as fh:
        json.dump(cal._jsonable(res), fh, indent=1)
    os.replace(path + ".tmp", path)
    return res


def brief(res):
    s = res.get("shift", {})
    b = res.get("bc3", {})
    print(f"{res['family']} {res['preset']} {res['variant']} s{res['seed']}: blocks={res['resources'].get('n_local_blocks')} "
          f"regions={res['resources'].get('n_regions')} p2={res.get('phase2_r2_mean')} "
          + " ".join(f"{k}: bit={v['bitwise_unchanged_frac']:.3f} forg_max={v['forgetting_max']:.4f} "
                     f"inP1={v['frac_in_phase1_region_boxes']:.3f} inGate={v['frac_in_some_local_gate_end']:.3f};"
                     for k, v in s.items())
          + f" BC3: n={b.get('n_regions')} fresh<=2eps={b.get('frac_regions_fresh_le_2eps')} "
            f"audit<=eps={b.get('frac_regions_audit_le_eps')} maxratio={b.get('max_fresh_ratio')} "
            f"recon={b.get('max_ref_reconstruction_err')} wall={res['wall_s']:.0f}s", flush=True)


CELLS = [("E-B7", "gap", "0c-sealed"), ("E-B7", "calib", "0c-sealed"), ("E-B7", "gap", "0b-banded"),
         ("E-B7", "calib", "0b-banded"), ("E-B3", "calib", "W2-tensor"), ("E-B3", "calib", "0b-tensor")]

if __name__ == "__main__":
    filt = sys.argv[1:]
    for fam, pre, var in CELLS:
        for s in SEEDS:
            nm = f"reg_{fam}_{pre}_{var}_s{s}"
            if filt and not any(x in nm for x in filt):
                continue
            try:
                brief(run(fam, pre, var, s))
            except Exception:
                with open(os.path.join(OUT, nm + ".FAILED.txt"), "w") as fh:
                    fh.write(traceback.format_exc())
                print("FAILED", nm, traceback.format_exc()[-800:], flush=True)
