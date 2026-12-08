"""THEORY-R2 check on H2 (PROPOSAL §2 Corollary 1, §3 capacity corollary).

 (a) Corollary 1 (ii): "For ANY input x, R(x) is frozen from now on if ... it reads the newest bank and
     F_newest(x) is contained in L_newest" (implemented as SlotMemLearner.certified).  With growth and the DEFAULT
     signature gate (gate="sig"), the next bank's gate for x closes only if x's footprint signature was registered
     (x is a protected probe).  An unregistered input certified through (ii) therefore reads the next bank once it
     is appended, and its output changes when that bank is written.  We run H2's own SlotMemLearner (imported
     read-only) with grow=True and gate in {"sig", "mask"}: count certified unregistered inputs whose output bits
     change after a seal + growth + new writes.  Expected: changes for "sig", none for "mask".
 (b) Capacity corollary "every durable bit-protected fact must consume a previously free slot ... the number of
     possible latent codes is irrelevant ... capacity is set by the number of exclusively owned parameters".
     The bound D <= N per bank is right for slot-granular write masking; "exclusively owned" is not necessary for
     exact (real-arithmetic) protection: with shared footprints and global null-space writes, facts are stored
     exactly until the footprint rows span R^N.  We count facts stored exactly with shared slots vs the
     exclusive-locking law (H_m/m) N, and report the (tolerance, not bitwise) drift of the protected outputs.
 (c) For decision retention (sign/argmax rather than real value), the per-parameter capacity exceeds 1: a single
     linear threshold unit with N weights realises random labels on M > N random inputs (Cover's function-counting
     regime, M up to ~2N), found here by LP feasibility.

Run (from the research root):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src taskset -c 51 \
     /workspace/venvs/clr/bin/python reviews/R2/checks/THEORY-R2_h2_certificate_capacity.py
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import linprog

OUT = os.path.splitext(os.path.abspath(__file__))[0]
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "H2", "proto"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from slotmem import SlotMemLearner  # noqa: E402  (read-only use of H2's prototype)

res = {}


# ---------------------------------------------------------------- (a) certificate under growth
def run_cert(gate, seed):
    rng = np.random.default_rng(seed)
    m = SlotMemLearner(in_dim=4, out_dim=1, n_sub=8, heads=1, k=2, dk=4, mode="bitwise", grow=True, gate=gate,
                       rho_seal=1.1, seal_every=2, max_banks=4, seed=seed, protect_policy="verified")
    X1 = rng.normal(size=(40, 4)); Y1 = rng.normal(size=(40, 1))
    for i in range(len(X1)):                                      # one fact per write so that most facts verify
        m.observe(X1[i:i + 1], Y1[i:i + 1])
    m.end_task()                                                  # protect verified probes, no seal yet
    Q = rng.normal(size=(4000, 4))                                # unregistered queries
    cert0 = m.certified(Q)
    _, _, addrs = m._forward(Q, need_addr=True)
    sig_registered = m.banks[0].has_sig(addrs[0][0])              # footprint equal to a registered probe's footprint
    y0 = m.predict(Q).copy()
    X2 = rng.normal(size=(6, 4)); Y2 = rng.normal(size=(6, 1))
    m.observe(X2, Y2); m.end_task()                               # 2nd consolidation -> seal bank 0, append bank 1
    for _ in range(5):                                            # new learning in bank 1 (writes only)
        X3 = rng.normal(size=(20, 4)); Y3 = rng.normal(size=(20, 1))
        m.observe(X3, Y3)
    y1 = m.predict(Q)
    changed = np.any(y1.view(np.uint64) != y0.view(np.uint64), axis=1)
    return {"gate": gate, "seed": seed, "n_banks": len(m.banks), "protected_probes": int(m.stats["protected"]),
            "certified_before": int(cert0.sum()),
            "certified_with_unregistered_footprint": int((cert0 & ~sig_registered).sum()),
            "certified_and_changed": int((cert0 & changed).sum()),
            "max_abs_change_on_certified": float(np.abs(y1 - y0)[cert0].max()) if cert0.any() else 0.0,
            "certified_after_growth (re-evaluated)": int(m.certified(Q).sum())}


rows = [run_cert(g, s) for g in ("sig", "mask") for s in range(10)]
res["a_summary"] = {g: {"certified_with_unregistered_footprint": sum(r["certified_with_unregistered_footprint"] for r in rows if r["gate"] == g), "certified_and_changed": sum(r["certified_and_changed"] for r in rows if r["gate"] == g)} for g in ("sig", "mask")}
res["a_corollary1_ii_under_growth"] = rows


# ---------------------------------------------------------------- (b) shared slots, exact protection by global null space
def shared_capacity(N, mfoot, seed, max_facts=None):
    rng = np.random.default_rng(seed)
    V = np.zeros(N)
    Q = np.zeros((N, 0))
    rows_a, targets = [], []
    stored = 0
    max_facts = max_facts or 3 * N
    for i in range(max_facts):
        idx = rng.choice(N, mfoot, replace=False)
        w = rng.uniform(0.2, 1.0, mfoot); w /= w.sum()
        a = np.zeros(N); a[idx] = w
        y = rng.normal()
        a_perp = a - Q @ (Q.T @ a)
        a_perp -= Q @ (Q.T @ a_perp)                                # re-orthogonalise
        if np.linalg.norm(a_perp) < 1e-10 * np.linalg.norm(a):
            if abs(a @ V - y) < 1e-9:                               # already predicted: durable without a write
                rows_a.append(a); targets.append(y); stored += 1
            continue
        V = V + a_perp * (y - a @ V) / (a @ a_perp)
        Q = np.concatenate([Q, (a_perp / np.linalg.norm(a_perp))[:, None]], 1)
        rows_a.append(a); targets.append(y); stored += 1
    A = np.array(rows_a)
    drift = np.abs(A @ V - np.array(targets)).max()
    return stored, float(drift)


def exclusive_capacity(N, mfoot, seed, max_facts=None):
    rng = np.random.default_rng(seed)
    locked = np.zeros(N, bool)
    stored = 0
    for i in range(max_facts or 20 * N):
        idx = rng.choice(N, mfoot, replace=False)
        if not locked[idx].all():
            stored += 1
        locked[idx] = True
    return stored


capr = []
for N, mf in ((256, 4), (256, 8), (1024, 8)):
    Hm = sum(1.0 / j for j in range(1, mf + 1))
    sh = [shared_capacity(N, mf, s) for s in range(3)]
    ex = [exclusive_capacity(N, mf, s) for s in range(3)]
    capr.append({"N": N, "m": mf, "exclusive_locking_stored/N": float(np.mean(ex) / N),
                 "theory_(H_m/m)": Hm / mf,
                 "shared_global_nullspace_stored/N": float(np.mean([a for a, _ in sh]) / N),
                 "max_protected_output_error_shared (tolerance, not bitwise)": max(d for _, d in sh)})
res["b_shared_vs_exclusive_slots"] = capr

# ---------------------------------------------------------------- (c) decisions: > 1 fact per parameter (Cover regime)
covr = []
Nw = 64
for M in (64, 96, 112, 128, 144):
    feas = 0
    for s in range(10):
        r = np.random.default_rng(1000 + s)
        X = r.normal(size=(M, Nw)); yb = r.choice([-1.0, 1.0], size=M)
        # find w with y_i w.x_i >= 1 for all i  (LP feasibility, zero objective)
        A_ub = -(yb[:, None] * X); b_ub = -np.ones(M)
        out = linprog(np.zeros(Nw), A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * Nw, method="highs")
        feas += int(out.status == 0)
    covr.append({"N_weights": Nw, "M_random_labels": M, "M/N": M / Nw, "fraction_of_10_seeds_all_correct": feas / 10})
res["c_cover_decision_capacity"] = covr

with open(OUT + ".json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
