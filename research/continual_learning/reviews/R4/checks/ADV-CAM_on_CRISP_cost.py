"""ADV-CAM Round 4 check: CRISP (reviews/R3/SYN-WILD/DESIGN.md) state size and per-update compute at CAM-like
dimensions. Synthetic data only; nothing from live CAM is read.

Measured (numpy float64, 1 thread, CPU 97):
  chol(D)        one Cholesky of an SPD D x D matrix (CRISP-0/0b refactorise A + lam I for every pooled solve, every
                 anchoring solve (<= 13 per interference batch), lam selection (4 per lam_every batches) and every
                 re-certification)
  gate(L, E, R)  vectorised gate test of one query row against L local blocks, each excluding E historical boxes in
                 d_p = 16 region coordinates (CRISP-0's Local.gate semantics, vectorised; no R-tree)
Assembled per CAM matured-outcome batch with CRISP-0b's operator: n_chol = 1 (pooled) + 1 (re-certify) + 4/8 (lam
selection) [+ 13 in an interference batch], dense A over all blocks (CRISP-0 layout). Persistent bytes from DESIGN §3's
table: evidence packed D(D+1)/2 (+ block-sparse alternative), W, ledger 8R[3d_p + 4 + M_a k + D_aff k], block specs
8L[4 d_p + 2 d_p |E_b|] (|E_b| = regions existing at creation, ~R/2 on average) or the region-id-list compression.

CAM mapping (DESIGN §7.1): phi_v in R^128 (live F = 128); global families "linear in phi_v" (D_g = 128) and
"goal (x) phi_v" with the goal embedding e_g in R^768 (D_g = 98,304) or a frozen projection to 16 dims (D_g = 2,048);
local blocks D_l = 128 (+1); region coordinates d_p = 16; M_a = 32 audit points; k = 1 (verified success) or 5
(CAM outcome kinds). Growth L and regions R at 10^3 / 10^4 task shifts are [HYP] rates, swept.
Output: ADV-CAM_on_CRISP_cost.json.
"""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ADV-CAM_on_CRISP_cost.json")
rng = np.random.default_rng(97)


def t_chol(D, reps=2):
    X = rng.standard_normal((D, D + 8))
    A = X @ X.T / D + np.eye(D)
    np.linalg.cholesky(A)
    t0 = time.perf_counter()
    for _ in range(reps):
        np.linalg.cholesky(A)
    return (time.perf_counter() - t0) / reps


def t_gate(L, E, dp=16, reps=3):
    lo = rng.uniform(-1, 0, (L, dp)); hi = lo + 1.0
    elo = rng.uniform(-1, 0, (L, E, dp)) if L * E * dp < 6e7 else None
    x = rng.uniform(-1, 1, dp)
    if elo is None:
        return None
    ehi = elo + 0.3

    def f():
        g = np.all((x >= lo) & (x <= hi), axis=1)
        ex = np.all((x >= elo) & (x <= ehi), axis=2).any(axis=1)
        return g & ~ex
    f()
    t0 = time.perf_counter()
    for _ in range(reps):
        f()
    return (time.perf_counter() - t0) / reps


def main():
    chol = {}
    for D in (129, 512, 1024, 2048, 4096):
        chol[D] = t_chol(D, reps=3 if D <= 2048 else 1)
        print("chol", D, f"{chol[D]:.4f}s", flush=True)
    # fit t = c D^3 on the two largest sizes
    c3 = np.mean([chol[D] / D ** 3 for D in (2048, 4096)])
    gate = {}
    for L, E in ((10, 100), (100, 500), (100, 5000), (1000, 1000), (1000, 3000)):
        gate[f"{L}x{E}"] = t_gate(L, E)
        print("gate", L, E, gate[f"{L}x{E}"], flush=True)

    dp, Ma, Dl = 16, 32, 129
    rows = []
    for Dg_name, Dg in (("linear phi_v", 128), ("goal16 (x) phi_v", 16 * 128), ("goal768 (x) phi_v", 768 * 128)):
        for k in (1, 5):
            for T, R_per, g in ((1000, 1, 0.1), (1000, 3, 0.5), (10000, 1, 0.1), (10000, 3, 0.5)):
                R = T * R_per
                L = int(g * T)
                D = Dg + L * Dl
                dense_ev = 8 * (D * (D + 1) // 2 + D * k + k + 1)
                bs_ev = 8 * (Dg * (Dg + 1) // 2 + L * (Dg * Dl + Dl * (Dl + 1) // 2) + D * k)   # no overlap pairs
                W = 8 * D * k
                ledger = 8 * R * (3 * dp + 4 + Ma * k + 0)
                specs_full = 8 * L * (4 * dp + 2 * dp * (R / 2))
                specs_ids = 8 * L * (4 * dp) + 8 * L * (R / 2)
                n_chol_quiet = 1 + 1 + 4 / 8
                n_chol_interf = n_chol_quiet + 13
                tD = c3 * D ** 3
                rows.append(dict(family=Dg_name, k=k, shifts=T, R=R, L=L, D=D,
                                 evidence_dense_GB=dense_ev / 2 ** 30, evidence_blocksparse_GB=bs_ev / 2 ** 30,
                                 ledger_MB=ledger / 2 ** 20, block_specs_full_GB=specs_full / 2 ** 30,
                                 block_specs_idlist_MB=specs_ids / 2 ** 20,
                                 dense_s_per_quiet_batch=n_chol_quiet * tD, dense_s_per_interference_batch=n_chol_interf * tD,
                                 cert_check_flops_per_batch=R * Ma * min(D, Dg + Dl) * 2 * k))
    # CAM data-rate context: ~218 decisions per live run (AUDIT-1 run 22), matured batches every ~3.5 decisions
    out = dict(meta=dict(script=os.path.basename(__file__), cpu=97, threads=1, numpy=np.__version__,
                         chol_c3=c3, note="rows are [HYP] growth scenarios; times extrapolated as c3*D^3 from measured "
                                          "Cholesky at D=2048,4096; dense layout = CRISP-0/0b implementation"),
               chol_s=chol, gate_s_per_row=gate, rows=rows)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, OUT)
    for r in rows:
        print(f"{r['family']:18s} k={r['k']} T={r['shifts']:5d} R={r['R']:5d} L={r['L']:5d} D={r['D']:7d} "
              f"ev dense {r['evidence_dense_GB']:9.2f} GB  bs {r['evidence_blocksparse_GB']:7.2f} GB  "
              f"specs {r['block_specs_full_GB']:7.2f} GB  t/quiet {r['dense_s_per_quiet_batch']:10.1f}s  "
              f"t/interf {r['dense_s_per_interference_batch']:10.1f}s")


if __name__ == "__main__":
    main()
