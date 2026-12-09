"""ADV-CAM Round 4 check: VMWM (reviews/R3/SYN-MECH/DESIGN.md) per-decision compute and persistent state at CAM-like
dimensions. Synthetic data only; nothing from live CAM is read.

What is measured (numpy, float64, 1 BLAS thread, CPU 97): wall time of the per-step primitives VMWM's design names in
§3 "Active compute per step", at feature sizes F, for ONE variable:
  pred      one NIG Student-t predictive (phi^T m, phi^T Linv phi) for each of K + R + 3 hypotheses (K = 3 known
            versions evaluated, R = 3 nascent candidates, + L_rel / L_drift / null), x 6 reliability scalars (free)
  commit    one rank-1 Sherman-Morrison update of Linv (the fixed-lag commit)
  young     nP = sum_{i<=k} C(L, i) parent-set NIGs (L = 6, k = 2 -> 21) predictive + update at F
  cand      R = 3 candidates, each a FRESH NIG-BMA over the same nP sets (DESIGN §1.4.2 "L_new(u): a fresh NIG-BMA
            version"), predictive + update
  drift_ifm 2 drift trackers (lambda in {0.98, 0.995}) in information form with a rank-1 + forgetting update (O(F^2)
            if implemented with Sherman-Morrison; the CD-SUITE prototype instead solves an F x F system per parent set
            per step: timed separately as drift_solve, O(nP F^3))
Then the per-step and per-decision cost of each CAM-like scenario is assembled from these primitives, and the persistent
bytes from DESIGN.md §3's own formula. Scenarios are [HYP] mappings of CAM data onto VMWM's variables (see the review).

Output: ADV-CAM_on_VMWM_cost.json (same directory).
Run: OMP_NUM_THREADS=1 ... taskset -c 97 /workspace/venvs/clr/bin/python -I reviews/R4/checks/ADV-CAM_on_VMWM_cost.py
"""
import json
import os
import sys
import time
from math import comb

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ADV-CAM_on_VMWM_cost.json")
RNG = np.random.default_rng(97)
L_POOL, K_DEG = 6, 2
NP = sum(comb(L_POOL, i) for i in range(1, K_DEG + 1))          # 21 parent sets per young version
K_KNOWN, R_CAND, Q_REL = 3, 3, 6


def bench(fn, reps):
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def primitives(F):
    A = RNG.standard_normal((F, F)) / np.sqrt(F)
    Linv = np.linalg.inv(A @ A.T + np.eye(F))
    m = RNG.standard_normal(F)
    phi = RNG.standard_normal(F)
    Ls = np.tile(Linv, (NP, 1, 1))
    ms = np.tile(m, (NP, 1))
    phis = RNG.standard_normal((NP, F))

    def pred():
        for _ in range(K_KNOWN + R_CAND + 3):
            v = Linv @ phi
            _ = (phi @ m, phi @ v)

    def commit():
        v = Linv @ phi
        s = 1.0 + phi @ v
        return Linv - np.outer(v, v) / s

    def young():                                    # BMA over nP sets: predictive + rank-1 update each
        Lp = np.einsum("pij,pj->pi", Ls, phis)
        q = (phis * Lp).sum(1)
        mu = (phis * ms).sum(1)
        s = 1.0 + q
        return Ls - np.einsum("pi,pj->pij", Lp, Lp) / s[:, None, None], mu

    def cand():
        for _ in range(R_CAND):
            young()

    def drift_ifm():
        for lam in (0.98, 0.995):
            Lf = Linv / lam
            v = Lf @ phi
            _ = Lf - np.outer(v, v) / (1.0 + phi @ v)

    Afs = np.tile(A @ A.T + np.eye(F), (NP, 1, 1))
    rhs = np.stack([ms, phis], 2)

    def drift_solve():                              # CD-SUITE Shadow.logpred: solve per parent set per step, x2 trackers
        for _ in range(2):
            np.linalg.solve(Afs, rhs)

    reps = max(3, int(2e7 / (F * F * NP + 1)))
    out = {}
    for name, fn in (("pred", pred), ("commit", commit), ("young", young), ("cand", cand), ("drift_ifm", drift_ifm)):
        out[name] = bench(fn, reps)
    out["drift_solve"] = bench(drift_solve, max(2, reps // max(1, F // 8)))
    return out


def persistent_bytes(J, F, F0, d_in, M_tpl, Y, V_j=3, R=3, Q=6, W=20, d_c=0, A_arch=0, delta_do=1):
    """DESIGN.md §3 formula (float64), without the evidence log."""
    n = (M_tpl * (1 + delta_do) * (F * F + F + 2) + M_tpl * (2 * d_c + 2 * F)
         + Y * NP * (F0 * F0 + F0 + 2)
         + J * d_in * 3 + J * (V_j + R) * Q * 2
         + J * W * (d_in + 1)
         + A_arch * (F * F + F + 2))
    return 8 * n


def main():
    Fs = [37, 51, 101, 289, 801]
    prim = {}
    for F in Fs:
        prim[F] = primitives(F)
        print(F, {k: f"{v * 1e6:.1f}us" for k, v in prim[F].items()}, flush=True)

    def per_var_step(F, young_frac, design_drift=True):
        p = prim[F]
        t = p["pred"] + p["commit"] + p["cand"] * 0.3      # candidates alive ~30% of steps (gate |z|>2.5 or every 25)
        t += young_frac * p["young"]
        t += p["drift_ifm"] if design_drift else p["drift_solve"]
        return t

    # Scenarios: [HYP] mappings of CAM data onto VMWM variables (review §3). d_role = in-degree k + action features.
    scen = [
        # name, J, F (compiled), F0 (young), d_in, M_tpl, young versions alive, decisions per run, obs/decision/var
        dict(name="REHAB-A world (4 obs vars, 2-d action) - what REHAB-C would run", J=4, F=37, F0=37, d_in=6,
             M_tpl=12, Y=4, N_cand=6, H=6, P=4),
        dict(name="CAM typed quantities (~30 metric keys), action as 16-d frozen projection", J=30, F=51, F0=51,
             d_in=30 + 16, M_tpl=90, Y=30, N_cand=8, H=6, P=4),
        dict(name="CAM typed quantities, action as raw 768-d embedding (no projection)", J=30, F=801, F0=801,
             d_in=30 + 768, M_tpl=90, Y=30, N_cand=8, H=6, P=4),
        dict(name="CAM latent phi_v coordinates as variables (128), action 16-d", J=128, F=51, F0=51,
             d_in=128 + 16, M_tpl=384, Y=128, N_cand=8, H=6, P=4),
        dict(name="CAM latent b coordinates as variables (768), action 768-d", J=768, F=801, F0=801,
             d_in=768 + 768, M_tpl=2304, Y=768, N_cand=8, H=6, P=4),
    ]
    rows = []
    for s in scen:
        F, F0 = s["F"], s["F0"]
        # per observed transition: every variable runs the filter; young versions alive for a fraction (all at start)
        t_step_young = s["J"] * per_var_step(F0, 1.0)
        t_step_compiled = s["J"] * per_var_step(F, 0.0)
        t_step_proto = s["J"] * per_var_step(F0, 1.0, design_drift=False)
        # proposal scoring: N_cand x P particles x H steps rows, J variables, F features (matvec per row), plus
        # per-rollout weight draws (one F x F triangular matvec per variable per particle; Cholesky amortised)
        rows_ = s["N_cand"] * s["P"] * s["H"]
        flops_plan = rows_ * s["J"] * 2 * F + s["P"] * s["J"] * 2 * F * F
        pb = persistent_bytes(s["J"], F, F0, s["d_in"], s["M_tpl"], s["Y"])
        pb_compiled = persistent_bytes(s["J"], F, F0, s["d_in"], s["M_tpl"], 0)
        rows.append(dict(**s, step_s_all_young=t_step_young, step_s_compiled=t_step_compiled,
                         step_s_prototype_drift=t_step_proto, plan_flops_per_decision=flops_plan,
                         plan_s_per_decision_at_1GFLOPs=flops_plan / 1e9,
                         persistent_MB_with_young=pb / 2 ** 20, persistent_MB_compiled=pb_compiled / 2 ** 20))
        print(rows[-1]["name"], f"step(young) {t_step_young * 1e3:.2f} ms, step(compiled) {t_step_compiled * 1e3:.2f} ms,"
              f" proto {t_step_proto * 1e3:.1f} ms, plan {flops_plan / 1e6:.1f} MFLOP, state {pb / 2**20:.1f} MB "
              f"(compiled {pb_compiled / 2**20:.1f} MB)", flush=True)

    # Lifecycle arithmetic (DESIGN constants) at CAM data rates: decisions until compile (n_c = 200 commits), until the
    # first sleep (T_sleep = 500 committed transitions), until a template can be sealed (mature + idle 2,000 steps);
    # p_obs = probability that a given typed variable is observed (with its parents) in a decision. [HYP] rates.
    life = []
    for p_obs in (1.0, 0.3, 0.1, 0.03):
        for p_commit in (1.0, 0.7):
            life.append(dict(p_obs=p_obs, p_commit=p_commit,
                             decisions_to_compile=200 / (p_obs * p_commit),
                             decisions_to_first_sleep=500 / (p_obs * p_commit),
                             detection_delay_decisions=(6 / p_obs, 8 / p_obs),
                             runs_to_compile_at_218_decisions_per_run=200 / (p_obs * p_commit) / 218))
    out = dict(meta=dict(script=os.path.basename(__file__), cpu=97, threads=1, numpy=np.__version__, NP=NP,
                         note="primitive timings in seconds per call; scenario rows are [HYP] mappings"),
               primitives={str(F): v for F, v in prim.items()}, scenarios=rows, lifecycle=life)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
