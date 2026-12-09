"""ADV-EMP (Round 4) counterexample check on REX-C's readout library + change detector (reviews/R3/SYN-SIMPLE/DESIGN.md
§1.3 step 2, §4, P5d, P6b-P6e) using the design's own prototype (reviews/R3/SYN-SIMPLE/checks/rex2.py, read-only).

Smallest worlds (regression, d = 8, k = 1, b = 16 rows per event, dev seeds 401-403), each run for REX-C (K_max = 4)
and REX-0 (K_max = 1) with the same seed, H = 64 unless stated, M = 2,000, the SYN-SIMPLE check-B configuration
(lr 3e-3, steps 4, lam_phi 0.1). Every prediction is PREQUENTIAL (predict the event's rows before observing them),
and a STATIC score (R^2 of the final deployed function on fresh samples of the whole stationary support) is reported
where the concept is stationary.

  sweep_s<sd>      stationary concept y = f(x); covariate drift: x ~ N(mu_t, sd^2 I), mu_t on a circle of radius 2 in
                   coordinates (0, 1), one revolution per 200 events (compatible novelty; no conflict anywhere)
  iid              control: x drawn from the time-averaged marginal of sweep_s0.5 (no temporal locality)
  noise            stationary concept, i.i.d. inputs, noise sd alternating 0.05 / 0.3 every 50 events (DESIGN §6 test:
                   "no spawn on a stationary synthetic stream with 3x heteroscedastic noise")
  switch_P<P>      two contradictory regimes on identical inputs, y = f1(x) or f2(x), no cue, alternating every P
                   events (P = 0: each ROW's regime is i.i.d. Bernoulli(1/2); Bayes = the mixture mean)
  drift            slow concept drift: y = (1 - a_t) f1(x) + a_t f2(x), a_t = t / T (no abrupt change)
Baselines computed by the evaluator side of this script on REX's own frozen v0 features: a discounted RLS readout
(gamma = 0.98) and, for switch_P, the regime oracle (one exact readout per regime, told the regime).

Outputs reviews/R4/checks/ADV-EMP_out/ctx_<world>_H<H>_s<seed>.json (atomic, resumable).
    PYTHONPATH=src taskset -c 55 env OMP_NUM_THREADS=1 ... /workspace/venvs/clr/bin/python \
        reviews/R4/checks/ADV-EMP_on_REX_context.py <world> [...]
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "reviews", "R3", "SYN-SIMPLE", "checks"))
import torch  # noqa: E402

torch.set_num_threads(1)
from rex2 import REX2  # noqa: E402

OUT = os.path.join(HERE, "ADV-EMP_out")
os.makedirs(OUT, exist_ok=True)
D_IN, B_ROWS, N_EVENTS = 8, 16, 600
SEEDS = (401, 402, 403)
REX_KW = dict(lr=3e-3, steps=4, lam_phi=0.1, lam_x=1e-8, commit_every=50, M=2000)


class Fn:
    def __init__(self, seed, d=None, n_terms=8, omega=2.0):
        d = D_IN if d is None else d
        r = np.random.default_rng(seed)
        self.w = r.standard_normal(d) / (2 * math.sqrt(d))
        U = r.standard_normal((n_terms, d))
        self.U = U / np.linalg.norm(U, axis=1, keepdims=True)
        self.p = r.uniform(0, 2 * np.pi, n_terms)
        self.a = r.standard_normal(n_terms) * math.sqrt(2.0 / n_terms)
        self.omega = omega

    def __call__(self, X):
        return (X @ self.w + np.sin(self.omega * X @ self.U.T + self.p) @ self.a)[:, None]


def mu(t):
    m = np.zeros(D_IN)
    m[0], m[1] = 2 * math.cos(2 * math.pi * t / 200), 2 * math.sin(2 * math.pi * t / 200)
    return m


def gen(world, seed):
    """yields (X, Y, regime_per_row or None, info)."""
    f1, f2 = Fn(seed), Fn(seed + 1000)
    r = np.random.default_rng(seed + 5)
    for t in range(N_EVENTS):
        reg = None
        if world.startswith("sweep"):
            sd = float(world.split("_s")[1])
            X = mu(t) + sd * r.standard_normal((B_ROWS, D_IN))
            Y = f1(X) + 0.05 * r.standard_normal((B_ROWS, 1))
        elif world == "iid":
            ts = r.uniform(0, 200, B_ROWS)
            X = np.stack([mu(tt) for tt in ts]) + 0.5 * r.standard_normal((B_ROWS, D_IN))
            Y = f1(X) + 0.05 * r.standard_normal((B_ROWS, 1))
        elif world == "noise":
            X = r.standard_normal((B_ROWS, D_IN))
            sd = 0.05 if (t // 50) % 2 == 0 else 0.3
            Y = f1(X) + sd * r.standard_normal((B_ROWS, 1))
        elif world.startswith("switch_P"):
            P = int(world.split("_P")[1])
            X = r.standard_normal((B_ROWS, D_IN))
            if P == 0:
                reg = (r.random(B_ROWS) < 0.5).astype(int)
            else:
                reg = np.full(B_ROWS, (t // P) % 2)
            Y = np.where(reg[:, None] == 0, f1(X), f2(X)) + 0.05 * r.standard_normal((B_ROWS, 1))
        elif world == "drift":
            X = r.standard_normal((B_ROWS, D_IN))
            a = t / (N_EVENTS - 1)
            Y = (1 - a) * f1(X) + a * f2(X) + 0.05 * r.standard_normal((B_ROWS, 1))
        else:
            raise ValueError(world)
        yield X.astype(np.float32), Y.astype(np.float32), reg


def static_probe(world, seed):
    if not (world.startswith("sweep") or world in ("iid", "noise")):
        return None
    f1 = Fn(seed)
    r = np.random.default_rng(seed + 77)
    if world == "noise":
        X = r.standard_normal((3000, D_IN))
    else:
        sd = float(world.split("_s")[1]) if world.startswith("sweep") else 0.5
        ts = r.uniform(0, 200, 3000)
        X = np.stack([mu(tt) for tt in ts]) + sd * r.standard_normal((3000, D_IN))
    return X.astype(np.float32), f1(X)


def run(world, seed, H=64):
    tag = f"ctx_{world}_H{H}{'' if D_IN == 8 else f'_d{D_IN}'}_s{seed}"
    path = os.path.join(OUT, tag + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    t0 = time.time()
    C = REX2(D_IN, 1, "regression", H=H, K_max=4, seed=seed, **REX_KW)
    Z0 = REX2(D_IN, 1, "regression", H=H, K_max=1, seed=seed, **REX_KW)
    # evaluator-side baselines on REX's own frozen v0 features (Z0.dep at t = 0 is the same network for both)
    v0net = Z0._snapshot(Z0.work)
    Dz = Z0.D
    Lam = Z0.Lam
    gam = 0.98
    Ad, Bd = np.zeros((Dz, Dz)), np.zeros((Dz, 1))
    Ao = [np.zeros((Dz, Dz)) for _ in range(2)]
    Bo = [np.zeros((Dz, 1)) for _ in range(2)]
    se = {"rexc": [], "rex0": [], "disc_rls": [], "oracle": [], "bayes_mix": []}
    spawn_t = []
    for t, (X, Y, reg) in enumerate(gen(world, seed)):
        se["rexc"].append(float(np.mean((C.predict(X) - Y) ** 2)))
        se["rex0"].append(float(np.mean((Z0.predict(X) - Y) ** 2)))
        Z = Z0._feat(v0net, X)
        Wd = np.linalg.solve(Ad + Lam, Bd)
        se["disc_rls"].append(float(np.mean((Z @ Wd - Y) ** 2)))
        if reg is not None:
            Po = np.zeros_like(Y, dtype=np.float64)
            for k in (0, 1):
                m = reg == k
                if m.any():
                    Wk = np.linalg.solve(Ao[k] + Lam, Bo[k])
                    Po[m] = Z[m] @ Wk
                    Ao[k] += Z[m].T @ Z[m]
                    Bo[k] += Z[m].T @ Y[m]
            se["oracle"].append(float(np.mean((Po - Y) ** 2)))
            f1, f2 = Fn(seed), Fn(seed + 1000)
            mix = 0.5 * (f1(X) + f2(X))
            se["bayes_mix"].append(float(np.mean((mix - Y) ** 2)))     # Bayes without cue (P = 0) / no-routing limit
        Ad = gam * Ad + Z.T @ Z
        Bd = gam * Bd + Z.T @ Y
        ns = C.log["spawns"]
        C.observe(X, Y)
        Z0.observe(X, Y)
        if C.log["spawns"] > ns:
            spawn_t.append(t)
    var_y = None
    res = {"world": world, "seed": seed, "H": H, "d": D_IN, "n_events": N_EVENTS,
           "spawns": C.log["spawns"], "reactivations": C.log["reactivations"], "evict_blocked": C.log["evict_blocked"],
           "contexts": len(C.ctx), "spawn_events": spawn_t, "switch_events": C.log["switch_events"][:80],
           "commits_rexc": C.log["commits"], "commits_rex0": Z0.log["commits"],
           "preq_mse_mean": {k: (float(np.mean(v)) if v else None) for k, v in se.items()},
           "preq_mse_second_half": {k: (float(np.mean(v[len(v) // 2:])) if v else None) for k, v in se.items()},
           "preq_mse_curve_50": {k: [float(np.mean(v[i:i + 50])) for i in range(0, len(v), 50)] for k, v in se.items()
                                 if v},
           "wall_s": None}
    sp = static_probe(world, seed)
    if sp is not None:
        Xp, Yp = sp
        vy = float(np.var(Yp))
        res["static_r2"] = {"rexc_current_ctx": float(1 - np.mean((C.predict(Xp) - Yp) ** 2) / vy),
                            "rex0": float(1 - np.mean((Z0.predict(Xp) - Yp) ** 2) / vy)}
        # best context in hindsight (an oracle choice REX-C cannot make for a static query)
        best = -1e9
        for k in range(len(C.ctx)):
            Pk = C._feat(C.dep, Xp) @ C._solve(k)
            best = max(best, float(1 - np.mean((Pk - Yp) ** 2) / vy))
        res["static_r2"]["rexc_best_ctx_hindsight"] = best
    res["wall_s"] = time.time() - t0
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    os.replace(tmp, path)
    return res


def brief(r):
    m = r["preq_mse_mean"]
    print(f"{r['world']} H={r['H']} d={r.get('d', 8)} s={r['seed']}: spawns={r['spawns']} react={r['reactivations']} "
          f"blocked={r['evict_blocked']} ctx={r['contexts']} commits c/0={r['commits_rexc']}/{r['commits_rex0']} "
          f"preq_mse { {k: (round(v, 4) if v is not None else None) for k, v in m.items()} } "
          f"static={r.get('static_r2')} wall={r['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    H = 64
    while args and ("=" in args[0]):
        k, v = args[0].split("=")
        if k == "H":
            H = int(v)
        elif k == "d":
            D_IN = int(v)
        args = args[1:]
    for w in args:
        for s in SEEDS:
            brief(run(w, s, H))
