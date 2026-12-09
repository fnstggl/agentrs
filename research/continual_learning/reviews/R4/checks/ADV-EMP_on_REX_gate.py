"""ADV-EMP (Round 4) counterexample check on REX's commit gate (reviews/R3/SYN-SIMPLE/DESIGN.md §1.3 step 6, G3).

Runs the design's own prototype (reviews/R3/SYN-SIMPLE/checks/rex2.py, imported read-only, not edited) on the smallest
synthetic worlds that target the gate, and AUDITS every commit attempt counterfactually: at each attempt the learner is
deep-copied, the copy is forced to accept (the exact HT rebuild of DESIGN.md step 6), and both deployed functions are
scored on fresh samples of every capability. The real learner then takes its own (gated) decision. The audit never
changes the design's behaviour; it only observes what accepting would have done.

Worlds (all regression, d = 8, k = 1, batch b = 16 rows per event, noise sd 0.05; dev seeds only):
  long     one stationary capability x ~ N(0, I), y = w.x + sum_q a_q sin(2 u_q.x + p_q); 800 events (12,800 rows);
           archive size M swept. Question: does the gate reject encoders that would help (DESIGN claims the gate keeps
           "the better of v and v+1")?
  rare     capability B: x ~ N(0, I) (prob 1 - p per row); capability A: x ~ N(2.5 e_1, 0.5^2 I) (prob p per row); the
           same global function. Question: does the gate accept a commit that degrades the rare capability A?
  early    A for events 0-49, then B for events 50-799 (DESIGN §2 "what replay cannot do", item 1, made executable).

Outputs: reviews/R4/checks/ADV-EMP_out/gate_<world>_M<M>_s<seed>.json (atomic writes, resumable).
    cd research/continual_learning
    PYTHONPATH=src taskset -c 50 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        /workspace/venvs/clr/bin/python reviews/R4/checks/ADV-EMP_on_REX_gate.py <world> [M ...]
"""
from __future__ import annotations

import copy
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
D_IN, B_ROWS, NOISE, N_EVENTS = 8, 16, 0.05, 800
SEEDS = (301, 302, 303)          # dev seeds (seed_role: dev), not used by any design team
REX_KW = dict(lr=3e-3, steps=4, lam_phi=0.1, lam_x=1e-8, commit_every=50)   # the SYN-SIMPLE check-B configuration
PROBES = {}                       # capability -> (X, Y) fresh samples; module-level so deepcopy does not copy it


class Fn:
    def __init__(self, seed, d=D_IN, n_terms=8, omega=2.0):
        r = np.random.default_rng(seed)
        self.w = r.standard_normal(d) / (2 * math.sqrt(d))
        U = r.standard_normal((n_terms, d))
        self.U = U / np.linalg.norm(U, axis=1, keepdims=True)
        self.p = r.uniform(0, 2 * np.pi, n_terms)
        self.a = r.standard_normal(n_terms) * math.sqrt(2.0 / n_terms)
        self.omega = omega

    def __call__(self, X):
        return (X @ self.w + np.sin(self.omega * X @ self.U.T + self.p) @ self.a)[:, None]


def sample(cap, n, r):
    if cap == "B":
        return r.standard_normal((n, D_IN))
    if cap == "A":
        X = 0.5 * r.standard_normal((n, D_IN))
        X[:, 0] += 2.5
        return X
    raise ValueError(cap)


class TwoFn:
    """'_x' worlds: capability A (its own input region) has its OWN unrelated function f_A; B keeps f."""
    def __init__(self, seed):
        self.fB, self.fA = Fn(seed), Fn(seed + 500)

    def __call__(self, X, caps):
        Y = self.fB(X)
        m = caps == "A"
        if m.any():
            Y[m] = self.fA(X[m])
        return Y


def stream(world, seed, p_rare=0.03):
    """yield (x, y, caps) per event."""
    world = world.replace("_nogate", "")
    xw = world.endswith("_x")
    world = world[:-2] if xw else world
    f = TwoFn(seed) if xw else (lambda X, caps, _f=Fn(seed): _f(X))
    r = np.random.default_rng(seed + 17)
    for e in range(N_EVENTS):
        if world == "long":
            caps = np.array(["B"] * B_ROWS)
        elif world == "rare":
            caps = np.where(r.random(B_ROWS) < p_rare, "A", "B")
        elif world == "early":
            caps = np.array(["A" if e < 50 else "B"] * B_ROWS)
        else:
            raise ValueError(world)
        X = np.zeros((B_ROWS, D_IN))
        for c in ("A", "B"):
            m = caps == c
            if m.any():
                X[m] = sample(c, int(m.sum()), r)
        Y = f(X, caps) + NOISE * r.standard_normal((B_ROWS, 1))
        yield X.astype(np.float32), Y.astype(np.float32), caps


def r2_scores(L):
    out = {}
    for c, (X, Y) in PROBES.items():
        P = L.predict(X)
        out[c] = float(1.0 - np.mean((P - Y) ** 2) / np.var(Y))
    return out


class AuditREX(REX2):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.audit = []

    def _try_commit(self):
        if self.size < 20:
            return
        before = r2_scores(self)
        aud = self.audit
        self.audit = None
        cf = copy.deepcopy(self)
        self.audit = aud
        cf.use_gate = False
        REX2._try_commit(cf)
        if_accept = r2_scores(cf)
        n0 = len(self.log["gate"])
        gate_shadow = None
        # the gate statistics themselves (old vs candidate LOO) are computed by the real call below
        REX2._try_commit(self)
        info = self.log["gate"][-1] if len(self.log["gate"]) > n0 else None
        after = r2_scores(self)
        self.audit.append({"event": self.events, "before": before, "if_accept": if_accept, "after": after,
                           "gate": info, "archive_size": int(self.size), "rows_seen": int(self.n_rows)})


def full_stream_ridge(L, X, Y, net):
    """evaluator-side oracle: exact ridge over EVERY stream row (which REX cannot keep) on the given encoder's
    features, same block prior Lambda. Says whether the encoder itself was useful."""
    Z = L._feat(net, X)
    A = Z.T @ Z + L.Lam
    W = np.linalg.solve(A, Z.T @ Y.astype(np.float64))
    out = {}
    for c, (Xp, Yp) in PROBES.items():
        P = L._feat(net, Xp) @ W
        out[c] = float(1.0 - np.mean((P - Yp) ** 2) / np.var(Yp))
    return out


def run(world, M, seed, p_rare=0.03):
    tag = f"gate_{world}{'' if not world.startswith('rare') else f'_p{p_rare}'}_M{M}_s{seed}"
    path = os.path.join(OUT, tag + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    nogate = world.endswith("_nogate")          # trajectory with the gate switched off (every commit accepted)
    tf = TwoFn(seed) if world.replace("_nogate", "").endswith("_x") else None
    f = Fn(seed)
    rp = np.random.default_rng(seed + 99)
    PROBES.clear()
    for c in ("A", "B"):
        Xp = sample(c, 2000, rp)
        PROBES[c] = (Xp.astype(np.float32), tf(Xp, np.array([c] * len(Xp))) if tf else f(Xp))
    L = AuditREX(D_IN, 1, "regression", H=64, psi=True, skip=True, M=M, K_max=1, seed=seed, gate=not nogate,
                 **REX_KW)
    v0 = copy.deepcopy(L)
    v0.commit_every = 0
    Xs, Ys = [], []
    t0 = time.time()
    for x, y, caps in stream(world, seed, p_rare):
        L.observe(x, y)
        v0.observe(x, y)
        Xs.append(x)
        Ys.append(y)
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    att = L.audit
    trained = ("B",) if world.startswith("long") else ("A", "B")       # capability A is never trained in "long"
    useful_rej = [a for a in att if a["gate"] and not a["gate"]["accept"]
                  and min(a["if_accept"][c] - a["before"][c] for c in trained) >= 0.0
                  and np.mean([a["if_accept"][c] - a["before"][c] for c in trained]) > 0.02]
    harm_acc = [a for a in att if a["gate"] and a["gate"]["accept"]
                and min(a["if_accept"][c] - a["before"][c] for c in trained) < -0.02]
    res = {"world": world, "M": M, "seed": seed, "trained_capabilities": list(trained),
           "p_rare": p_rare if world.startswith("rare") else None,
           "rows": int(len(X)), "attempts": len(att),
           "accepted": sum(1 for a in att if a["gate"] and a["gate"]["accept"]),
           "useful_rejected": len(useful_rej), "harmful_accepted": len(harm_acc),
           "final_deployed_r2": r2_scores(L), "v0_frozen_r2": r2_scores(v0),
           "oracle_full_stream_ridge_on_v0_features": full_stream_ridge(L, X, Y, v0.dep),
           "oracle_full_stream_ridge_on_final_working_encoder": full_stream_ridge(L, X, Y, L.work),
           "audit": att, "resources": {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                       for k, v in L.resources().items()},
           "wall_s": time.time() - t0}
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    os.replace(tmp, path)
    return res


def brief(res):
    a = res["audit"]
    fa = res["final_deployed_r2"]
    print(f"{res['world']} p={res['p_rare']} M={res['M']} s={res['seed']}: attempts={res['attempts']} "
          f"acc={res['accepted']} useful_rej={res['useful_rejected']} harm_acc={res['harmful_accepted']} "
          f"final={ {k: round(v, 3) for k, v in fa.items()} } v0={ {k: round(v, 3) for k, v in res['v0_frozen_r2'].items()} } "
          f"oracle_v0={ {k: round(v, 3) for k, v in res['oracle_full_stream_ridge_on_v0_features'].items()} } "
          f"oracle_work={ {k: round(v, 3) for k, v in res['oracle_full_stream_ridge_on_final_working_encoder'].items()} } "
          f"wall={res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    world = sys.argv[1]
    Ms = [int(m) for m in sys.argv[2:]] or [96, 384, 1536, 12800]
    for M in Ms:
        for s in SEEDS:
            if world.startswith("rare"):
                for p in (0.01, 0.03, 0.1):
                    brief(run(world, M, s, p))
            else:
                brief(run(world, M, s))
