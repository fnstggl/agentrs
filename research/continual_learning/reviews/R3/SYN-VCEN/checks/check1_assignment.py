"""SYN-VCEN feasibility check 1 (post-registration; own synthetic streams, NOT clr.bench families).

Question: does the six-step assignment premise of DESIGN.md §1.3 behave as claimed on minimal synthetic streams?
  - stationary / heavy-tailed noise / noise-scale jump / drift / capacity saturation  -> few or no spawns
  - genuine A/B alternation                                                          -> 2 versions, fast re-identification
Compared arms:
  full   : robust Student-t (dof <= 4), empirical-Bayes noise prior for "new", reliability (x2, x4) and drift
           (discounted shadow, gamma 0.98) alternatives
  noalt  : X3-like: Student-t with dof 2a_n, fixed noise prior for "new", hypotheses {reuse(v), new} only
Simplified operator (batch level, persistence m_p = 2, margin tau); not the Round-5 implementation.
Run: PYTHONPATH=src taskset -c 52 env OMP_NUM_THREADS=1 ... python checks/check1_assignment.py  (writes check1.json)
"""
import json, math, os, sys, time
import numpy as np
from scipy.special import gammaln

D_IN, F, LAM, A0 = 4, 64, 1.0, 2.0
B = 16


def tanh_net(rng, d=D_IN, h=16, freq=1.5):
    W1 = rng.standard_normal((d, h)) * freq / math.sqrt(d); b1 = rng.standard_normal(h) * 0.5
    w2 = rng.standard_normal(h) / math.sqrt(h)
    return lambda X: np.tanh(X @ W1 + b1) @ w2


class RFF:
    def __init__(self, rng, d=D_IN, f=F):
        self.O = rng.standard_normal((d, f)); self.b = rng.uniform(0, 2 * math.pi, f)
    def __call__(self, X):
        return np.hstack([math.sqrt(2.0 / F) * np.cos(X @ self.O + self.b), X / 2.0, np.ones((len(X), 1))])


class NIG:
    """Conjugate NIG linear model (one output). Natural statistics only."""
    def __init__(self, D, a0, b0):
        self.S = np.zeros((D, D)); self.Bv = np.zeros(D); self.n = 0.0; self.syy = 0.0
        self.a0, self.b0, self.D = a0, b0, D
        self._dirty = True
    def add(self, Z, y, w=None):
        w = np.ones(len(y)) if w is None else w
        self.S += (Z * w[:, None]).T @ Z; self.Bv += Z.T @ (w * y); self.n += w.sum(); self.syy += (w * y * y).sum()
        self._dirty = True
    def post(self):
        if self._dirty:
            L = np.linalg.cholesky(self.S + LAM * np.eye(self.D))
            m = np.linalg.solve(L.T, np.linalg.solve(L, self.Bv))
            an = self.a0 + self.n / 2; bn = self.b0 + 0.5 * max(self.syy - m @ self.Bv, 0.0)
            self._c = (L, m, an, bn); self._dirty = False
        return self._c
    def sigma2(self):
        L, m, an, bn = self.post(); return bn / max(an - 1, 1e-9)
    def loglik(self, Z, y, dof_cap=None, scale=1.0):
        L, m, an, bn = self.post()
        v = np.linalg.solve(L, Z.T); q = (v * v).sum(0)
        s2 = (bn / an) * (1 + q) * scale ** 2; nu = 2 * an if dof_cap is None else min(2 * an, dof_cap)
        r2 = (y - Z @ m) ** 2 / s2
        return float(np.sum(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * math.pi * s2)
                            - (nu + 1) / 2 * np.log1p(r2 / nu)))


def prior_loglik(Z, y, a0, b0, dof_cap=None):
    q = (Z * Z).sum(1) / LAM; s2 = (b0 / a0) * (1 + q); nu = 2 * a0 if dof_cap is None else min(2 * a0, dof_cap)
    r2 = y ** 2 / s2
    return float(np.sum(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * math.pi * s2)
                        - (nu + 1) / 2 * np.log1p(r2 / nu)))


def run(stream, phi, arm, tau=10.0, mp=2, hz=1 / 64):
    full = arm == "full"; cap = 4.0 if full else None
    D = phi(np.zeros((1, D_IN))).shape[1] if stream["d_in"] == D_IN else None
    vers, cur, shadow = [], None, None
    pending = []; streak = {"new": 0, "reuse": (None, 0)}
    log = {"spawns": [], "switches": [], "rel": 0, "drift": 0, "assign": []}
    X, Y = stream["X"], stream["Y"]
    for t0 in range(0, len(Y), B):
        Z = phi(X[t0:t0 + B]); y = Y[t0:t0 + B]
        if not vers:
            v = NIG(Z.shape[1], A0, 1.0 * (A0 - 1)); v.add(Z, y); vers.append(v); cur = 0
            shadow = NIG(Z.shape[1], A0, 1.0 * (A0 - 1)); shadow.add(Z, y); log["assign"].append(0); continue
        H = {("reuse", i): v.loglik(Z, y, cap) for i, v in enumerate(vers)}
        if full:
            sig = np.median([v.sigma2() for v in vers]); b0 = sig * (A0 - 1)
        else:
            b0 = 1.0 * (A0 - 1)
        H[("new", None)] = prior_loglik(Z, y, A0, b0, cap)
        prior = {k: (math.log(1 - hz) if k == ("reuse", cur) else
                     math.log(hz * 0.5 / max(1, len(vers) - 1)) if k[0] == "reuse" else math.log(hz * 0.5))
                 for k in H}
        if full:
            for kap in (2.0, 4.0):
                H[("rel", kap)] = vers[cur].loglik(Z, y, cap, scale=kap); prior[("rel", kap)] = math.log(hz * 0.25)
            H[("drift", None)] = shadow.loglik(Z, y, cap); prior[("drift", None)] = math.log(hz * 0.5)
        post = {k: H[k] + prior[k] for k in H}
        best = max(post, key=post.get); srt = sorted(post.values(), reverse=True); margin = srt[0] - srt[1]
        kind = best[0]
        if kind == "new" and margin >= tau:
            streak["new"] += 1
        else:
            streak["new"] = 0
        if kind == "reuse" and best[1] != cur:
            streak["reuse"] = (best[1], streak["reuse"][1] + 1 if streak["reuse"][0] == best[1] else 1)
        else:
            streak["reuse"] = (None, 0)
        pending.append((Z, y)); pending = pending[-mp:]
        if streak["new"] >= mp:
            v = NIG(Z.shape[1], A0, b0)
            for Zp, yp in pending:
                v.add(Zp, yp)
            vers.append(v); cur = len(vers) - 1; streak["new"] = 0; log["spawns"].append(t0)
            shadow = NIG(Z.shape[1], A0, b0)
            for Zp, yp in pending:
                shadow.add(Zp, yp)
            log["assign"].append(cur); continue
        if streak["reuse"][1] >= mp:
            cur = streak["reuse"][0]; streak["reuse"] = (None, 0); log["switches"].append(t0)
        w = None
        if kind == "rel" and full:
            w = np.full(len(y), 1.0 / best[1] ** 2); log["rel"] += 1
        if kind == "drift" and full:
            log["drift"] += 1
        vers[cur].add(Z, y, w)
        if full:  # discounted shadow of the current version (drift hypothesis), gamma = 0.98 per batch
            shadow.S *= 0.98; shadow.Bv *= 0.98; shadow.n *= 0.98; shadow.syy *= 0.98; shadow._dirty = True
            shadow.add(Z, y)
        log["assign"].append(cur)
    return len(vers), log


def make_streams(seed):
    rng = np.random.default_rng(seed)
    fA, fB = tanh_net(rng), tanh_net(rng)
    out = {}
    N = 9600
    X = rng.standard_normal((N, D_IN)); out["stationary"] = dict(X=X, Y=fA(X) + 0.05 * rng.standard_normal(N), d_in=D_IN)
    X = rng.standard_normal((N, D_IN)); out["heavy_t3"] = dict(X=X, Y=fA(X) + 0.05 * rng.standard_t(3, N), d_in=D_IN)
    X = rng.standard_normal((4800, D_IN)); ph = np.repeat([0, 1, 0, 1, 0], 960)
    out["ABABA"] = dict(X=X, Y=np.where(ph == 0, fA(X), fB(X)) + 0.05 * rng.standard_normal(4800), d_in=D_IN, phase=ph)
    X = rng.standard_normal((4800, D_IN)); sd = np.where(np.arange(4800) < 2400, 0.05, 0.15)
    out["noise_jump_x3"] = dict(X=X, Y=fA(X) + sd * rng.standard_normal(4800), d_in=D_IN)
    X = rng.standard_normal((4800, D_IN)); s = np.clip((np.arange(4800) - 1200) / 2400, 0, 1)
    out["drift_A_to_B"] = dict(X=X, Y=(1 - s) * fA(X) + s * fB(X) + 0.05 * rng.standard_normal(4800), d_in=D_IN)
    keys = rng.standard_normal((2000, D_IN)); vals = rng.standard_normal(2000)
    idx = np.concatenate([np.tile(np.arange(b * 100, (b + 1) * 100), 2) for b in range(20)])
    out["capacity_facts"] = dict(X=keys[idx], Y=vals[idx], d_in=D_IN)
    return out


def latency(log, phase):
    """batches after each phase start until the assigned version is the phase's version for 2 consecutive batches."""
    a = np.array(log["assign"]); pb = phase[::B][:len(a)]
    starts = [i for i in range(1, len(pb)) if pb[i] != pb[i - 1]]
    lat = []
    for s0 in starts:
        # version of this regime = majority assignment over the last half of the phase
        e = next((i for i in starts if i > s0), len(pb)); mid = (s0 + e) // 2
        maj = np.bincount(a[mid:e]).argmax(); k = 0
        while s0 + k + 1 < e and not (a[s0 + k] == maj and a[s0 + k + 1] == maj):
            k += 1
        lat.append(k)
    return lat


def main():
    t0 = time.time(); res = []
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check1.json")
    for seed in (0, 1, 2):
        streams = make_streams(seed); phi = RFF(np.random.default_rng(1000 + seed))
        for name, st in streams.items():
            for arm in ("full", "noalt"):
                nv, log = run(st, phi, arm)
                row = dict(seed=seed, stream=name, arm=arm, versions=nv, n_spawns=len(log["spawns"]),
                           n_switches=len(log["switches"]), rel_batches=log["rel"], drift_batches=log["drift"])
                if "phase" in st:
                    row["reid_latency_batches"] = latency(log, st["phase"])
                res.append(row); print(json.dumps(row), flush=True)
    tmp = out + ".tmp"
    json.dump({"rows": res, "wall_s": time.time() - t0, "numpy": np.__version__}, open(tmp, "w"), indent=1)
    os.replace(tmp, out)
    print("wall_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
