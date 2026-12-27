"""E2: a mind cheap enough for branching, stronger one-step rules, and the jobs that train and compare experiment policies.

NetMind   the trained feature net with its exact closed-form belief; its explanations are draws from that belief, so it has expectations (and doubts) before the first experiment as well
rules     random, cheap, info, info_price, focus (exact expected reduction of doubt about the learner's own practice questions), focus_price, fill
bounds    script (knows the structure of the puzzles), plan1 (privileged: looks one real step ahead), planN (privileged: looks to the end of the budget)
"""
from __future__ import annotations

import functools
import pickle

import numpy as np
import torch

from . import hybrid as H
from . import labs as L
from . import policy as Q
from .rec import art, boot, rng, stable_seed

DRAWS = 8


class NetMind(Q.Physical):
    def __init__(self, world, judge, prior, spend=Q.SPEND, seed=0, draws=DRAWS):
        self.w, self.j, self.spend, self.seed, self.H = world, judge, spend, seed, draws
        self.spec = dict(world.spec(), budget=spend)
        self.net = prior if isinstance(prior, H.Prior) else H.Prior(prior)
        sp = self.spec
        self.scale = np.asarray(sp["size"], float)
        self.C, self.V, self.dt = sp["N"], sp["N"] + sp["M"], sp["dt"]
        self.lv = self.net.variances(self.V)
        r = rng("own questions", *world.key, seed)
        q = [L.sample_action(sp, r, sp["T"], "probe") for _ in range(4)]                       # what the learner asks itself: the same kind of question the judge will ask, but its own
        self.qy, self.qU = np.array([a["y0"] for a in q]) / self.scale, np.stack([L.schedule(a, sp["T"], sp["M"]) for a in q])
        self.lo0, self.hi0 = np.asarray(sp["lo"], float) / self.scale, np.asarray(sp["hi"], float) / self.scale
        if sp["fixed"]:
            self.lo0, self.hi0 = self.lo0 - 1.0, self.hi0 + 1.0

    def start(self):
        P = len(self.lv)
        s = {"A": np.zeros((self.C, P, P)), "g": np.zeros((self.C, P)), "lo": self.lo0, "hi": self.hi0, "lab": L.fresh_state(self.w, self.spend), "acts": [], "ys": [], "k": 0}
        return self.belief(s)

    def belief(self, s):
        e = rng("draws", *self.w.key, self.seed, s["k"]).normal(size=(self.H, self.C, len(self.lv)))
        M, D = [], []
        for i in range(self.C):
            I = np.eye(len(self.lv))
            l2 = np.log(self.lv)
            if s["k"]:
                c1 = np.linalg.solve(s["A"][i] + np.diag(1 / self.lv) + 1e-4 * I, s["g"][i])
                l2 = np.clip(l2 + np.concatenate([np.repeat(self.net.tighten(c1, self.V), self.net.k), [0.0]]), -8, 4)
            K = s["A"][i] + np.diag(np.exp(-l2)) + 1e-4 * I
            m = np.linalg.solve(K, s["g"][i])
            M.append(m)
            D.append(m + np.linalg.solve(np.linalg.cholesky(K).T, e[:, i].T).T)
        s["mean"], s["draws"] = np.stack(M), np.stack(D, 1)                                   # [C,P], [H,C,P]
        s["own"] = self.roll(s, self.qy, self.qU, self.spec["T"], np.concatenate([s["mean"][None], s["draws"]]))
        return s

    def step(self, s, a, tape="real"):
        lab, ob = L.transition(self.w, s["lab"], a, tape)
        y = ob["y"] / self.scale
        X = self.net.along(y, ob["U"], self.dt, self.C).astype(float)                          # [T,C,P]
        w = 1.0 / (np.exp(self.net.logs) + 2 * (ob["sigma"] / self.scale) ** 2 / self.dt ** 2)
        r = (y[1:] - y[:-1]) / self.dt
        z = {"A": s["A"] + np.einsum("tcp,tcq,c->cpq", X, X, w), "g": s["g"] + np.einsum("tcp,tc,c->cp", X, r, w), "lo": np.minimum(s["lo"], y.min(0)), "hi": np.maximum(s["hi"], y.max(0)),
             "lab": lab, "acts": s["acts"] + [a], "ys": s["ys"] + [y], "k": s["k"] + 1}
        return self.belief(z)

    def roll(self, s, y0, U, T, W):
        """Paths [B,len(W),T+1,C] of all starts under all sets of coefficients."""
        B, K, C = len(y0), len(W), self.C
        d = s["hi"] - s["lo"] + 1e-3
        low, high = s["lo"] - d, s["hi"] + d
        y = np.repeat(np.asarray(y0, float)[:, None], K, 1).reshape(B * K, C)
        u, w = np.repeat(U, K, 0), np.tile(W, (B, 1, 1))
        a, m, out = 1 - np.exp(-self.dt / self.net.tau), np.zeros((B * K, self.V, 2), np.float32), [y]
        for t in range(T):
            x = np.concatenate([y, u[:, t]], 1).astype(np.float32)
            m = m + a * (x[..., None] - m)
            y = np.clip(y + self.dt * np.einsum("bcp,bcp->bc", self.net.feats(x, m, C), w), low, high)
            out.append(y)
        return np.stack(out, 1).reshape(B, K, T + 1, C)

    def views(self, s, acts):
        T = self.spec["T"]
        P = self.roll(s, np.array([a["y0"] for a in acts]) / self.scale, np.stack([L.schedule(a, T, self.spec["M"]) for a in acts]), T, s["draws"])
        P = np.stack([Q.thin(P[i][:, : a["T"] + 1]) for i, a in enumerate(acts)])
        own = Q.thin(s["own"])[:, 1:]                                                         # [4,H,N,PT]
        sig, left = self.spec["sigma"] / self.scale, self.left(s)
        doubt = float(np.log(own.var(1).mean() + 1e-3))
        return {"P": P, "w": np.full(self.H, 1 / self.H), "s": np.stack([sig * (0.25 if a.get("fine") else 1.0) for a in acts]),
                "past": np.stack([Q.thin(y) for y in s["ys"]]) if s["ys"] else np.zeros((0, self.C, Q.PT)), "askd": np.abs(own[:, :, None] - own[:, None]).mean(0), "own": own,
                "ctx": np.array([[self.price(a), left / self.spend, (left - self.price(a)) / self.spend, a["T"] / T, float(bool(a.get("fine"))), doubt] for a in acts])}

    def predict(self, s, y0, U, T):
        return self.roll(s, np.asarray(y0) / self.scale, U, T, s["mean"][None])[:, 0] * self.scale

    def worth(self, s):
        return -float(np.log(np.mean(self.j.errors(self.predict(s, self.j.y0, self.j.U, self.w.T_long)) ** 2) + 0.01))


def focus(mind, s, v):
    """Expected reduction of the variance of the answers to the learner's own questions, one step ahead."""
    P, w, sg = v["P"], v["w"], v["s"]
    A = len(P)
    if "own" in v:                                                                          # many-dimensional belief: Gaussian conditioning within the draws
        K = len(w)
        Y = (v["own"] - v["own"].mean(1, keepdims=True)).transpose(1, 0, 2, 3).reshape(K, -1)
        out = []
        for i in range(A):
            D = ((P[i] - P[i].mean(0)) / sg[i][None, :, None]).reshape(K, -1) * np.sqrt(3.0)          # eight points stand for the whole course of 24
            C = np.linalg.solve(np.eye(K) + D @ D.T / (K - 1), Y)
            out.append(((Y ** 2).sum() - (Y * C).sum()) / (K - 1))
        return np.array(out)
    ask = v["ask"][:, 0, 0]                                                                 # puzzles: exact over the possible worlds
    X = (P / sg[:, None, :, None]).reshape(A, len(w), -1)
    d = ((X[:, :, None] - X[:, None]) ** 2).sum(-1) / (2 * 16.0 / 2)                          # the same widened likelihood the mind uses, two measurements per point
    p = np.exp(-d) * w[None, None]
    p = p / p.sum(-1, keepdims=True)
    var = (p * ask ** 2).sum(-1) - ((p * ask).sum(-1)) ** 2
    m = w @ ask
    return (w @ ask ** 2 - m ** 2) - (var * w).sum(-1)


class Chooser(Q.Chooser):
    def scores(self, mind, s, acts, r):
        n = self.name
        if n == "info" and isinstance(mind, NetMind):
            v = mind.views(s, acts)
            return 0.5 * np.log1p(Q.spread(v) / v["s"][..., None] ** 2).sum((1, 2)) / Q.PT
        if n in ("focus", "focus_price"):
            q = focus(mind, s, mind.views(s, acts))
            return q / (np.array([mind.price(a) for a in acts]) if n == "focus_price" else 1.0)
        if n == "script":
            g = np.bincount(mind.th["g"], mind.weights(s), mind.G)
            want = "warm" if mind.chain == 3 and not s["warm"] else ("scan" if g.max() < 0.8 else f"read{int(g.argmax())}")
            return np.array([float(a == want) for a in acts])
        if n == "planN":
            return Q.branch(mind, s, acts, Chooser("focus", n=self.n), ("planN", self.seed, s["k"]), tapes=1, depths=(99,))[:, 0]
        return super().scores(mind, s, acts, r)


# ---- jobs ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=4096)
def nth(split, f, k, first):
    """Index of the k-th usable world of a family."""
    q = L.usable(split, f, k + 1, first=first, limit=60 + 8 * k)[0]
    return q[k % len(q)]


def minds(kind, purpose, i, net=None, seed=0, split="train"):
    """The i-th task of a purpose. puzzle2/puzzle3: chains; puzzle2g5: more instruments than ever practised; physical: worlds of the given split."""
    if kind.startswith("puzzle"):
        c = int(kind[6]) if len(kind) > 6 else 2 + i % 2
        G = int(kind.split("g")[1]) if "g" in kind else 3
        return Q.Puzzle((purpose, kind, i), chain=c, G=G)
    if kind == "ml":
        from . import ml
        w, j = ml.world(split, i, purpose)
        return NetMind(w, j, net, seed=seed)
    F = L.families(split)
    f = F[i % len(F)]
    q = nth(split, f, i // len(F), {"harvest": 100, "eval": 0}[purpose])
    w, j, _ = L.cached(split, f, q)
    return NetMind(w, j, net, seed=seed)


def chooser(name, seed=0, propose=0, n=8):
    """A rule's name, or the tag of a trained value network."""
    if name.startswith("Q:"):
        return Chooser("net", Q.load(name[2:]), seed, n, propose)
    return Chooser(name, None, seed, n, propose)


def harvest(tag, kind, first, n, behave=("random",), follow=("focus",), net=None, tapes=2, states=2, depths=(1, 3, 99), seed=0):
    """States met by the behaviour policies, every candidate tried from each of them. Returns for several follow-up policies on the same states (for the test of outdated targets)."""
    out, pr = [], H.Prior(net) if net else None
    B, C = [chooser(b, seed) for b in behave], [chooser(f, seed) for f in follow]
    for i in range(first, first + n):
        m = minds(kind, "harvest", i, pr, seed)
        r = rng("harvest", kind, i, seed)
        c = B[int(r.integers(len(B)))]
        _, log = Q.investigate(m, c, ("harvest", kind, i, seed), keep=True)
        S = [s for s, *_ in log]
        for k in sorted(r.choice(len(S), min(states, len(S)), replace=False)):
            acts = m.bank(S[k], rng("bank", kind, i, seed, k), 8)
            if len(acts) < 2:
                continue
            R = np.stack([Q.branch(m, S[k], acts, f, ("harvest", kind, i, seed, int(k)), tapes, depths) for f in C])                            # [follow, actions, depths]
            v = m.views(S[k], acts)
            v.pop("own", None)
            out.append(({q: np.asarray(x, np.float32) for q, x in v.items()}, R.astype(np.float32), i))
    pickle.dump(out, open(art(f"q_{tag}.pkl"), "wb"), 4)
    R = [x[1] for x in out]
    return {"states": len(out), "depths": list(depths), "follow": list(follow), "headroom": [[round(float(np.mean([x[f, :, d].max() - x[f, :, d].mean() for x in R])), 4) for d in range(len(depths))] for f in range(len(C))],
            "one step against to the end": round(float(np.nanmean([np.corrcoef(x[-1, :, 0], x[-1, :, -1])[0, 1] for x in R if x[-1, :, 0].std() > 0 and x[-1, :, -1].std() > 0])), 3)}


def fit(tag, sources, seed=0, target=-1, follow=-1, init=None, epochs=30, lr=1e-3, limit=None, cfg=None):
    D = [(v, R[follow]) for q in sources for v, R, _ in pickle.load(open(art(f"q_{q}.pkl"), "rb"))]
    if limit:
        D = [D[i] for i in rng("limit", seed).permutation(len(D))[:limit]]
    net, info = Q.train_value(D, seed, epochs, lr, cfg, target, Q.load(init).state_dict() if init else None)
    Q.save(tag, net, info)
    return info


def compare(kind, names, n, net=None, split="dev", first=0, seeds=1, propose=0, cand=8):
    """The same fresh tasks for every way of choosing; ability after every experiment, price spent, order of experiments."""
    pr, out = H.Prior(net) if net else None, []
    C = {q: chooser(q, 0, propose if q.startswith("Q:") else 0, cand) for q in names}
    for i in range(first, first + n):
        for sd in range(seeds):
            m = minds(kind, "eval", i, pr, sd, split)
            row = {"task": i, "seed": sd, "cluster": getattr(m, "w", None).family if hasattr(m, "w") else kind, "start": round(m.worth(m.start()), 4)}
            for q, c in C.items():
                s, log = Q.investigate(m, c, ("eval", kind, i, sd), keep=True)
                row[q] = {"end": round(m.worth(s), 4), "path": [round(x[2], 4) for x in log], "cost": [round(m.price(x[1]), 3) for x in log], "acts": [x[1] for x in log] if kind.startswith("puzzle") else None}
            out.append(row)
    return {"kind": kind, "split": split, "rows": out}


def summary(res, base="focus"):
    R = res["rows"]
    names = [k for k in R[0] if isinstance(R[0][k], dict)]
    by = [r["cluster"] if not res["kind"].startswith("puzzle") else r["task"] for r in R]
    return {q: {"end": boot([r[q]["end"] for r in R], by), f"minus {base}": boot([r[q]["end"] - r[base]["end"] for r in R], by)} for q in names}
