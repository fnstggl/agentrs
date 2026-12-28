"""The joint learner: a trained neural feature net as a prior over laws, exact programs on top of it.

dy_i/dt = X_i(state, memories) c_i + sum_k w_k program_k,   c_i ~ N(0, prior the net learned),   programs chosen because the evidence demands them.
With the net integrated out, choosing programs is the same forward selection as in ``Scholar``, only the noise of the rows is now sensor noise + everything the net can explain by itself.
So a program enters only for what the net cannot say: growth that leaves the finished learner exactly as it was until evidence asks for more.
"""
from __future__ import annotations

import pickle

import numpy as np

from . import graph as G
from . import scholar as Z
from .rec import art


class Prior:
    """A trained ``nets.Basis`` in plain numpy."""

    def __init__(self, tag):
        st = pickle.load(open(art(f"P_{tag}.pkl"), "rb"))
        assert st["cfg"]["kind"] == "basis"
        s = {k: v.numpy().astype(np.float32) for k, v in st["state"].items()}
        self.tag, self.k = tag, st["cfg"]["k"]
        L = sorted({int(k.split(".")[1]) for k in s if k.startswith("phi.")})
        self.phi = [(s[f"phi.{i}.weight"].T, s[f"phi.{i}.bias"]) for i in L]
        L = sorted({int(k.split(".")[1]) for k in s if k.startswith("sparse.")})
        self.sp = [(s[f"sparse.{i}.weight"].T, s[f"sparse.{i}.bias"]) for i in L]
        self.logv, self.logs, self.logc, self.tau = s["logv"], float(s["logs"]), float(s["logc"]), np.exp(s["ltau"])

    @staticmethod
    def mlp(layers, x):
        for i, (W, b) in enumerate(layers):
            x = x @ W + b
            if i + 1 < len(layers):
                x = x / (1 + np.exp(-np.clip(x, -40, 40)))
        return x

    def feats(self, x, m, C):
        """x [...,V], m [...,V,2] -> [...,C,V*k+1]"""
        V = x.shape[-1]
        s = x.shape[:-1] + (C, V)
        a, b = np.broadcast_to(x[..., :C, None], s), np.broadcast_to(x[..., None, :], s)
        z = np.empty(s + (9,), np.float32)
        z[..., 0], z[..., 1], z[..., 2] = a, b, a * b
        z[..., 3:5] = m[..., None, :, :]
        z[..., 5] = m[..., :C, None, 0]
        z[..., 6:] = 0
        z[..., :, :C, 6], z[..., :, C:, 7] = 1, 1
        z[..., range(C), range(C), 8] = 1
        f = self.mlp(self.phi, z)
        return np.concatenate([f.reshape(f.shape[:-2] + (-1,)), np.ones(f.shape[:-2] + (1,), np.float32)], -1)

    def along(self, y, U, dt, C):
        """Features at the start of every step of a measured path."""
        x = np.concatenate([y[:-1], U], 1).astype(np.float32)
        a, m, M = 1 - np.exp(-dt / self.tau), np.zeros((x.shape[1], 2), np.float32), []
        for t in range(len(x)):
            m = m + a * (x[t][:, None] - m)
            M.append(m)
        return self.feats(x, np.stack(M), C)

    def variances(self, V):
        return np.exp(np.concatenate([np.tile(self.logv, V), [self.logc]]))

    def tighten(self, c, V):
        """The rule the net learned for shrinking groups that came out small; c [P] first estimate -> factor on the variances."""
        q = c[:-1].reshape(V, self.k)
        e = np.log((q ** 2).mean(-1) + 1e-5)
        z = self.mlp(self.sp, np.stack([e, e - e.mean(), np.full_like(e, np.log(self.k))], -1).astype(np.float32))[:, 0]
        return z


class Hybrid(Z.Scholar):
    """``Scholar`` with a net inside. Hypotheses: net with programs, net alone, nothing changes, net draws, programs alone."""

    def __init__(self, prior, library=None, habits=None, knobs=None, seed=0):
        super().__init__(library, habits, knobs, seed)
        self.prior = prior

    def update(self, b, ob=None, extra=()):
        if ob is not None:
            b.add(ob)
        if not b.runs:
            return b
        P, C, V = self.prior, b.N, b.N + b.M
        if not hasattr(b, "nx") or len(b.nx) > len(b.runs):
            b.nx = []
        b.nx = b.nx + [P.along(q["y"], q["U"], b.dt, C) for q in b.runs[len(b.nx):]]
        X = np.concatenate(b.nx)                                                            # [n,C,Pn]
        self.sizes = np.array([G.size(q["p"]) for q in self.lib.items] + [6.0])
        r, v0, age = self.rows(b)
        n = len(r)
        run = np.repeat(np.arange(len(b.runs)), [q["T"] for q in b.runs])
        F, meta = self.matrix(b, "map", extra)
        item = np.array([m[0] for m in meta])
        rr = np.random.default_rng([self.seed & 0xFFFFFFFF, len(b.runs)])
        lv = np.repeat(self.prior.variances(V)[None], C, 0)
        s0 = np.exp(P.logs)
        E, fits, free = [], [], []
        for i in range(C):                                                                  # the net alone, as it was trained
            w = 1.0 / (s0 + v0[:, i])
            A = (X[:, i] * w[:, None]).T @ X[:, i]
            g = (X[:, i] * w[:, None]).T @ r[:, i]
            c1 = np.linalg.solve(A + np.diag(1 / lv[i]) + 1e-4 * np.eye(len(g)), g)
            z = P.tighten(c1, V)
            l2 = np.clip(np.log(lv[i]) + np.concatenate([np.repeat(z, P.k), [0.0]]), -8, 4)
            H = A + np.diag(np.exp(-l2)) + 1e-4 * np.eye(len(g))
            E.append({"w": w, "A": A, "l2": l2, "H": H, "c": np.linalg.solve(H, g)})
        gp = b.gp = [self.marginal(b, X[:, i], E[i], n) for i in range(C)]
        for i in range(C):
            W = gp[i]
            Fw, y, one = W @ F, (W @ r[:, i]).astype(float), (W @ np.ones(n, np.float32)).astype(float)
            free.append(float(((W ** 2).sum(0) / E[i]["w"]).sum()))                                       # rows left after the net took its share (trace)
            fits.append((Fw, y, one, self.explain(Fw, y, one, item, age, [], free[i])))
        more = self.variants(b, meta, [c for f in fits for c in f[3][0]]) if self.knobs["adapt"] and len(b.runs) > 1 else []
        if more or b.extra:
            F, meta = self.matrix(b, "map", list(extra) + b.extra + [q for q in more if all(q[1] != z[1] for z in b.extra)])
            item = np.array([m[0] for m in meta])
            fits = [((Fw := gp[i] @ F), y, one, self.explain(Fw, y, one, item, age, [], free[i])) for i, (_, y, one, _) in enumerate(fits)]
        for i in range(C):
            other = {self.lib.items[item[c]]["id"] for j in range(C) if j != i for c in fits[j][3][0] if item[c] >= 0}
            if other:
                fits[i] = fits[i][:3] + (self.explain(*fits[i][:3], item, age, sorted(other), free[i]),)
        b.extra = self.keep_variants(meta, [f[3] for f in fits], more + b.extra)
        b.kind = "map"

        def build(sel, th, draw=False):
            """Complete an explanation: given programs and their numbers, the net takes what is left."""
            eq, net = [], np.zeros((C, X.shape[2]))
            for i in range(C):
                y = r[:, i] - th[i][0] - F[:, sel[i]] @ th[i][1:]
                net[i] = np.linalg.solve(E[i]["H"], (X[:, i] * E[i]["w"][:, None]).T @ y)
                if draw:
                    net[i] += self.knobs["spread"] * np.linalg.solve(np.linalg.cholesky(E[i]["H"]).T, rr.normal(size=len(net[i])))
                eq.append({"terms": [meta[c] for c in sel[i]], "w": th[i], "s2": 1.0})
            return {"kind": "map", "eq": eq, "cols": [list(s) for s in sel], "net": net, "weight": 1.0, "draw": draw}
        none = [[] for _ in range(C)]
        zero = [np.zeros(1)] * C
        best = [f[3][0] for f in fits]
        H = [build(best, [f[3][1] for f in fits])]
        if any(best):
            H.append(build(none, zero))
        H.append({"kind": "map", "eq": [{"terms": [], "w": np.zeros(1), "s2": 1.0} for _ in range(C)], "cols": none, "net": None, "weight": 1.0})
        H.append(build(none, zero, True))
        while len(H) < self.knobs["hypotheses"]:
            sel, th, dr = [], [], len(H) % 2 == 0
            for i in range(C):
                Fw, y, one, f = fits[i]
                keep = f[4]
                c = [int(keep[q]) for q in self.select(Fw[:, keep], y, one, f[5], f[6], item[keep], rr.gumbel(0, 1, len(keep)) * self.knobs["spread"], free=free[i])]
                sel.append(c)
                th.append(self.solve(Fw, c, y, one, f[5], rr if dr else None)[0] if c else np.zeros(1))
            H.append(build(sel, th, dr))
        b.hyps = H
        # weights: every explanation judged on runs left out of its numbers
        g = min(len(b.runs), 4)
        e = []
        for h in H:
            own = None
            if g > 1 and h["net"] is not None:
                _, A0, c0 = self.machine(b, h)
                at = {k: j for j, k in enumerate(h["at"])}
                A_, c_, N_ = np.repeat(A0[None], len(b.runs), 0), np.repeat(c0[None], len(b.runs), 0), np.repeat(h["net"][None], len(b.runs), 0)
                for f in range(g):
                    k = run % g != f
                    for i in range(C):
                        S_ = h["cols"][i]
                        Xi, w = X[k, i], E[i]["w"][k]
                        Ht = (Xi * w[:, None]).T @ Xi + np.diag(np.exp(-E[i]["l2"])) + 1e-4 * np.eye(Xi.shape[1])
                        if S_:                                                              # programs and net together, programs with a wide prior
                            Q = np.concatenate([Xi, np.ones((k.sum(), 1)), F[k][:, S_]], 1).astype(float)
                            sc = np.concatenate([np.ones(Xi.shape[1]), np.sqrt((Q[:, Xi.shape[1]:] ** 2).mean(0)) + 1e-9])
                            Q = Q / sc
                            D = np.concatenate([np.exp(-E[i]["l2"]) + 1e-4, np.full(len(S_) + 1, 1e-2)])
                            t = np.linalg.solve((Q * w[:, None]).T @ Q + np.diag(D), (Q * w[:, None]).T @ r[k, i]) / sc
                            N_[f::g, i], c_[f::g, i] = t[: Xi.shape[1]], t[Xi.shape[1]]
                            row = np.zeros(A0.shape[1])
                            for c, v in zip(S_, t[Xi.shape[1] + 1:]):
                                row[at[meta[c][1], meta[c][2]]] += v
                            A_[f::g, i] = row
                        else:
                            N_[f::g, i] = np.linalg.solve(Ht, (Xi * w[:, None]).T @ r[k, i])
                own = (A_, c_, N_)
            e.append(self.replay(b, h, own))
        e, nt = np.array(e), np.array([sum(len(q["terms"]) for q in h["eq"]) for h in H], float)
        t = np.broadcast_to(self.rule("trust", np.log(e + 0.02), np.zeros(len(e)), np.full(len(e), float(len(b.runs))), nt), e.shape)
        p = np.exp(np.clip(t - t.max(), -50, 0))
        for h, q, x in zip(H, p / p.sum(), e):
            h["weight"], h["replay"] = float(q), float(x)
        b.log.append({"runs": len(b.runs), "replay": e.round(4).tolist(), "weight": (p / p.sum()).round(4).tolist(), "terms": nt.tolist()})
        return b

    def whiten(self, b, i, X):
        return b.gp[i] @ X.astype(np.float32)

    def marginal(self, b, X, E, n):
        """Inverse Cholesky factor of the covariance of one channel's rows when the net is integrated out."""
        K = (X * np.exp(E["l2"])) @ X.T + np.diag(1.0 / E["w"])
        return np.linalg.inv(np.linalg.cholesky(K + 1e-6 * np.eye(n))).astype(np.float32)

    def rollout(self, b, h, y0, U, T, own=None):
        if h.get("net") is None:
            return super().rollout(b, h, y0, U, T, None if own is None else own[:2])
        mc, A, c0 = self.machine(b, h)
        N = h["net"]
        if own is not None:
            A, c0, N = own
        B, C = len(y0), b.N
        low, high = self.seen(b)
        y, m = np.asarray(y0, float).copy(), np.zeros((B, C + b.M, 2), np.float32)
        a, out, mem = 1 - np.exp(-b.dt / self.prior.tau), [y], mc.start(B) if mc else None
        with np.errstate(all="ignore"):
            for t in range(T):
                x = np.concatenate([y, U[:, t]], 1).astype(np.float32)
                m = m + a * (x[..., None] - m)
                f = self.prior.feats(x, m, C)                                              # [B,C,P]
                k = (f * N).sum(-1) + c0
                if mc:
                    v, sig = mc.run([*y.T, *U[:, t].T], mem, 1.0)
                    v = np.nan_to_num(np.stack([np.broadcast_to(np.asarray(q, float), (B,)) for q in v]), nan=0.0, posinf=1e4, neginf=-1e4)
                    k = k + (np.einsum("bnk,kb->bn", A, v) if own is not None else (A @ v).T)
                    if mc.mem:
                        mem = mc.write(mem, sig, B)
                y = np.clip(y + b.dt * k, low.T, high.T)
                out.append(y)
        return np.stack(out, 1)


def learner(prior, library, habits=None, knobs=None, seed=0):
    """prior None: programs only."""
    return Z.Scholar(library, habits, knobs, seed) if prior is None else Hybrid(prior if isinstance(prior, Prior) else Prior(prior), library, habits, knobs, seed)
