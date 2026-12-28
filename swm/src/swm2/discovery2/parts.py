"""Familiar parts in unfamiliar wholes: a memory of laws that is asked channel by channel.

``recall`` recognises whole kinds. A mechanism it never met is then hardly cheaper than for a learner without memory, however many other kinds it knows (E20), although much of it may be familiar: a tank that drains, a lagging sensor. Here the
law of one channel of one remembered kind is a part. For every channel of a new world

    dz_i/dt = f_part(z, u, m; c) + s * g(z, u, m) + noise        c ~ N(0, 1): the numbers of the part,   g: general belief (``grown.Base``, a Gaussian process)

is compared, by the probability of the evidence, with the general belief alone. Every channel of every remembered kind under every assignment of its inputs to channels and actuators of the world is a candidate; their number is charged. The
answer is the mean over all alternatives, weighted by their probability. Different channels may use parts of different kinds, and kinds with fewer channels or actuators than the world take part as well.

Openness: how far evidence for a familiar part is to be believed depends on what worlds are like. Where kinds share parts it should be believed at once, where every kind is of its own it misleads. Two numbers (a surcharge b and a factor t on
the difference in log probability) are learned from the learner's own past: every remembered kind is treated as if it had never been met, and its later experiments say which numbers would have predicted them best.
"""
from __future__ import annotations

import itertools
import math
import pickle
import time

import numpy as np
import torch

from . import laws as W
from .rec import art, rng

SCALES = (1.0, 0.3, 0.05)                                                                     # size of the general belief, with and without a part


def places(K, N, M):
    """Every way to let channels and actuators of a world play the roles of the kind: ([A,N_K] channels, [A,M_K] actuators, [A,M_K] signs)."""
    P, Q, S = list(itertools.permutations(range(N), K.N)), list(itertools.permutations(range(M), K.M)), list(itertools.product((1.0, -1.0), repeat=K.M))
    A = [(p, q, s) for p in P for q in Q for s in S]
    return torch.tensor([a[0] for a in A]), torch.tensor([a[1] for a in A]), torch.tensor([a[2] for a in A])


def fields(K, z, V, dt):
    """z [B,T+1,N_K], V [B,T,M_K] in the roles of the kind -> [B,T,N_K,R+1]"""
    return K.fields(W.traces(z[:, :-1], V, dt, K.ltau.exp()))


def search(K, y, U, sig, live, dt, chunk=256):
    """Log probability of the change of every channel of the kind, under every placement: [A,N_K]."""
    A, out = places(K, y.shape[-1], U.shape[-1]), []
    k, T = live.shape
    with torch.no_grad():
        for i in range(0, len(A[0]), chunk):
            p, q, s = (a[i:i + chunk] for a in A)
            z = torch.stack([y[..., c] for c in p]).flatten(0, 1)
            V = torch.stack([U[..., c] * g for c, g in zip(q, s)]).flatten(0, 1)
            F = fields(K, z, V, dt).unflatten(0, (len(p), k))                                 # [a,k,T,N_K,R+1]
            r = ((z[:, 1:] - z[:, :-1]) / dt).unflatten(0, (len(p), k)) - F[..., 0]
            w = (live[None, ..., None] / (torch.exp(K.logs) + 2 * (sig[p] / dt) ** 2)[:, None, None]).expand_as(r)
            f = lambda q_: q_.flatten(1, 2).transpose(1, 2).double()
            out.append(W.evidence(F[..., 1:].flatten(1, 2).transpose(1, 2).double(), f(r), f(w))[0])
    return A, torch.cat(out)


class Belief:
    def __init__(self, memory, base, obs, spec, top=6, whole=False, open_=(0.0, 1.0)):
        """memory {name: Kind}. obs with "sigma". whole: control, all channels must use parts of one kind in one placement (recognition as in ``recall``, same arithmetic)."""
        self.base, self.spec, self.sc = base, spec, np.asarray(spec["size"], float)
        N, M, dt = spec["N"], spec["M"], spec["dt"]
        y, U, sig, live = W.pad(obs, spec)
        found = [[] for _ in range(N)]                                                       # per channel: (log probability, kind, channel of the kind, placement)
        count = np.zeros(N)
        for n, K in memory.items():
            if K.N > N or K.M > M or (whole and (K.N, K.M) != (N, M)):
                continue
            A, s = search(K, y, U, sig, live, dt)
            if whole:
                a = int(s.sum(1).argmax())
                for j in range(K.N):
                    found[int(A[0][a, j])].append((float(s.sum(1)[a]), n, j, tuple(q[a] for q in A)))
                count += len(s)
                continue
            for i in range(N):
                for j in range(K.N):
                    at = torch.where(A[0][:, j] == i)[0]
                    a = at[s[at, j].argmax()]
                    found[i].append((float(s[a, j]), n, j, tuple(q[a] for q in A)))
                    count[i] += len(at)
        on = live.flatten().numpy() > 0
        P = [base.traces((o["y"] / self.sc).astype(np.float32), o["U"].astype(np.float32), dt) for o in obs]
        self.x, self.m = np.concatenate([p[0] for p in P]), np.concatenate([p[1] for p in P])
        X, r = base.feats(self.x, self.m, N).astype(float), np.concatenate([np.diff(o["y"] / self.sc, axis=0) / dt for o in obs])
        sens, n = 2 * (np.asarray(obs[0]["sigma"]) / self.sc / dt) ** 2, len(self.x)
        self.node = self.x * np.exp(-base.g["lall"]) / np.sqrt(N + M)
        DJ, first, eye = base.dist(self.node, self.node), np.log(base.variances(N + M)), np.eye(n)
        odds = base.g["odds"] - np.log(np.exp(base.g["odds"]).sum())
        self.memory, self.ways, self.options = memory, [], []
        for i in range(N):
            z = np.swapaxes(base.geo(self.x, self.m, i), 0, 1)
            DP, s = base.dist(z, z), base.senders(i, N, N + M)
            C = [base.cov(q, DP, DJ, s) for q in range(base.ways)]
            noise = [np.exp(base.logs + base.g["quiet"][q]) + sens[i] + 1e-6 for q in range(base.ways)]
            options = [(math.log(0.5) - math.log(len(SCALES)), None, g, r[:, i], None) for g in SCALES]        # the same freedom without a part
            for lp, name, j, place in sorted(found[i], key=lambda q: -q[0])[:top]:
                F = self.part(memory[name], j, place, y, U).numpy()[on].astype(float)
                options += [(math.log(0.5) - math.log(max(count[i], 1)) - math.log(len(SCALES)), (name, j, place), g, r[:, i] - F[:, 0], F[:, 1:]) for g in SCALES]
            out = []
            for prior, part, g, t, F in options:
                S = g * g
                add = 0.0 if F is None else F @ F.T
                L_ = S * ((X[:, i] * np.exp(first)) @ X[:, i].T + C[0]) + add + eye * noise[0]
                c = S * np.exp(first) * (X[:, i].T @ np.linalg.solve(L_, t))
                l2 = first + np.clip(np.concatenate([np.repeat(base.tighten(c, N + M), base.k), [0.0]]), -8, 4)
                K0 = S * (X[:, i] * np.exp(l2)) @ X[:, i].T + add
                for q in range(base.ways):
                    Lc = np.linalg.cholesky(K0 + S * C[q] + eye * noise[q])
                    a = np.linalg.solve(Lc, t)
                    ml = -0.5 * a @ a - np.log(np.diag(Lc)).sum()
                    out.append((prior + odds[q] + ml, part, g, q, Lc, a, l2, F))
            self.ways.append(None), self.options.append((out, X[:, i]))
        self.weigh(open_)

    def weigh(self, open_):
        """open_ (b, t): log odds of a part = prior + b + t * (log probability of the evidence with the part - without)."""
        b, t = open_
        self.familiar = []
        for i, (out, X) in enumerate(self.options):
            e, own = np.array([o[0] for o in out]), np.array([o[1] is not None for o in out])
            alone = np.logaddexp.reduce(e[~own])
            e = np.where(own, alone + b + t * (e - alone), e)
            p = np.exp(e - e.max())
            p /= p.sum()
            keep = [z for z in np.argsort(-p) if p[z] > 0.02][:8]
            W_ = []
            for z in keep:
                _, part, g, q, L_, a, l2, F = out[z]
                a = np.linalg.solve(L_.T, a)
                W_.append((p[z] / p[keep].sum(), part, g, q, g * g * a, np.exp(l2) * (X.T @ a) * g * g, None if F is None else F.T @ a))
            self.ways[i] = W_
            self.familiar.append(float(sum(w[0] for w in W_ if w[1] is not None)))
        return self

    def part(self, K, j, place, y, U):
        with torch.no_grad():
            return fields(K, y[..., place[0]], U[..., place[1]] * place[2], self.spec["dt"])[:, :, j].flatten(0, 1)

    def predict(self, y0, U, T):
        N, M, dt, base = self.spec["N"], self.spec["M"], self.spec["dt"], self.base
        z, U = np.asarray(y0, float) / self.sc, np.asarray(U, float)
        used = sorted({w[1][0] for q in self.ways for w in q if w[1] is not None})
        rate = {n: (1 - torch.exp(-dt / self.memory[n].ltau.exp())).detach().numpy() for n in used}
        m, own, out = np.zeros((len(z), N + M, 2), np.float32), {n: np.zeros((len(z), N + M, 2)) for n in used}, [z]
        a = 1 - np.exp(-dt / base.tau)
        for t in range(T):
            x = np.concatenate([z, U[:, t]], 1).astype(np.float32)
            m = m + a * (x[..., None] - m)
            for n in used:
                own[n] = own[n] + rate[n] * (x[..., None] - own[n])
            X, node = base.feats(x, m, N).astype(float), x * np.exp(-base.g["lall"]) / np.sqrt(N + M)
            DJ, d, seen = base.dist(node, self.node), np.zeros_like(z), {}
            for i in range(N):
                g, h = np.swapaxes(base.geo(x, m, i), 0, 1), np.swapaxes(base.geo(self.x, self.m, i), 0, 1)
                DP, s, C = base.dist(g, h), base.senders(i, N, N + M), {}
                for p, part, _, q, w, c, l in self.ways[i]:
                    if q not in C:
                        C[q] = base.cov(q, DP, DJ, s)
                    v = X[:, i] @ c + C[q] @ w
                    if part is not None:
                        name, j, place = part
                        K, key = self.memory[name], (name, *(tuple(e.tolist()) for e in place))
                        if key not in seen:
                            e = np.concatenate([place[0].numpy(), N + place[1].numpy()])
                            sg = np.concatenate([np.ones(K.N), place[2].numpy()])
                            f = np.concatenate([x[:, e] * sg, own[name][:, e, 0] * sg, own[name][:, e, 1] * sg], 1)
                            with torch.no_grad():
                                seen[key] = K.fields(torch.tensor(f, dtype=torch.float32)).numpy().astype(float)
                        F = seen[key][:, j]
                        v = v + F[:, 0] + F[:, 1:] @ l
                    d[:, i] += p * v
            z = np.clip(z + dt * d, -20, 20)
            out.append(z)
        return np.stack(out, 1) * self.sc


# ---- openness, learned from the own past -----------------------------------------------------------------------------------------------------------------------------------------------------
GRID = [(b, t) for t in (1.0, 0.3) for b in (1e9, 12.0, 6.0, 0.0, -6.0)] + [(-1e9, 1.0)]        # first: always believe the best part, last: never believe in one


def runs(D, a):
    """The experiments of a practice world as a laboratory would have reported them, and what the learner knows about it. a: index in a pack (``packs.build``)."""
    N, M, dt, size = int(D["N"][a]), int(D["M"][a]), float(D["dt"][a]), np.asarray(D["size"][a][: int(D["N"][a])], float)
    spec = {"N": N, "M": M, "dt": dt, "size": size}
    out = []
    for k in range(D["y"].shape[1]):
        T = int(D["n"][a][k])
        if T:
            out.append({"y": D["y"][a][k, : T + 1, :N].astype(float) * size, "U": D["U"][a][k, :T, :M].astype(float), "T": T, "sigma": D["sig"][a][k, :N].astype(float) * size, "noise": D["sig"][a][0, :N].astype(float) * size})
    return spec, out


def shorter(o, T):
    T = min(T, o["T"])
    return dict(o, y=o["y"][: T + 1], U=o["U"][:T], T=T)


def openness(name, memory, dataset, net="E4.kernel.s0", ks=(1, 2, 4, 8), most=24, per=1, seed=0, grid=GRID, only=None):
    """memory {space: Kind}, names "kind/size". For ``most`` remembered kinds: believe in a world of theirs without knowing the kind, from experiments whose last third is cut off, and predict its later, uncut experiments. only: spaces whose kinds are used for that."""
    from . import grown, packs
    D, base, t0, L_ = packs.load(dataset), grown.Base(net), time.process_time(), []
    kinds = sorted({n.split("/")[0] for n in memory if only is None or n in only})
    r = rng("openness", name, seed)
    for f in [kinds[i] for i in r.permutation(len(kinds))[:most]]:
        rest = {n: K for n, K in memory.items() if n.split("/")[0] != f}
        for a in r.permutation(np.where(D["family"] == f)[0])[:per]:
            spec, O = runs(D, a)
            late, T = O[max(ks):], max(o["T"] for o in O)
            y0, U = np.array([o["y"][0] for o in late]), np.stack([np.concatenate([o["U"], np.zeros((T - o["T"], spec["M"]))]) for o in late])
            size = np.sqrt(np.mean([((o["y"] - o["y"][:1]) ** 2).mean(0) for o in late], 0)) + 2 * late[0]["noise"] + 1e-9
            for k in ks:
                B, e = Belief(rest, base, [shorter(o, round(T * 2 / 3)) for o in O[:k]], spec), []
                for g in grid:
                    P = B.weigh(g).predict(y0, U, T)
                    e.append(float(np.log(np.mean([np.minimum(((np.nan_to_num(p[: o["T"] + 1], nan=1e6).clip(-1e6, 1e6) - o["y"]) / size) ** 2, 9).mean() for p, o in zip(P, late)]) + 0.01)))
                L_.append({"kind": f, "k": k, "loss": e})
    m = np.mean([q["loss"] for q in L_], 0)
    best = int(np.argmin(m))
    pickle.dump({"open": grid[best], "loss": m.round(4).tolist(), "grid": list(grid)}, open(art(name), "wb"))
    return {"open": list(grid[best]), "loss": m.round(4).tolist(), "examples": len(L_), "cpu_s": round(time.process_time() - t0, 1)}
