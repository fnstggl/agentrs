"""Living with a memory of mechanisms (``laws``): when to believe that a new world is of a known kind, and how much.

The evidence alone is a bad judge in two cases: a world of a new kind resembles some known kind by accident, and the general belief fits the single steps of the evidence better although it predicts whole courses worse. So the
learner learns, in practice, which of its beliefs to trust for which question. Teacher: its own later experiments in practice worlds. As in ``steady`` the beliefs are formed from experiments cut to two thirds and asked
about whole ones. In every practice world the kind it belongs to is known from 0 (never met), 1, 2, 4, 8, 16 or up to 60 earlier worlds, so that the learner also learns how far a young acquaintance can be trusted.

Beliefs about a world: general (the practised learner), the most probable kind, the same with its rest, the second kind with its rest.
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import torch

from . import grown
from . import labs as L
from . import laws as W
from .ceiling import believe
from .rec import art, rng
from .steady import cut, plain

KS, LEVELS, LATER = (1, 2, 3, 4, 6, 8, 12), (0, 1, 2, 4, 8, 16, 60), 12
BELIEFS = ("general", "kind", "kind and rest", "second kind and rest")
SIGNS = ("is a kind", "has a rest", "is the second", "evidence against general", "the same per number", "evidence against the other kind", "typical for the kind", "error on own runs", "the same against the best", "error on the runs since",
         "the same against general", "runs since", "worlds of the kind", "experiments", "distance from general", "out of range", "noise of the kind")


def school(name, part, parts, levels=LEVELS[1:], dataset="train", **kw):
    """All practice kinds, each learned from its first n worlds for every level."""
    from . import packs
    D, out, t0 = packs.load(dataset), {}, time.process_time()
    for f, N, M in W.sizes(D)[part::parts]:
        for n in levels:
            K, h = W.learn(D, f, first=n, size=(N, M), **kw)
            out[f"{f}/{N}{M}", n] = (K, h["worlds"], typical(K, D, f, (N, M), n, h["roles"]))
    store(name, out)
    return {"spaces": len(out), "cpu_s": round(time.process_time() - t0, 1), "typical": {f"{k[0]}:{k[1]}": round(v[2], 3) for k, v in out.items()}}


def typical(K, D, f, size, n, roles):
    """Mean log probability per measured number in the practice worlds of the kind."""
    E = W.worlds(D, f, n, size)
    A = W.orders(*size)
    with torch.no_grad():
        v = []
        for j in range(len(E["y"])):
            t = [a[roles[j]] for a in A]
            Y, V = W.turn(E["y"][j], E["U"][j], t)
            v.append(float(W.score(K, Y[None], V[None], E["sig"][j][t[0]][None], E["live"][j][None], E["dt"])[0][0] / E["live"][j].sum() / size[0]))
    return float(np.mean(v))


def store(name, spaces):
    pickle.dump({k: {"size": (K.N, K.M, K.R, K.net[0].out_features), "state": K.state_dict(), "worlds": n, "typical": t} for k, (K, n, t) in spaces.items()}, open(art(name), "wb"), 4)


def load(*names):
    """{(kind/size, level): (Kind, worlds, typical)}"""
    out = {}
    for name in names:
        for k, q in pickle.load(open(art(name), "rb")).items():
            K = W.Kind(*q["size"])
            K.load_state_dict(q["state"])
            out[k] = (K, q["worlds"], q["typical"])
    return out


def whole(obs, spec):
    T = max(o["T"] for o in obs)
    return np.array([o["y"][0] for o in obs]), np.stack([np.concatenate([o["U"], np.zeros((T - o["T"], spec["M"]))]) for o in obs]), T


def missed(predict, runs, seen, spec):
    """Log of the typical whole-course error on runs, in units of what happened in the runs seen so far."""
    y0, U, T = whole(runs, spec)
    size = np.mean([((o["y"] - o["y"][:1]) ** 2).mean(0) for o in seen], 0) + 1e-9 + np.asarray(seen[0]["noise"]) ** 2
    e = [np.sqrt(np.minimum(((np.nan_to_num(p[: o["T"] + 1], nan=1e6).clip(-1e6, 1e6) - o["y"]) ** 2).mean(0) / size, 9.0).mean()) for o, p in zip(runs, predict(y0, U, T))]
    return float(np.mean(np.log(np.array(e) + 0.02)))


class World:
    """One world under investigation: general beliefs and fits of kinds, each computed once."""

    def __init__(self, spec, obs, net, base):
        self.spec, self.obs, self.net, self.base = spec, obs, net, base
        self.o = [dict(plain(x), sigma=x["sigma"]) for x in obs]
        self.g, self.f, self.ev = {}, {}, {}

    def general(self, k):
        if k not in self.g:
            s, b = believe(self.net, "base", self.spec, self.obs[:k])
            self.g[k] = lambda y0, U, T, s=s, b=b: np.nan_to_num(s.predict(b, y0, U, T), nan=1e6).clip(-1e6, 1e6)
            self.ev[k] = W.general(self.base, self.o[:k], self.spec)
        return self.g[k], self.ev[k]

    def kind(self, key, K, k):
        if (key, k) not in self.f:
            s, b = W.fit(K, self.o[:k], self.spec)
            self.f[key, k] = (s, b[0])
        return self.f[key, k]

    def law(self, key, K, k, rest):
        s, b = self.kind(key, K, k)
        r = W.Rest(K, b, self.o[:k], self.spec) if rest else None
        return lambda y0, U, T: np.nan_to_num(W.predict(K, b, self.spec, y0, U, T, r), nan=1e6).clip(-1e6, 1e6)


def usual(K, _, b, spec, asks):
    """Control: the kind without the numbers of this world (is the new world investigated at all?)."""
    return np.nan_to_num(W.predict(K, (b[0], b[1], torch.zeros_like(b[2]), b[3]), spec, *asks), nan=1e6).clip(-1e6, 1e6)


def beliefs(w, spaces, k, before, asks):
    """spaces {name: (Kind, worlds, typical)}. -> answers [4,questions,T+1,N], signs [4,questions,signs], names of the kinds"""
    g, eg = w.general(k)
    fits = sorted(((w.kind((n, s[1]), s[0], k)[0], n) for n, s in spaces.items() if (s[0].N, s[0].M) == (w.spec["N"], w.spec["M"])), reverse=True)[:2]
    size = sum(o["T"] for o in w.o[:k]) * w.spec["N"]
    y = np.concatenate([o["y"] for o in w.o[:k]])
    lo, hi, scale = y.min(0), y.max(0), np.sqrt(np.mean([((o["y"] - o["y"][:1]) ** 2).mean(0) for o in w.o[:k]], 0)) + 1e-9 + w.o[0]["noise"]
    P, S = [g(*asks)], []
    lg = lambda x: np.sign(x) * np.log1p(abs(x)) / 3
    own, since = [missed(g, w.o[:k], w.o[:k], w.spec)], [missed(w.general(before)[0], w.o[before:k], w.o[:k], w.spec) if before else 0.0]
    rows = [[0, 0, 0, 0.0, 0.0, 0.0, 0.0, None, None, None, None, None, 0.0, np.log(k), None, None, 0.0]]
    for i, (e, n) in enumerate(fits):
        K, m, usual = spaces[n]
        other = fits[1 - i][0] if len(fits) > 1 else eg - 50.0
        for rest in ((False, True) if i == 0 else (True,)):
            f = w.law((n, m), K, k, rest)
            P.append(f(*asks)), own.append(missed(f, w.o[:k], w.o[:k], w.spec)), since.append(missed(w.law((n, m), K, before, rest), w.o[before:k], w.o[:k], w.spec) if before else 0.0)
            rows.append([1, rest, i, lg(e - eg), np.clip((e - eg) / size, -3, 3), lg(e - other), np.clip(e / size - usual, -5, 5), None, None, None, None, None, np.log1p(m), np.log(k), None, None, float(K.logs.mean())])
    P = np.stack(P)
    d = np.log(np.sqrt(np.minimum(((P - P[:1]) ** 2).mean(2) / scale ** 2, 9.0).mean(2)) + 0.02)
    out = np.log(np.minimum(np.maximum(np.maximum(P - hi, lo - P), 0).max(2) / scale, 10.0).mean(2) + 0.02)
    for b, r in enumerate(rows):
        r[7:12] = [own[b], own[b] - min(own), since[b], since[b] - since[0], float(bool(before))]
        S.append(np.stack([np.array([*r[:14], d[b, q], out[b, q], r[16]]) for q in range(P.shape[1])]))
    return P, np.stack(S).astype(np.float32), [n for _, n in fits]


def variants(spaces, own):
    """{level: memory}: all other kinds as well known as possible, the own one known from so many worlds."""
    full = {n: v for (n, l), v in spaces.items() if l == max(LEVELS) and n.split("/")[0] != own}
    return {l: {**full, **{n: v for (n, q), v in spaces.items() if q == l and n.split("/")[0] == own}} for l in LEVELS}


def harvest(families, net, memory, name, n=3, first=9000, ks=KS):
    """Practice for the trust. memory: names of the files made by ``school``."""
    spaces, base, out, t0 = load(*memory), grown.Base(net), [], time.process_time()
    with grown.inside("after"):
        for f in families:
            for i in L.usable("train", f, n, first=first, limit=400)[0]:
                w, _, _ = L.cached("train", f, i)
                lab, r = L.Lab(w, 1e9), rng("recall", 0, *w.key)
                obs = [lab.run(L.sample_action(lab.spec, r)) for _ in range(max(ks) + LATER)]
                later = [plain(o) for o in obs[max(ks):]]
                asks = whole(later, lab.spec)
                T, on = asks[2], np.arange(asks[2] + 1)[None] <= np.array([o["T"] for o in later])[:, None]
                Y = np.stack([np.concatenate([o["y"], np.repeat(o["y"][-1:], T - o["T"], 0)]) for o in later])
                size = np.sqrt(((Y - Y[:, :1]) ** 2).mean((0, 1))) + 2 * later[0]["noise"] + 1e-9
                x = World(lab.spec, [cut(o, round(T * 2 / 3)) for o in obs[: max(ks)]], net, base)
                for level, mem in variants(spaces, f).items():
                    for q, k in enumerate(ks):
                        P, S, names = beliefs(x, mem, k, ks[q - 1] if q else 0, asks)
                        P = np.where(on[None, :, :, None], P, Y[None])
                        out.append({"family": f, "world": i, "k": k, "level": level, "names": names, "P": (P / size).clip(-1e3, 1e3).astype(np.float32), "Y": (Y / size).astype(np.float32), "S": S})
    pickle.dump(out, open(art(name), "wb"), 4)
    return {"examples": len(out), "worlds": len({(o["family"], o["world"]) for o in out}), "cpu_s": round(time.process_time() - t0, 1)}


def fit(parts, name, seed=0, exchanged=False, width=16, rate=3e-3, epochs=30, l2=1e-3):
    """Trust = small network over the signs, softmax over the beliefs, for every question. A fifth of the kinds is left out to choose the round."""
    from torch import nn
    D, r = [o for p in parts for o in pickle.load(open(art(p), "rb"))], np.random.default_rng(seed)
    if exchanged:                                                                            # real signs, but of another belief
        for o in D:
            o["S"] = np.stack([o["S"][r.permutation(len(o["S"])), q] for q in range(o["S"].shape[1])], 1)
    fam = sorted({o["family"] for o in D})
    test = set(np.array(fam)[np.random.default_rng(100 + seed).permutation(len(fam))[: max(1, len(fam) // 5)]].tolist())
    A = np.concatenate([o["S"].reshape(-1, len(SIGNS)) for o in D if o["family"] not in test])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    torch.manual_seed(seed)
    g = nn.Sequential(nn.Linear(len(SIGNS), width), nn.Tanh(), nn.Linear(width, 1))
    opt = torch.optim.AdamW(g.parameters(), rate, weight_decay=l2)
    X = [(torch.tensor((o["S"] - mu) / sd), torch.tensor(o["P"]), torch.tensor(o["Y"])) for o in D]

    def loss(i):
        s, P, Y = X[i]
        e = ((torch.einsum("cq,cqtn->qtn", torch.softmax(g(s)[..., 0], 0), P) - Y) ** 2).mean((1, 2))
        return torch.log(torch.minimum(e, torch.tensor(9.0)).mean() + 0.01)
    tr, te, log, best = [i for i, o in enumerate(D) if o["family"] not in test], [i for i, o in enumerate(D) if o["family"] in test], [], (np.inf, None)
    for _ in range(epochs):
        q = r.permutation(tr)
        for z in range(0, len(q), 32):
            opt.zero_grad()
            torch.stack([loss(i) for i in q[z:z + 32]]).mean().backward()
            nn.utils.clip_grad_norm_(g.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            v = float(torch.stack([loss(i) for i in te]).mean())
        log.append(round(v, 4))
        if v < best[0]:
            best = (v, [p.detach().numpy().copy() for p in g.parameters()])
    pickle.dump({"mu": mu, "sd": sd, "w": best[1]}, open(art(name), "wb"))
    lg = lambda f, l: float(np.mean([np.log(np.minimum(((f(D[i]) - D[i]["Y"]) ** 2).mean((1, 2)), 9.0).mean() + 0.01) for i in te if D[i]["level"] == l]))
    from .steady import Trust
    T = Trust(name)
    return {"log": log, "left out": sorted(test), "by level": {l: {"general": round(lg(lambda o: o["P"][0], l), 3), "kind": round(lg(lambda o: o["P"][min(1, len(o["P"]) - 1)], l), 3), "trust": round(lg(lambda o: np.einsum("cq,cqtn->qtn", T(o["S"]), o["P"]), l), 3)} for l in LEVELS}}


def tune(tag, family, dataset, worlds, net="E4.kernel.s0", steps=300, lr=5e-4, seed=0):
    """Rival: the practised learner itself goes on practising, on the same earlier worlds of this one kind (it is told which they are)."""
    from . import newkinds, nets                                                             # noqa: F401
    return nets.fit(tag, dataset=dataset, init=net, families=[family], worlds=worlds, steps=steps, lr=lr, seed=seed, every=steps, valid="dev")


def exam(family, split, net, memory, trusts, first, n=2, ks=KS, levels=(0, 60), tuned=None):
    """New laws of a kind that is known from 0, ... worlds. Worlds and random experiments of ``steady.exam``. memory: files of the other kinds and of this one. tuned: {level: network that went on practising on the same worlds}."""
    from . import newkinds                                                                   # noqa: F401
    from .steady import Trust
    spaces, base, T, rows = load(*memory), grown.Base(net), {a: Trust(t) for a, t in trusts.items()}, []
    with grown.inside("after"):
        for i in L.usable(split, family, n, first=first, limit=400)[0]:
            w, j, _ = L.cached(split, family, i)
            lab, r = L.Lab(w, 1e9), rng("steady exam", 0, *w.key)
            v, x, score = World(lab.spec, [lab.run(L.sample_action(lab.spec, r)) for _ in range(max(ks))], net, base), {}, lambda Y: round(float(np.log(np.mean(j.errors(Y) ** 2) + 0.01)), 4)
            V, rival = variants(spaces, family), {l: World(lab.spec, v.obs, t, None) for l, t in (tuned or {}).items()}
            for l in levels:
                for q, k in enumerate(ks):
                    P, S, names = beliefs(v, V[l], k, ks[q - 1] if q else 0, (j.y0, j.U, w.T_long))
                    a = {"general": P[0], "kind": P[min(1, len(P) - 1)], **{t: np.einsum("cq,cqtn->qtn", f(S), P) for t, f in T.items()}}
                    own = [n_ for n_ in V[l] if n_ == f"{family}/{w.N}{w.M}"]
                    if own:
                        K, m, _ = V[l][own[0]]
                        a["right kind and rest"] = v.law((own[0], m), K, k, True)(j.y0, j.U, w.T_long)
                        a["usual law of the kind"] = usual(K, *v.kind((own[0], m), K, k), lab.spec, (j.y0, j.U, w.T_long))
                    if l in rival:
                        s, b = believe(rival[l].net, "base", lab.spec, v.obs[:k])
                        a["network, went on practising"] = np.nan_to_num(s.predict(b, j.y0, j.U, w.T_long), nan=1e6).clip(-1e6, 1e6)
                    for b, p in a.items():
                        x.setdefault(f"{l}|{b}", []).append(score(p))
                    x.setdefault(f"{l}|recognised", []).append(names[0] if names else None)
            rows.append({"family": family, "world": i, "x": x})
    return {"family": family, "ks": list(ks), "levels": list(levels), "rows": rows}
