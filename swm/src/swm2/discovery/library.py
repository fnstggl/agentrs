"""A library of specialised activations. The gradient diagnosis (F15) says that one step of practice helps one kind of world and hardly any other. So the kinds get activations of their own, grown
from one shared start, and in a new world its own runs decide which of them speaks: the member that best predicts runs it has not used.

Nothing about the world is told to the learner. With no member that fits, the shared start (always a member) speaks."""
from __future__ import annotations

import numpy as np
import torch

from . import neural as N


class Library:
    """Same calls as ``neural.Learner`` for measuring (adapt, loss, future, rollout). ``members``: learners of one shape; the first is the shared start."""

    def __init__(self, members, names, domains=None, folds=3, lead=0.0):
        """``domains``: "kin" or "lvl", the kind of measurement a member has practised with (visible in every world), None for both.
        ``lead``: by how much (log error on left-out runs) a specialist must beat the shared start."""
        self.members, self.names, self.folds, self.lead = members, names, folds, lead
        self.domains = domains or [None] * len(members)
        self.cfg, self.fast, self.kind, self.pick = members[0].cfg, members[0].fast, "library", None

    def able(self, runs):
        """Members that can read this kind of measurement."""
        d = "kin" if runs["y"].shape[3] == 2 else "lvl"
        return [j for j, x in enumerate(self.domains) if x in (None, d)]

    def counted(self, runs, dt, ks):
        """[len(ks), W, K]: how much every run still counts after k runs, decided by the shared start (always 1 for a learner without revision)."""
        W, K = runs["y"].shape[:2]
        a = (torch.arange(K) < torch.tensor(ks)[:, None]).to(torch.get_default_dtype())[:, None].repeat(1, W, 1)
        m = self.members[0]
        if m.kind in ("revise", "whole"):
            for i, k in enumerate(ks):
                if k:
                    m.adapt({q: v[:, :k] for q, v in runs.items()}, dt, [k])
                    a[i, :, :k] = m.fast.counted
        return a

    @torch.no_grad()
    def evidence(self, runs, dt, ks):
        """[len(ks), W, members]: mean log unexplained share of runs left out, from the first k runs only. After one run: how well the member's expectation before any run foresaw it."""
        W, K = runs["y"].shape[:2]
        out = torch.full((len(ks), W, len(self.members)), float("inf"))
        count = self.counted(runs, dt, ks)
        for j in self.able(runs):
            m, out[:, :, j] = self.members[j], 0.0
            q = m.statistics(runs, dt)
            for i, k in enumerate(ks):
                if k == 0:
                    continue
                e = []
                for f in range(min(self.folds, k)):
                    a, b = count[i].clone(), torch.zeros(W, K)
                    b[:, f:k:self.folds] = a[:, f:k:self.folds]
                    a[:, f:k:self.folds] = 0
                    has = b.sum(1) > 1e-3
                    e.append(torch.where(has, torch.log(m.missed(q, m.settle(q, a), b) + 1e-3), torch.zeros(W)))
                out[i, :, j] = torch.stack(e).mean(0)
        return out

    # A table of a library has one block of coefficients per member, and only the block of the member that speaks is filled. So whoever carries tables around need not know about members.
    def wide(self, c, j):
        """Coefficients [..., B] of member j -> table [..., members * B]."""
        B = c.shape[-1]
        t = torch.zeros(c.shape[:-1] + (B * len(self.members),), dtype=c.dtype)
        t[..., j * B:(j + 1) * B] = c
        return t

    def speaks(self, t):
        """Member of every table [L, ...]; an empty table belongs to the shared start."""
        return t.reshape(len(t), -1, len(self.members), self.cfg["B"]).abs().sum((1, 3)).argmax(1)

    def before(self, N_, S, ty):
        return self.wide(self.members[0].before(N_, S, ty), 0)

    @torch.no_grad()
    def adapt(self, runs, dt, k_eval=None, iters=None):
        K, M, B = runs["y"].shape[1], len(self.members), self.cfg["B"]
        ks = list(range(K + 1)) if k_eval is None else sorted({0, *k_eval})
        e = self.evidence(runs, dt, ks)
        e[:, :, 0] -= self.lead
        pick = e.argmin(-1)                                                    # [len(ks), W]
        b = {j: self.members[j].adapt(runs, dt, ks) for j in pick.unique().tolist()}
        out = [None] * (K + 1)
        for i, k in enumerate(ks):
            c0, s, live = next(iter(b.values()))[k]
            c, s = torch.zeros(c0.shape[:-1] + (M * B,)), s.clone()
            for j in pick[i].unique().tolist():
                w = torch.nonzero(pick[i] == j)[:, 0]
                c[w, ..., j * B:(j + 1) * B] = b[j][k][0][w]
                s[w] = b[j][k][1][w]
            out[k] = N.Belief((c, s, live))
        self.pick = pick
        return out

    def _each(self, t):
        w = self.speaks(t)
        B = self.cfg["B"]
        for j in w.unique().tolist():
            i = torch.nonzero(w == j)[:, 0]
            yield self.members[j], i, t[i][..., j * B:(j + 1) * B]

    @torch.no_grad()
    def rollout(self, coef, c, T, dt, bound=12.0):
        L, out = len(coef), [None, None]
        for m, i, t in self._each(coef):
            z = m.rollout(t, {k: (v[i] if torch.is_tensor(v) and len(v) == L else v) for k, v in c.items()}, T, dt[i] if torch.is_tensor(dt) and dt.dim() else dt, bound)
            for a in (0, 1):
                if z[a] is not None:
                    if out[a] is None:
                        out[a] = np.zeros(z[a].shape[:-1] + (L,))
                    out[a][..., i.numpy()] = z[a]
        return tuple(out)

    @torch.no_grad()
    def loss(self, bt, *a, **kw):
        """Only the learning curve [W,K+1]; a library is not trained as a whole."""
        K, W = bt["runs"]["y"].shape[1], bt["dt"].shape[0]
        e = self.evidence(bt["runs"], bt["dt"], list(range(K + 1)))
        e[:, :, 0] -= self.lead
        self.pick = e.argmin(-1)
        used = set(self.pick.unique().tolist())
        c = torch.stack([m.loss(bt)[1] if j in used else torch.zeros(W, K + 1) for j, m in enumerate(self.members)])       # [members, W, K+1]
        return None, c[self.pick.T, torch.arange(W)[:, None], torch.arange(K + 1)[None]]

    @torch.no_grad()
    def future(self, bt, beliefs, ks, H=None, which=None):
        W = bt["dt"].shape[0]
        out = torch.zeros(W, len(ks))
        cut = lambda v, i: {k: cut(x, i) for k, x in v.items()} if isinstance(v, dict) else (v[i] if torch.is_tensor(v) and v.dim() and len(v) == W else v)
        for n, (k, (c, s, live)) in enumerate(zip(ks, beliefs)):
            for m, i, t in self._each(c):
                out[i, n] = m.future(cut(bt, i), [(t, s[i], live[i])], [k], H, which)[:, 0]
        return out

    def speaker(self, runs, dt):
        """The member that speaks for one world, as a learner of its own."""
        K = runs["y"].shape[1]
        e = self.evidence({k: runs[k] for k in N.ARR}, dt, [K])[0, 0]
        e[0] -= self.lead
        return self.members[int(e.argmin())]


def pack(start, tags, domains, revision=None, lead=0.0):
    """Checkpoint of a library: the shared start and its specialists. ``revision``: a checkpoint whose learned revision of old evidence every member gets (kind ``whole``)."""
    from .neural_eval import ckpt
    recs = [ckpt(t)["model"] for t in (start, *tags)]
    if revision:
        z = ckpt(revision)["model"]
        recs = [{"cfg": dict(r["cfg"], kind="whole"), "state": {**z["state"], **r["state"]}} for r in recs]
    return {"cfg": recs[0]["cfg"], "library": recs, "names": [start, *tags], "domains": [None, *domains], "lead": lead}


def unpack(rec):
    return Library([N.load(r) for r in rec["library"]], rec["names"], rec["domains"], lead=rec["lead"])


def study(tag, start, tags, domains=None, dataset="dev", lead=0.0, revision=None):
    """Assembles the library, stores it as checkpoint ``tag`` and measures it like any other learner."""
    import os
    import pickle
    from . import records as R
    from .neural_eval import data
    torch.set_num_threads(1)
    rec = pack(start, tags, domains or [None] * len(tags), revision, lead)
    pickle.dump({"model": rec, "tag": tag}, open(os.path.join(R.ART, f"N_{tag}.pkl"), "wb"))
    L, G, picks = unpack(rec), data(dataset), []
    f, c = N.curves(L, G)
    fut = N.futures(L, G)[1]
    for g in G.values():                                                       # which member spoke after 1, 3, 6, 10 runs, in stored order
        for i in range(0, len(g["n"]), 20):
            b = N.batch(g, np.arange(i, min(i + 20, len(g["n"]))))
            picks += L.evidence(b["runs"], b["dt"], [1, 3, 6, 10]).argmin(-1).T.tolist()
    return {"tag": tag, "kind": "library", "cfg": L.cfg, "start": start, "members": list(tags), "valid": dataset, "order": "stored", "family": f.tolist(), "curve": np.round(c, 5).tolist(), "futures_after": [1, 3, 6, 10],
            "futures": np.round(fut, 5).tolist(), "picks": picks, "names": L.names, "parameters": sum(p.numel() for m in L.members for p in m.parameters())}


# ---- which worlds belong together? Found by the learner from its own beliefs, never from the name of the law -----------------------------------------------
@torch.no_grad()
def signature(m, g, bs=40):
    """Per world: which activations of which kind of relation carry the explanation the learner gives after all runs, as square roots of shares [world, types * activations]."""
    out = []
    for i in range(0, len(g["n"]), bs):
        b = N.batch(g, np.arange(i, min(i + bs, len(g["n"]))))
        W, K = b["runs"]["y"].shape[:2]
        q = m.statistics(b["runs"], b["dt"])
        reg = b["after"]                                                       # worlds whose law changes: the runs after the change (the learner's own revision finds them, here simply the last three runs)
        a = torch.ones(W, K)
        c = m.settle(q, a)
        S, B = c.shape[2:]
        d = torch.diagonal(q["G"].sum(1), dim1=-2, dim2=-1).view(W, -1, S, B)
        e = (c * c * d).sum(1)                                                 # [W,S,B] energy of every activation in every slot
        ty = q["ty"]
        t = torch.zeros(W, int(ty.max()) + 1, B)
        for n in range(ty.shape[0]):
            t.index_add_(1, ty[n], (c[:, n] ** 2 * d[:, n]))
        t = t.reshape(W, -1)
        out.append(torch.sqrt(t / (t.sum(1, keepdim=True) + 1e-9)))
    return torch.cat(out).numpy()


def group(x, k, r, tries=12):
    """k-means with several starts."""
    best = (np.inf, None, None)
    for _ in range(tries):
        c = x[r.integers(len(x))][None]
        while len(c) < k:                                                      # starts far from each other
            d = ((x[:, None] - c[None]) ** 2).sum(-1).min(1)
            c = np.concatenate([c, x[r.choice(len(x), p=d / d.sum())][None]])
        for _ in range(60):
            a = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            n = np.stack([x[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
            if np.allclose(n, c):
                break
            c = n
        s = ((x - c[a]) ** 2).sum()
        if s < best[0]:
            best = (s, a, c)
    return best


def kinds(start, k=6, dataset="train", seed=0):
    """First sorting of the practice worlds, from the beliefs of the shared start. ``law_of_each_kind`` is looked up afterwards, for the reader."""
    from .neural_eval import ckpt, data
    torch.set_num_threads(1)
    m, G, at, table = N.load(ckpt(start)["model"]), data(dataset), {}, {}
    for d, first in (("kin", 0), ("lvl", k)):
        ks = [q for q, g in G.items() if g["kind"] == d]
        x = [signature(m, G[q]) for q in ks]
        a = group(np.concatenate(x), k, np.random.default_rng([seed, 9]))[1] + first
        for q, v in zip(ks, np.split(a, np.cumsum([len(z) for z in x])[:-1])):
            at[str(q)] = v.tolist()
    return {"start": start, "k": k, "dataset": dataset, "member": at, "domains": ["kin"] * k + ["lvl"] * k, "law_of_each_kind": _laws(G, at)}


def _laws(G, at):
    t = {}
    for q, g in G.items():
        if str(q) in at:
            for f, j in zip(g["family"], at[str(q)]):
                t.setdefault(str(j), {}).setdefault(str(f), 0)
                t[str(j)][str(f)] += 1
    return t


@torch.no_grad()
def again(start, tags, domains, dataset="train", bs=40):
    """Second sorting: every practice world goes to the specialist that best foresees runs it has not used."""
    from .neural_eval import ckpt, data
    torch.set_num_threads(1)
    L, G, at, gap = Library([N.load(ckpt(t)["model"]) for t in (start, *tags)], [start, *tags], [None, *domains]), data(dataset), {}, []
    for q, g in G.items():
        out = []
        for i in range(0, len(g["n"]), bs):
            b = N.batch(g, np.arange(i, min(i + bs, len(g["n"]))))
            e = L.evidence(b["runs"], b["dt"], [b["runs"]["y"].shape[1]])[0]
            out += (e[:, 1:].argmin(-1)).tolist()
            gap += (e[:, 0] - e[:, 1:].min(-1)[0]).tolist()
        at[str(q)] = out
    return {"start": start, "dataset": dataset, "member": at, "domains": list(domains), "law_of_each_kind": _laws(G, at), "gain_of_the_best_specialist": float(np.mean(gap))}
