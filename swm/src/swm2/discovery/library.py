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
            m.fast.trace = []
            try:
                m.adapt(runs, dt, [k for k in ks if k])
                for k, z in zip([k for k in ks if k], m.fast.trace):
                    a[ks.index(k), :, :k] = z
            finally:
                m.fast.trace = None
        return a

    @torch.no_grad()
    def evidence(self, runs, dt, ks):
        """[len(ks), W, members]: mean log unexplained share of runs left out, from the first k runs only. After one run: how well the member's expectation before any run foresaw it."""
        W, K = runs["y"].shape[:2]
        out = torch.full((len(ks), W, len(self.members)), float("inf"))
        if len(self.able(runs)) == 1:                                          # nobody to choose from
            return out.index_fill(2, torch.tensor(self.able(runs)), 0.0)
        count, use, ask, at = self.counted(runs, dt, ks), [], [], []
        for i, k in enumerate(ks):
            for f in range(min(self.folds, k)):
                b = torch.zeros(W, K)
                b[:, f:k:self.folds] = count[i][:, f:k:self.folds]
                use.append(count[i] - b)
                ask.append(b)
                at.append(i)
        if not at:
            return out.index_fill(2, torch.tensor(self.able(runs)), 0.0)
        use, ask, at = torch.stack(use), torch.stack(ask), torch.tensor(at)
        share = torch.zeros(len(ks)).index_add(0, at, torch.ones(len(at))).clamp(min=1)
        for j in self.able(runs):
            m = self.members[j]
            q = m.statistics(runs, dt)
            e = torch.log(m.missed_many(q, m.settle_many(q, use), ask) + 1e-3)
            e = torch.where(ask.sum(2) > 1e-3, e, torch.zeros_like(e))
            out[:, :, j] = torch.zeros(len(ks), W).index_add(0, at, e) / share[:, None]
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


# ---- a kind of world the learner has never met ------------------------------------------------------------------------------------------------------------
def _practice(law, n, split, salt):
    from . import episodes as EP
    out, i = [], 0
    while len(out) < n and i < 3 * n:
        r = EP.episode((split, law, i, salt, 0), 10, 4)[0]
        i += 1
        if r is not None:
            out.append(r)
    return EP.groups(out)


def _some(G, keep):
    out = {}
    for k, g in G.items():
        ix = np.flatnonzero(keep(g))
        if len(ix):
            out[k] = {a: (v[ix] if isinstance(v, np.ndarray) else ([v[i] for i in ix] if isinstance(v, list) and len(v) == len(g["n"]) else v)) for a, v in g.items()}
    return out


class _Mixed:
    """Half of the practice goes to the new law, the other half is spread evenly over the old ones (rehearsal from stored worlds)."""

    def __init__(self, new, old):
        self.fams = [new, *old]

    def shares(self, t):
        return [0.5] + [0.5 / (len(self.fams) - 1)] * (len(self.fams) - 1)

    def told(self, *_):
        pass


def _measure(L, G, futures=False):
    f, c = N.curves(L, G)
    z = {"family": f.tolist(), "curve": np.round(c, 5).tolist()}
    if futures:
        z["futures"] = np.round(N.futures(L, G)[1], 5).tolist()
    return z


def _nth(G, every):
    """Every ``every``-th stored world."""
    count = [0]

    def keep(g):
        i = np.arange(count[0], count[0] + len(g["n"]))
        count[0] += len(g["n"])
        return i % every == 0
    return _some(G, keep)


def new_kind(tag, law, n, dataset, known, steps=200, source="start", seed=0, split="dev4", salt="practice", lr=1.5e-3, every=5, other=None, brief=False):
    """The learner meets ``n`` practice worlds of an unfamiliar law and adds one member for them. ``source``: "start" = the new member begins as the shared start (all earlier experience), "scratch" = from
    random weights with the same practice, "rehearse" = no member: the shared learner itself goes on, half on the new worlds and half on all stored old ones, with twice the steps (as much new practice as
    the member gets; read "alone"). ``other``: an unrelated unfamiliar law of the same kind of measurement, on whose worlds this member should not help (negative control). ``brief``: measure only the library with the member on the new law. Measured on other worlds of this law, and on every ``every``-th familiar world (forgetting): the library before, with the new member (evidence chooses),
    and the new member alone, which is what a learner without a library would have become."""
    from .neural_eval import ckpt, data
    torch.set_num_threads(1)
    lib = ckpt(tag)["model"]
    first = lib["library"][0]
    m = N.Learner(**dict(first["cfg"], kind="law", seed=seed + 40))
    if source != "scratch":
        N.adopt(m, first)
    P = _practice(law, n, split, salt)
    dom = next(iter(P.values()))["kind"]
    if source == "rehearse":
        old = data("train")
        N.train(m, {**{("new", k): g for k, g in P.items()}, **old}, 2 * steps, lr=lr, seed=seed, warmup=30, horizon=25, rel=0.5, plan=_Mixed(law, sorted({f for g in old.values() for f in g["family"]})))
    else:
        N.train(m, P, steps, lr=lr, seed=seed, warmup=30, horizon=25, rel=0.5)
    rec = {"cfg": dict(m.cfg, kind=first["cfg"]["kind"]), "state": {**first["state"], **N.save(m)["state"]}}
    more = dict(lib, library=[*lib["library"], rec], names=[*lib["names"], f"new:{law}"], domains=[*lib["domains"], dom])
    T = _some(data(dataset), lambda g: g["family"] == law)
    F = _nth(data(known), every)
    O = _some(data(dataset), lambda g: g["family"] == other) if other else {}
    out = {"tag": tag, "law": law, "n": n, "steps": steps, "source": source, "other": other, "dataset": dataset, "practice_worlds": int(sum(len(g["n"]) for g in P.values()))}
    for name, r in (("before", lib), ("with", more), ("alone", rec)):
        if (source == "rehearse" and name == "with") or (brief and name != "with"):
            continue
        L = N.load(r)
        for q, G in (("new", T), ("known", F), ("other", O)):
            if G and not (q == "other" and name == "alone") and not (brief and q != "new"):
                out[f"{name}.{q}"] = _measure(L, G, q == "new")
                if name == "with":
                    last = [L.evidence(b["runs"], b["dt"], [3, 10]).argmin(-1).T.tolist() for g in G.values() for i in range(0, len(g["n"]), 20) for b in [N.batch(g, np.arange(i, min(i + 20, len(g["n"]))))]]
                    out[f"{name}.{q}"]["new_member_speaks_after_3_and_10_runs"] = np.mean([[a == len(L.members) - 1 for a in x] for b in last for x in b], 0).round(3).tolist()
    return out


def stream(tag, laws, dataset, known, each=32, old=12, k=3, rounds=2, steps=100, seed=0, split="dev4", salt="practice", lr=1.5e-3, every=5):
    """Unlabelled worlds arrive, half of them of unfamiliar laws. Nobody says which belong together or which are new. The learner sorts them by how the shared start explains them (``signature``), lets one
    member per group practise from the shared start, sorts again by left-out error among the shared start and the new members, and practises again. Worlds best explained by the shared start teach nobody."""
    from . import worlds as W
    from .neural_eval import ckpt, data
    torch.set_num_threads(1)
    lib, r = ckpt(tag)["model"], np.random.default_rng([seed, 33])
    first = lib["library"][0]
    parts = [_practice(f, each, split, salt) for f in laws] + [_practice(f, old, split, salt) for f in W.TRAIN_FAMILIES]
    G = {(i, *(k_ if isinstance(k_, tuple) else (k_,))): g for i, p in enumerate(parts) for k_, g in p.items()}
    start, members, doms, table = N.load(first), [], [], []
    at = {}
    for d in ("kin", "lvl"):
        ks = [q for q, g in G.items() if g["kind"] == d]
        x = [signature(start, G[q]) for q in ks]
        a = group(np.concatenate(x), k, r)[1] + len(members)
        for q, v in zip(ks, np.split(a, np.cumsum([len(z) for z in x])[:-1])):
            at[q] = v
        for j in range(k):
            m = N.Learner(**dict(first["cfg"], kind="law", seed=seed + 40 + len(members)))
            N.adopt(m, first)
            members.append(m)
            doms.append(d)

    def laws_of():
        t = {}
        for q, v in at.items():
            for f, j in zip(G[q]["family"], v):
                t.setdefault(str(int(j)), {}).setdefault(str(f), 0)
                t[str(int(j))][str(f)] += 1
        return t
    full = lambda m: {"cfg": dict(m.cfg, kind=first["cfg"]["kind"]), "state": {**first["state"], **N.save(m)["state"]}}
    for t in range(rounds):
        table.append(laws_of())
        for j, m in enumerate(members):
            mine = {q: np.flatnonzero(v == j) for q, v in at.items() if (v == j).any()}
            if sum(len(v) for v in mine.values()) >= 8:
                N.train(m, {q: G[q] for q in mine}, steps, lr=lr, seed=seed + 10 * t + j, warmup=20, horizon=25, rel=0.5, worlds=mine)
        L = Library([start, *[N.load(full(m)) for m in members]], [tag, *map(str, range(len(members)))], [None, *doms])
        for q, g in G.items():
            z = []
            for i in range(0, len(g["n"]), 20):
                b = N.batch(g, np.arange(i, min(i + 20, len(g["n"]))))
                z += L.evidence(b["runs"], b["dt"], [b["runs"]["y"].shape[1]])[0].argmin(-1).tolist()
            at[q] = np.array(z) - 1                                            # -1: the shared start explains it best
    table.append(laws_of())
    more = dict(lib, library=[*lib["library"], *map(full, members)], names=[*lib["names"], *(f"stream{j}" for j in range(len(members)))], domains=[*lib["domains"], *doms])
    T, F = _some(data(dataset), lambda g: np.isin(g["family"], laws)), _nth(data(known), every)
    out = {"tag": tag, "laws": list(laws), "steps": steps, "rounds": rounds, "members": len(members), "dataset": dataset, "law_of_each_kind": table}
    for name, rec in (("before", lib), ("with", more)):
        L = N.load(rec)
        for q, g in (("new", T), ("known", F)):
            out[f"{name}.{q}"] = _measure(L, g, q == "new")
    return out


def bank(name, laws, each, split="dev4", salt="newkind"):
    """Test worlds of unfamiliar laws for development (the final ones come from ``confirm.build``)."""
    import os
    import pickle
    from . import episodes as EP
    from . import records as R
    r = [x for f in laws for i in range(each) if (x := EP.episode((split, f, i, salt, 0), 10, 4)[0]) is not None]
    pickle.dump(EP.groups(r), open(os.path.join(R.ART, f"ep_{name}.pkl"), "wb"), protocol=5)
    return {"dataset": name, "worlds": len(r)}


def new_claim(prefix, a, b, on="new"):
    """Per world, positive = a better than b. a, b: (n, source, "before" | "with" | "alone")."""
    from . import records as R
    s = lambda c: np.log(np.asarray(c)[:, 1:] + 0.01).mean(1)
    rec = {(v["result"]["law"], v["result"]["n"], v["result"]["source"]): v["result"] for v in R.load(prefix).values() if "result" in v and "law" in v["result"]}
    d, c = [], []
    for law in sorted({k[0] for k in rec}):
        x, y = (rec.get((law, n, src)) for n, src, _ in (a, b))
        if x and y and f"{a[2]}.{on}" in x:
            u, v = x[f"{a[2]}.{on}"], y[f"{b[2]}.{on}"]
            d += (s(v["curve"]) - s(u["curve"])).tolist()
            c += [law] * len(u["family"]) if on in ("new", "other") else u["family"]
    ds = next(iter(rec.values()))["dataset"]
    return {"difference": np.round(d, 5).tolist(), "cluster": c, "dataset": ds, "a": list(a), "b": list(b), "on": on}


def stream_claim(job, on="new"):
    """Per world: the library after the unlabelled stream against the learner before it."""
    from . import records as R
    r = R.load(job)[job]["result"]
    s = lambda c: np.log(np.asarray(c)[:, 1:] + 0.01).mean(1)
    a, b = r[f"with.{on}"], r[f"before.{on}"]
    return {"difference": np.round(s(b["curve"]) - s(a["curve"]), 5).tolist(), "cluster": b["family"], "dataset": r["dataset"], "on": on}
