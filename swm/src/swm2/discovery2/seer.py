"""Seeing what is missing: a learner that dreams of unexplained errors and learns to recognise which computation would explain them.

Diagnosis (after the confirmation, 2026-12-27): the missing primitive is the largest known limit (a person's program is worth +0.68, the system's own invention +0.24, ``C3``), and ``induce.invent`` proposes blindly: the unexplained error decides
only which finished candidate survives, never what is proposed. It also proposes programs of two inputs only, so kinds that need three (``crossgate``, ``gate3``) were out of reach.

``Scene``   everything one world says about candidates: what the explanation leaves over, on two halves of the runs
``invent``  the same search and the same test as ``induce.invent`` (identical numbers with the same settings, see the test), with a free choice of who proposes, how many inputs, and whether leading candidates may be altered
``dream``   in practice worlds the learner takes a random program of its own, pretends that this is what the world leaves unexplained, adds noise and other leftovers, and notes how a fixed panel of probe programs reacts
``Seer``    a small network: reaction of the panel -> which operation belongs on top of which. Learned from dreams alone; no answer about any world is used
``pair``    controlled replacement: who proposes, number of inputs, amount of search, person's program offered as the only candidate; and the value of the result in the next world
"""
from __future__ import annotations

import contextlib
import itertools
import pickle
import time

import numpy as np

from . import graph as G
from . import induce as I
from . import labs as L
from . import lives as V
from . import scholar as Z
from .rec import art, rng, stable_seed

KIDS = [o for o in I.ALL if o != "gt"] + ["s", "k"]                                          # what may stand at a place that wants a number
PLACES = [("top", 0)] + [(o, j) for o in G.OPS for j, t in enumerate(G.OPS[o][0]) if t == "R"] + [(o, 0) for o in G.MEMORY]
AT, CHILD = {p: i for i, p in enumerate(PLACES)}, {c: i for i, c in enumerate(KIDS)}


class Scene:
    def __init__(self, sch, b):
        self.sch, self.b = sch, b
        h = b.hyps[0]
        self.kind = h["kind"]
        F, r, _, cols = I.residual(sch, b, h, self.kind)
        run = np.repeat(np.arange(len(b.runs)), [q["T"] for q in b.runs])
        A = run % 2 == 0
        self.usable = len(b.runs) >= 2 and A.sum() >= 12 and (~A).sum() >= 12
        self.X = [v[self.kind] for v in b.views]
        self.parts = []
        if not self.usable:
            return
        W = [sch.view(b, i, F, r) for i in range(b.N)]
        for half in (A, ~A):
            Q, R = [], []
            for i in range(b.N):
                Zi, y, one = W[i]
                X = np.concatenate([one[half, None], Zi[half][:, cols[i]]], 1)
                q = np.linalg.qr(X / (np.linalg.norm(X, axis=0) + 1e-9))[0]
                Q.append(q), R.append(y[half] - q @ (q.T @ y[half]))
            self.parts.append((half, Q, R))

    def binds(self, p):
        n, b = G.nslots(p), self.b
        return np.array([q for q in itertools.permutations(range(b.N + b.M), n) if any(c < b.N for c in q) or n == 1])

    def left(self, p, binds, half, i=None):
        """What each bound program adds beyond the present explanation, per channel [rows, bindings], and its squared length."""
        raw = np.concatenate([I.feature(p, x, binds, self.b.dt, self.kind) for x in self.X])
        hm, Q, _ = self.parts[half]
        out = []
        for c in range(self.b.N) if i is None else (i,):
            f = self.sch.whiten(self.b, c, raw)[hm]
            g = f - Q[c] @ (Q[c].T @ f)
            out.append((g, (g * g).sum(0), (f * f).sum(0)))
        return out

    def gain(self, p, binds, half):
        _, _, R = self.parts[half]
        n = int(self.parts[half][0].sum())
        out = np.zeros((self.b.N, len(binds)))
        co = np.zeros_like(out)
        for i, (g, nn, ff) in enumerate(self.left(p, binds, half)):
            rs, c = float(R[i] @ R[i]), R[i] @ g
            good = nn > 1e-6 * (ff + 1e-9)
            red = np.where(good, c ** 2 / np.where(good, nn, 1), 0)
            fl = 0.3 * n
            out[i] = 0.5 * n * self.sch.knobs["effective"] * np.log(max(rs, fl) / np.maximum(rs - red, fl))
            co[i] = np.where(good, c / np.where(good, nn, 1), 0)
        return out, co


# ---- the panel ------------------------------------------------------------------------------------------------------------------------------------------------------------------
def panel(n=96, seed=0):
    """Small random programs of the language that differ from each other. Nobody chose them."""
    r, p, out, marks = rng("panel", seed), I.Proposer(False), [], [G.signature(q) for q in Z.BASE]
    while len(out) < n:
        q = G.canon(p.fresh(r, room=3, slots=2))
        if not (G.ok(q, 3) and G.slots(q) and 1 < G.size(q) <= 6):
            continue
        q = G.compact(q)[0]
        m = G.signature(q)
        if m.any() and all(G.same(k, m) < 0.95 for k in marks):
            out.append(q), marks.append(m)
    return out


class Eyes:
    """The panel laid over one scene, first half of the runs only: the second half stays for the judgement."""

    def __init__(self, scene, probes):
        self.scene, self.G, self.seg = scene, [], None
        cols = [[] for _ in range(scene.b.N)]
        seg = []
        for k, p in enumerate(probes):
            B = scene.binds(p)
            seg += [k] * len(B)
            for i, (g, nn, ff) in enumerate(scene.left(p, B, 0)):
                cols[i].append(np.where(nn > 1e-4 * (ff + 1e-9), g / np.sqrt(np.maximum(nn, 1e-12)), 0.0))
        self.G, self.start = [np.concatenate(c, 1).astype(np.float32) for c in cols], np.flatnonzero(np.r_[True, np.diff(seg) != 0])
        self.count = np.diff(np.r_[self.start, len(seg)])

    def look(self, R, i):
        """[2 K + 1] how strongly the best and the average binding of every probe goes along with the error R [rows] or [rows, many]."""
        R = R / (np.linalg.norm(R, axis=0) + 1e-12)
        s = (self.G[i].T @ R) ** 2
        top = np.maximum.reduceat(s, self.start, 0)
        mean = np.add.reduceat(s, self.start, 0) / (self.count if s.ndim == 1 else self.count[:, None])
        n = np.full((1,) + s.shape[1:], np.log(len(self.G[i]) / 200.0))
        return np.concatenate([np.sqrt(top), np.sqrt(mean) * 3, n]).astype(np.float32)

    def now(self):
        """The view of what is really left over, per channel, and how much of it there is."""
        _, _, R = self.scene.parts[0]
        return np.stack([self.look(R[i], i) for i in range(len(R))]), np.array([float(q @ q) / len(q) for q in R])


# ---- dreams -------------------------------------------------------------------------------------------------------------------------------------------------------------------
def nodes(p):
    """[(place, child)] of every free choice in a program."""
    out = [(AT["top", 0], CHILD[p[0]])]
    for _, q in G.paths(p):
        for j, c in enumerate(G.kids(q)):
            if (q[0], j) in AT and c[0] in CHILD:
                out.append((AT[q[0], j], CHILD[c[0]]))
    return out


def dreams(scene, eyes, r, n, slots=3):
    """n pairs (view, choices) in one world: own random programs as the thing that is missing."""
    prop, X, Y = I.Proposer(False), [], []
    b = scene.b
    last = [None] * b.N
    made = tried = 0
    while made < n and tried < 12 * n:
        tried += 1
        p = G.canon(prop.fresh(r, room=3, slots=slots))
        if not (G.ok(p, 3) and G.slots(p) and 1 < G.size(p) <= 12):
            continue
        p = G.compact(p)[0]
        i = int(r.integers(b.N))
        B = scene.binds(p)
        B = B[int(r.integers(len(B)))][None]
        g, nn, ff = scene.left(p, B, 0, i)[0]
        if nn[0] < 0.03 * ff[0] + 1e-9 or not np.isfinite(nn[0]):                              # the present explanation already says it: no surprise, nothing to learn
            continue
        f = g[:, 0] / np.sqrt(nn[0])
        z = r.normal(size=len(f))
        if last[i] is not None and r.random() < 0.3:                                         # sometimes something else is left over as well
            z = z / np.linalg.norm(z) + r.uniform(0, 1) * last[i]
        last[i] = f
        a = r.uniform(0.15, 0.95)
        X.append(eyes.look(np.sqrt(a) * r.choice([-1, 1]) * f + np.sqrt(1 - a) * z / np.linalg.norm(z), i))
        Y.append((p, nodes(p)))
        made += 1
    return X, Y, tried


def believe(net, split, family, index, runs=12, tag="base", seed=0, **kw):
    """The learner after ``runs`` ordinary experiments in one world."""
    w = L.cached(split, family, index)[0]
    lab, r = L.Lab(w, 1e9), rng("seer world", seed, *w.key)
    sch = V.H.learner(net, V.load_library(tag), seed=0, **kw)
    b = sch.begin(lab.spec)
    for _ in range(runs):
        b.add(lab.run(L.sample_action(lab.spec, r)))
    sch.update(b)
    return sch, b


def night(net, part=0, parts=4, worlds=4, each=300, first=9000, seed=0, probes=96, name=None, how="after"):
    """Dreams in practice worlds. Saved as one artifact per part."""
    P, X, Y, F, cost = panel(probes, seed), [], [], [], 0
    from . import grown
    fams = L.families("train")[part::parts]
    for f in fams:
        for j in L.usable("train", f, worlds, first=first, limit=400)[0]:
            with grown.inside(how) if how else contextlib.nullcontext():
                sch, b = believe(net, "train", f, j)
            s = Scene(sch, b)
            if not s.usable:
                continue
            x, y, t = dreams(s, Eyes(s, P), rng("dream", seed, f, j), each)
            X += x
            Y += y
            F += [f] * len(x)
            cost += t
    pickle.dump({"X": np.array(X, np.float32), "Y": Y, "F": F, "panel": P}, open(art(name or f"D_dreams.{seed}.{part}.pkl"), "wb"))
    return {"dreams": len(X), "candidates evaluated": cost, "kinds": len(fams), "panel": [G.show(p) for p in P[:12]]}


class Seer:
    def __init__(self, st):
        self.st, self.panel = st, st["panel"]

    def tables(self, X):
        """[views, places, children] probabilities."""
        h = (X - self.st["mu"]) / self.st["sd"]
        L_ = self.st["layers"]
        for i, (W, b) in enumerate(L_):
            h = h @ W.T + b
            if i + 1 < len(L_):
                h = h / (1 + np.exp(-np.clip(h, -40, 40)))
        z = h.reshape(len(X), len(PLACES), len(KIDS)) + self.st["base"]
        z = np.exp(z - z.max(-1, keepdims=True))
        return z / z.sum(-1, keepdims=True)

    @classmethod
    def load(cls, tag):
        return cls(pickle.load(open(art(f"Y_{tag}.pkl"), "rb")))


def wake(tag, parts, seed=0, exchanged=False, width=128, rate=1e-3, steps=(500, 1500, 5000), blind=False):
    """Trains the recogniser on dreams. Every fifth kind of world is kept for checking. ``exchanged``: views and programs paired at random."""
    import torch as t
    t.manual_seed(stable_seed("seer", seed) % 2 ** 31)
    D = [pickle.load(open(art(p), "rb")) for p in parts]
    X, Y, F = np.concatenate([d["X"] for d in D]), [y for d in D for _, y in d["Y"]], np.array([f for d in D for f in d["F"]])
    r = rng("wake", seed)
    if exchanged:
        X = X[r.permutation(len(X))]
    C = np.zeros((len(Y), len(PLACES), len(KIDS)), np.float32)
    for i, y in enumerate(Y):
        for a, c in y:
            C[i, a, c] += 1
    kinds = sorted(set(F))
    val = np.isin(F, kinds[::5])
    base = np.log(C[~val].sum(0) + 0.5)
    base = base - np.log(np.exp(base).sum(-1, keepdims=True))
    mu, sd = X[~val].mean(0), X[~val].std(0) + 1e-3
    x, c, b0 = t.tensor((X - mu) / sd), t.tensor(C), t.tensor(base.astype(np.float32))
    a, v = np.flatnonzero(~val), np.flatnonzero(val)
    net = t.nn.Sequential(t.nn.Linear(x.shape[1], width), t.nn.SiLU(), t.nn.Linear(width, width), t.nn.SiLU(), t.nn.Linear(width, len(PLACES) * len(KIDS)))
    with t.no_grad():
        net[-1].weight *= 0.0
        net[-1].bias *= 0.0
    opt = t.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-2)

    def nll(i):
        z = net(x[i]).view(len(i), len(PLACES), len(KIDS)) + b0
        return -(c[i] * t.log_softmax(z, -1)).sum((1, 2))
    curve, best, keep = {}, 1e9, None
    curve["0"] = [float(nll(a[:4000]).mean()), float(nll(v).mean())]
    T = max(steps)
    marks = sorted(set(steps) | {250, 1000, 2500, 3500} & set(range(T + 1)))
    for s in range(1, T + 1):
        for g in opt.param_groups:
            g["lr"] = rate * min(1, s / 100) * 0.5 * (1 + np.cos(np.pi * s / T))
        i = a[r.integers(len(a), size=128)]
        l = nll(i).mean()
        opt.zero_grad()
        l.backward()
        opt.step()
        if s in marks or s % 250 == 0:
            with t.no_grad():
                q = float(nll(v).mean())
            if q < best:
                best, keep = q, {k: w.clone() for k, w in net.state_dict().items()}
            if s in marks:
                curve[str(s)] = [float(l), q]
    net.load_state_dict(keep)
    L_ = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in net if hasattr(m, "weight")]
    pickle.dump({"panel": D[0]["panel"], "mu": mu, "sd": sd, "layers": L_, "base": base, "seed": seed, "exchanged": exchanged}, open(art(f"Y_{tag}.pkl"), "wb"))
    return {"dreams": len(X), "checked on": len(v), "bits less than the average table (dreams of kinds left out)": (curve["0"][1] - best) / np.log(2), "curve (training batch, left out), nats": curve, "exchanged": exchanged, "width": width, "rate": rate}


# ---- search ---------------------------------------------------------------------------------------------------------------------------------------------------------------
class Seeing(I.Proposer):
    """Proposals from the recogniser's tables for this error; a share stays blind, so nothing is out of reach."""

    def __init__(self, seer, blind=0.3):
        super().__init__(False)
        self.seer, self.blind, self.T, self.on = seer, blind, None, None

    def open(self, scene):
        X, much = Eyes(scene, self.seer.panel).now()
        self.T = self.seer.tables(X)
        self.w = much / much.sum()

    def tree(self, r, T, at=("top", 0), room=4, slots=3):
        p = T[AT[at]].copy()
        for c in range(len(KIDS) - 2):
            if room <= 1:
                p[c] = 0
        if at[0] == "top":
            p[-2:] = 0
        if at[0] in G.MEMORY:
            p[-1] = 0
        o = KIDS[int(r.choice(len(KIDS), p=p / p.sum()))]
        if o == "s":
            return I.S(int(r.integers(slots)))
        if o == "k":
            return I.K(r.choice(I.SCALARS) * r.choice([-1, 1]))
        if o in G.MEMORY:
            return (o, self.tree(r, T, (o, 0), room - 1, slots)) + tuple(self.fresh_memory(r, o))
        return (o,) + tuple(self.tree(r, T, (o, j), room - 1, slots) if t == "R" else ("gt",) + tuple(self.tree(r, T, ("gt", k), room - 1, slots) for k in (0, 1)) for j, t in enumerate(G.OPS[o][0]))

    def draw(self, r, known, slots=2):
        if self.T is None or r.random() < self.blind:
            return super().draw(r, known, slots)
        for _ in range(20):
            p = G.canon(self.tree(r, self.T[int(r.choice(len(self.w), p=self.w))], slots=slots))
            if G.ok(p, 3) and G.slots(p) and G.size(p) > 1:
                return G.compact(p)[0], "fresh"
        return super().draw(r, known, slots)


def invent(sch, b, prop, seed, tries=400, slots=2, polish=25, floor=6.0, climb=0.0, offer=(), note=None):
    """``induce.invent`` with a free proposer. ``climb``: share of candidates made by altering one of the present leaders. ``offer``: only these programs are candidates."""
    r_ = rng("invent", seed)
    s = Scene(sch, b)
    if not s.usable:
        return None, 0
    if hasattr(prop, "open"):
        prop.open(s)
    known = [q["p"] for q in sch.lib.items]
    best, looked, seen = [], len(prop.seer.panel) if hasattr(prop, "seer") else 0, set()
    for t in range(len(offer) or tries):
        if offer:
            p, move = offer[t], "offered"
        elif climb and best and r_.random() < climb:
            p, move = G.canon(prop.edit(r_, best[int(r_.integers(len(best)))][2], slots)), "climb"
            if not (G.ok(p, 3) and G.slots(p) and G.size(p) > 1):
                continue
            p = G.compact(p)[0]
        else:
            p, move = prop.draw(r_, known, slots)
        k = G.shape(p), tuple(np.round(G.numbers(p), 2))
        if k in seen or G.size(p) > (24 if offer else 12):
            continue
        seen.add(k)
        looked += 1
        g, _ = s.gain(p, s.binds(p), 0)
        best.append((float(np.sort(g.max(1))[-2:].sum() - 0.4 * G.size(p)), float(g.max()), p, move))
        best = sorted(best, key=lambda q: -q[0])[:8]
    fin = []
    for sc, _, p, move in best[:4]:
        for _ in range(polish if G.numbers(p) else 0):
            q = G.with_numbers(p, [v * np.exp(r_.normal(0, 0.35)) if abs(v) > 1e-6 else r_.normal(0, 0.3) for v in G.numbers(p)])
            looked += 1
            if not G.ok(q, 3):
                continue
            g, _ = s.gain(q, s.binds(q), 0)
            s2 = float(np.sort(g.max(1))[-2:].sum() - 0.4 * G.size(q))
            if s2 > sc:
                sc, p = s2, q
        B = s.binds(p)
        g, c = s.gain(p, B, 0)
        g2, c2 = s.gain(p, B, 1)
        use = [(i, int(np.argmax(g[i]))) for i in range(b.N) if g[i].max() > 5.0]
        held = [(float(g2[i, j]) if c[i, j] * c2[i, j] > 0 else 0.0) for i, j in use]
        fin.append((sum(held), p, move, [(i, tuple(int(x) for x in B[j])) for i, j in use], sc))
    marks = [i["mark"] for i in sch.lib.items]
    if note is not None:
        note.append({"looked": looked, "leaders": [{"program": G.show(q[1]), "move": q[2], "found on half one": round(q[4], 1), "holds on half two": round(q[0], 1), "already expressible": round(G.expressible(marks, G.signature(q[1])), 2)} for q in fin],
                     "price": round(floor + 0.5 * float(np.log(max(looked, 1))), 1)})
    fin = sorted((q for q in fin if G.expressible(marks, G.signature(q[1])) < I.NEW), key=lambda q: -q[0])
    if not fin or fin[0][0] < floor + 0.5 * np.log(max(looked, 1)):
        return None, looked
    return {"program": fin[0][1], "held": fin[0][0], "move": fin[0][2], "where": fin[0][3], "looked": looked}, looked


ARMS = {
    "as confirmed": dict(slots=2), "three inputs": dict(slots=3), "four times the search": dict(slots=3, tries=4), "climbing": dict(slots=3, climb=0.5),
    "seer": dict(slots=3, seer="real"), "seer, exchanged dreams": dict(slots=3, seer="exchanged"), "seer, climbing": dict(slots=3, seer="real", climb=0.5), "exchanged, climbing": dict(slots=3, seer="exchanged", climb=0.5), "offered": dict(offer=True),
}


@contextlib.contextmanager
def instead(f):
    old = I.invent
    I.invent = f
    try:
        yield
    finally:
        I.invent = old


def worlds(split, family, pair):
    """The same worlds as ``lives.surprise``."""
    g = L.usable(split, family, 2 * pair + 2, first=3000, limit=400)[0]
    return [L.cached(split, family, g[2 * pair + k]) for k in (0, 1)]


def pair(family, pair, net, how=None, **kw):
    """how: None = network with the noise level fixed in training; "after" = the strongest learner, which estimates its own noise and explains first (``grown.After``)."""
    from . import grown
    with grown.inside(how) if how else contextlib.nullcontext():
        return {**contest(family, pair, net, **kw), "how": how or "fixed noise"}


def contest(family, pair, net, seers=None, split="surprise", tries=2000, runs=12, seed=0, ks=(1, 2, 3, 4, 6, 8, 12), arms=tuple(ARMS), tag="base"):
    """World A -> at most two inventions by every proposer -> world B of the same kind."""
    A, B = worlds(split, family, pair)
    res, ideas = {}, V.IDEAS[family]

    def next_world(programs):
        lib = V.load_library(tag)
        for q in programs:
            k = lib.add(q, "surprise")
            if k is not None:
                lib.items[k].update(used=1.0, seen=1.0)
        return V.learn(V.H.learner(net, lib, seed=0), B[0], B[1], seed, ks)[0]
    res["without"] = {"x": next_world([]), "programs": []}
    res["a person's program"] = {"x": next_world(ideas), "programs": [G.show(q) for q in ideas]}
    for a in arms:
        o, note, t0 = dict(ARMS[a]), [], time.process_time()
        z = I.Student(V.load_library(tag), net=net)
        z.seed, z.opt["tries"], z.opt["rounds"] = stable_seed("surprise", seed, (family, pair)) % 2 ** 31, tries * o.pop("tries", 1), 2
        if "seer" in o:
            z.prop = Seeing(Seer.load(seers[o.pop("seer")]))
        if o.pop("offer", False):
            o["offer"] = tuple(ideas)
        n0 = {q["id"] for q in z.sch.lib.items}
        with instead(lambda sch, b, prop, s, n, _o=o, _n=note: invent(sch, b, prop, s, n, note=_n, **_o)):
            z.study(A[0], ("surprise", (family, pair)), runs, after=(runs,))
        got = [q["p"] for q in z.sch.lib.items if q["id"] not in n0]
        same = not got
        res[a] = {"x": res["without"]["x"] if same else next_world(got), "programs": [G.show(q) for q in got], "looked": z.work["candidates"], "cpu_s": round(time.process_time() - t0, 1), "search": note,
                  "agrees with a person's": max([float(G.same(G.signature(p), G.signature(q))) for p in got for q in ideas], default=0.0)}
    return {"family": family, "pair": pair, "ks": ks, "tries": tries, "arms": res}


# ---- experiments that test ideas --------------------------------------------------------------------------------------------------------------------------------------------
def leaders(sch, b, prop, seed, tries=400, slots=3, k=3):
    """The ideas that would explain most of what is left over in all runs so far. They are only suspicions: nothing is tested here, nothing enters the library."""
    r, s, out, seen = rng("suspicion", seed), Scene(sch, b), [], set()
    if not s.usable:
        return []
    known, marks = [q["p"] for q in sch.lib.items], [q["mark"] for q in sch.lib.items]
    for _ in range(tries):
        p = prop.draw(r, known, slots)[0]
        if p in seen or G.size(p) > 12:
            continue
        seen.add(p)
        B = s.binds(p)
        g = s.gain(p, B, 0)[0] + s.gain(p, B, 1)[0]
        out.append((float(np.sort(g.max(1))[-2:].sum() - 0.4 * G.size(p)), p))
    pick = []
    for v, p in sorted(out, key=lambda q: -q[0]):
        m = G.signature(p)
        if G.expressible(marks, m) < I.NEW and all(G.same(q, m) < 0.9 for _, _, q in pick):
            pick.append((v, p, m))
        if len(pick) == k:
            break
    return [p for _, p, _ in pick]


RULES = ("random", "doubt", "suspicion", "random ideas", "a person's idea")


def choose(rule, sch, b, acts, net, tag, ideas, seed, tries):
    """How much each possible experiment would tell. doubt: disagreement of the present explanations. The others: how far the course would differ if an idea were true."""
    spec = b.spec
    T = spec["T"]
    y0, U = np.array([a["y0"] for a in acts]), np.stack([L.schedule(a, T, spec["M"]) for a in acts])
    on = np.arange(T + 1)[None] <= np.array([a["T"] for a in acts])[:, None]                  # only what would really be measured
    if rule == "doubt":
        P, w = sch.predict_all(b, y0, U, T)
        P = np.clip(np.nan_to_num(P / b.scale, nan=3.0), -3, 3)
        m = np.einsum("h,hbtn->btn", w, P)
        return np.einsum("h,hbtn,bt->b", w, (P - m) ** 2, on)
    if rule == "suspicion":
        ideas = leaders(sch, b, I.Proposer(False), seed, tries)
    elif rule == "random ideas":
        r, p, ideas = rng("random ideas", seed), I.Proposer(False), []
        while len(ideas) < 3:
            q = p.draw(r, [], 3)[0]
            if G.expressible([z["mark"] for z in sch.lib.items], G.signature(q)) < I.NEW:
                ideas.append(q)
    out = np.zeros(len(acts))
    base = np.clip(np.nan_to_num(sch.predict(b, y0, U, T) / b.scale, nan=3.0), -3, 3)
    for q in ideas:                                                                          # suppose it were true
        lib = V.load_library(tag)
        k = lib.add(q, "supposed")
        if k is None:
            continue
        lib.items[k].update(used=30.0, seen=30.0)
        s2 = V.H.learner(net, lib, seed=0)
        b2 = s2.begin(spec)
        for o in b.obs:
            b2.add(o)
        s2.update(b2)
        d = np.clip(np.nan_to_num(s2.predict(b2, y0, U, T) / b.scale, nan=3.0), -3, 3) - base
        out += ((d ** 2).mean(2) * on).sum(1)
    return out


def gather(rule, world, net, tag, ideas, seed, runs=12, blind=4, step=2, menu=24, tries=400):
    """``runs`` experiments in one world, the first ``blind`` of them by the ordinary random rule, the same for every way of choosing."""
    lab, r = L.Lab(world, 1e9), rng("gather", seed, *world.key)
    obs = [lab.run(L.sample_action(lab.spec, r)) for _ in range(blind)]
    sch = V.H.learner(net, V.load_library(tag), seed=0)
    while len(obs) < runs:
        acts = [L.sample_action(lab.spec, r) for _ in range(menu)]
        if rule == "random":
            take = range(step)
        else:
            b = sch.begin(lab.spec)
            for o in obs:
                b.add(o)
            sch.update(b)
            b.obs = obs
            v = choose(rule, sch, b, acts, net, tag, ideas, stable_seed("choose", seed, len(obs)), tries)
            take = np.argsort(-v)[:step]
        obs += [lab.run(acts[i]) for i in take]
    return obs[:runs]


def testing(family, pair, net, how="after", split="surprise", tag="base", runs=12, seed=0, tries=2000, ks=(1, 2, 3, 4, 6, 8, 12), rules=RULES, seers=None, finals=("three inputs", "seer, climbing")):
    """World A with experiments chosen in different ways, the same search afterwards, the value in world B; and how clearly the evidence of A speaks for a person's program."""
    from . import grown
    with grown.inside(how) if how else contextlib.nullcontext():
        A, B = worlds(split, family, pair)
        ideas, res = V.IDEAS[family], {}

        def next_world(programs):
            lib = V.load_library(tag)
            for q in programs:
                k = lib.add(q, "surprise")
                if k is not None:
                    lib.items[k].update(used=1.0, seen=1.0)
            return V.learn(V.H.learner(net, lib, seed=0), B[0], B[1], seed, ks)[0]
        none = next_world([])
        res["without"] = {"x": none}
        res["a person's program"] = {"x": next_world(ideas)}
        for rule in rules:
            t0 = time.process_time()
            obs = gather(rule, A[0], net, tag, ideas, seed, runs)
            t1 = time.process_time()
            sch = V.H.learner(net, V.load_library(tag), seed=0)
            b = sch.begin(L.Lab(A[0], 1e9).spec)
            for o in obs:
                b.add(o)
            sch.update(b)
            proof = []
            invent(sch, b, I.Proposer(False), 0, offer=tuple(ideas), note=proof)
            for name in finals:                                                              # who searches afterwards, on the same evidence
                o = dict(ARMS[name])
                z = I.Student(V.load_library(tag), net=net)
                z.seed, z.opt["tries"], z.opt["rounds"] = stable_seed("surprise", seed, (family, pair)) % 2 ** 31, tries, 2
                if "seer" in o:
                    z.prop = Seeing(Seer.load(seers[o.pop("seer")]))
                n0, note = {q["id"] for q in z.sch.lib.items}, []
                with instead(lambda sch, b, prop, s, n, _o=o, _n=note: invent(sch, b, prop, s, n, note=_n, **_o)):
                    z.study(A[0], ("surprise", (family, pair)), runs, source=lambda lab, a, k, _x=obs: _x[k - 1], after=(runs,))
                got = [q["p"] for q in z.sch.lib.items if q["id"] not in n0]
                res[f"{rule} | {name}"] = {"x": none if not got else next_world(got), "programs": [G.show(q) for q in got], "search": note, "a person's program on this evidence": proof[0] if proof else None,
                                           "agrees with a person's": max([float(G.same(G.signature(p), G.signature(q))) for p in got for q in ideas], default=0.0), "cpu_s choosing": round(t1 - t0, 1)}
    return {"family": family, "pair": pair, "ks": ks, "how": how or "fixed noise", "runs": runs, "arms": res}


# ---- the next world decides ----------------------------------------------------------------------------------------------------------------------------------------------------
def carry(family, pair, net, how="after", split="surprise", tag="base", runs=12, seed=0, tries=2000, many=8, ks=(1, 2, 3, 4, 6, 8, 12)):
    """World A gives suspicions, world B (same kind) decides which of them were more than an explanation of A, world C shows what the survivors are worth.

    one idea      the invention of A by the usual test, dropped if the explanation of B does not use it
    suspicions    the ``many`` best different ideas of A without any test in A; those that the explanation of B uses stay
    random ideas  as many random programs, treated the same way
    invented in B the usual invention, from B alone"""
    from . import grown
    with grown.inside(how) if how else contextlib.nullcontext():
        A, B = worlds(split, family, pair)
        g = L.usable(split, family, pair + 1, first=3700, limit=400)[0][pair]
        C = L.cached(split, family, g)
        ideas = V.IDEAS[family]

        def lib_with(programs):
            lib, ids = V.load_library(tag), []
            for q in programs:
                k = lib.add(q, "surprise")
                if k is not None:
                    lib.items[k].update(used=1.0, seen=1.0)
                    ids.append(lib.items[k]["id"])
            return lib, ids

        def live(world, programs):
            """Error along the way, and the programs that the explanation at the end uses."""
            lib, ids = lib_with(programs)
            sch = V.H.learner(net, lib, seed=0)
            x, b = V.learn(sch, world[0], world[1], seed, ks)
            used = {i for s in sch.used(b) for i in s}
            return x, [q["p"] for q in sch.lib.items if q["id"] in ids and q["id"] in used], (sch, b)

        def invented(sch, b, name):
            """The usual invention on evidence that is already there: two rounds, kept if the explanation uses it."""
            got, prop = [], I.Proposer(True)
            for q in range(2):
                z, _ = invent(sch, b, prop, stable_seed(seed, name, q), tries, slots=3)
                j = None if z is None else sch.lib.add(z["program"], "invented", used=0.0, seen=0.0)
                if j is None:
                    break
                got.append(sch.lib.items[j]["id"])
                sch.update(b)
            used = {i for s in sch.used(b) for i in s}
            return [q["p"] for q in sch.lib.items if q["id"] in got and q["id"] in used]
        t0 = time.process_time()
        _, _, (sch, b) = live(A, [])
        susp = leaders(sch, b, I.Proposer(False), stable_seed("suspicion", seed, family, pair), tries, k=many)
        mine = invented(sch, b, ("A", family, pair))
        r, p, rand = rng("carried at random", family, pair, seed), I.Proposer(False), []
        marks = [q["mark"] for q in V.load_library(tag).items]
        while len(rand) < many:
            q = p.draw(r, [], 3)[0]
            if G.expressible(marks, G.signature(q)) < I.NEW:
                rand.append(q)
        t1 = time.process_time()
        xb, _, (sch, b) = live(B, [])
        res = {"without": {"in B": xb, "in C": live(C, [])[0]}}
        fromb = invented(sch, b, ("B", family, pair))
        for name, P in (("one idea", mine), ("suspicions", susp), ("random ideas", rand), ("a person's program", list(ideas))):
            x, stay, _ = live(B, P)
            res[name] = {"in B": x, "carried": [G.show(q) for q in P], "survivors": [G.show(q) for q in stay], "in C": live(C, stay)[0] if stay else res["without"]["in C"],
                         "right among them": max([float(G.same(G.signature(a), G.signature(q))) for a in P for q in ideas], default=0.0), "right among survivors": max([float(G.same(G.signature(a), G.signature(q))) for a in stay for q in ideas], default=0.0)}
        res["invented in B"] = {"in B": xb, "survivors": [G.show(q) for q in fromb], "in C": live(C, fromb)[0] if fromb else res["without"]["in C"],
                                "right among survivors": max([float(G.same(G.signature(a), G.signature(q))) for a in fromb for q in ideas], default=0.0)}
        res["a person's program, not dropped"] = {"in C": live(C, list(ideas))[0]}
    return {"family": family, "pair": pair, "ks": ks, "how": how or "fixed noise", "many": many, "cpu_s in A": round(t1 - t0, 1), "arms": res}
