"""A bounded typed language for computations, and an interpreter that trains thousands of different graphs side by side.

A graph is a row of integers: up to ``N`` nodes, each (operation, three inputs, parameter slot), the number of rounds the whole body is repeated with carried state, and which nodes become the state
of the next round. Values have one of three types: V a vector [H], S one vector for each of L positions [L, H], R a relation between positions [L, L]. Nothing else can be written down: no Python, no
unbounded loop, no named method. Two nodes with the same slot share parameters. Input: register 0 = the example (S), 1 = carried vector (V, starts at 0), 2 = carried positions (S, starts as the
example); nodes follow from register 3. The result is the last V node, read by one linear layer.

``Plan`` finds the live computations of a batch of graphs and puts equal operations together; ``Plan.forward/backward`` run them with one kernel per group. The backward pass is written by hand
and tested against autograd, so nothing has to be kept but the values themselves."""
from __future__ import annotations

import functools
import json

import numpy as np
import torch

from . import keyed as KE

V, S, R = 0, 1, 2
L, H, N, REG, ROUNDS = 8, 16, 12, 3, (1, 2, 4, 8)
NAMES = ("end", "lin", "flat", "pos", "const", "add", "mul", "max2", "relu", "tanh", "sig", "abs", "sin", "norm", "mean", "top", "shift", "now", "match", "read", "flip", "recall", "pick")
OP = {n: i for i, n in enumerate(NAMES)}
SLOTS = {"W": 6, "F": 2, "P": 2, "C": 2}                                                     # how many different parameter tensors of a kind a graph may have
KIND = {"lin": "W", "recall": "W", "flat": "F", "pos": "P", "const": "C"}
_same = {(V,): V, (S,): S}
_two = {(V, V): V, (S, S): S, (S, V): S}
SIG = {"lin": _same, "flat": {(S,): V}, "pos": {(): S}, "const": {(): V}, "add": _two, "mul": _two, "max2": _two, **{k: _same for k in ("relu", "tanh", "sig", "abs", "sin", "norm", "recall")},
       "mean": {(S,): V}, "top": {(S,): V}, "shift": {(S,): S}, "now": {(S,): V}, "match": {(S, S): R, (V, S): R}, "read": {(R, S): S}, "flip": {(R,): R},
       "pick": {(V, V, V): V, (S, S, S): S, (S, S, V): S}}
ARITY = torch.tensor([0] + [len(next(iter(SIG[n]))) for n in NAMES[1:]])
_TAB = torch.full((len(NAMES), 4, 4, 4), -1)                                                 # result type by operation and input types; 3 = no input
for _n, _s in SIG.items():
    for _i, _o in _s.items():
        _TAB[(OP[_n], *_i, *(3,) * (3 - len(_i)))] = _o
_KINDS = torch.tensor([["W", "F", "P", "C"].index(KIND[n]) if n in KIND else -1 for n in NAMES])


@functools.lru_cache(None)
def fixed(what, device):
    """Small constants that stay on the card: copying them again and again waits for everybody else's work there."""
    if what == "carried":
        return torch.tensor([False, True, True] + [False] * N, device=device)
    return {"arity": ARITY, "kinds": _KINDS, "table": _TAB, "rounds": torch.tensor(ROUNDS), "limits": torch.tensor([SLOTS[k] for k in "WFPC"])}[what].to(device)



class Graphs:
    """A batch of graphs: op, a, b, c, slot [G, N], rounds, nv, ns [G] (registers that become the carried vector and the carried positions)."""
    F = ("op", "a", "b", "c", "slot", "rounds", "nv", "ns")

    def __init__(self, **k):
        for f in self.F:
            setattr(self, f, k[f])

    def __len__(self):
        return len(self.op)

    def pick(self, i):
        return Graphs(**{f: getattr(self, f)[i] for f in self.F})

    def to(self, d):
        return Graphs(**{f: getattr(self, f).to(d) for f in self.F})

    @staticmethod
    def cat(gs):
        return Graphs(**{f: torch.cat([getattr(g, f) for g in gs]) for f in Graphs.F})

    def types(self):
        """Type of every register [G, 3 + N]; -1 = not there. An operation whose inputs do not fit has no type."""
        G, dev = len(self), self.op.device
        T = torch.full((G, REG + N + 1), 3, device=dev)
        T[:, 0], T[:, 1], T[:, 2] = S, V, S
        tab, ar, none = fixed("table", dev), fixed("arity", dev), REG + N
        for t in range(N):
            o = self.op[:, t]
            q = [torch.where((ar[o] > i) & (x[:, t] < REG + t), T.gather(1, x[:, t:t + 1].clamp(0, none))[:, 0], 3) for i, x in enumerate((self.a, self.b, self.c))]
            r = tab[o, q[0], q[1], q[2]]
            T[:, REG + t] = torch.where(r < 0, 3, r)
        return torch.where(T[:, :none] == 3, -1, T[:, :none])

    def wrong(self):
        """[G] True where a graph is not a sentence of the language."""
        T, dev = self.types(), self.op.device
        t = torch.arange(N, device=dev)[None]
        real, n = self.op > 0, (self.op > 0).sum(1)
        lim = torch.tensor([SLOTS[k] for k in "WFPC"] + [1], device=dev)[fixed("kinds", dev)[self.op]]
        bad = (real != (t < n[:, None])).any(1) | (real & (T[:, REG:] < 0)).any(1) | (real & ((self.slot < 0) | (self.slot >= lim))).any(1) | ~(T[:, REG:] == V).any(1)
        ar, reg = fixed("arity", dev)[self.op], REG + t
        for i, x in enumerate((self.a, self.b, self.c)):
            bad |= ((ar > i) & ((x < 0) | (x >= reg) | (((x == 1) | (x == 2)) & (self.rounds[:, None] == 1)))).any(1)
        ok = lambda p, k: (p >= REG) & (p < REG + n) & (T.gather(1, p.clamp(0, REG + N - 1)[:, None])[:, 0] == k) | (p == k + 1)
        return bad | ~torch.isin(self.rounds, fixed("rounds", dev)) | ~ok(self.nv, V) | ~ok(self.ns, S)

    def out(self):
        T = self.types()[:, REG:]
        return REG + ((T == V) * torch.arange(1, N + 1, device=T.device)).max(1).values - 1

    def text(self, i):
        """One graph as JSON: the form in which it is stored, read back and shown."""
        g, name = self.pick(slice(i, i + 1)).to("cpu"), lambda r: ("x", "v", "s")[r] if r < REG else f"n{r - REG}"
        rows = []
        for t in range(int((g.op[0] > 0).sum())):
            o = NAMES[g.op[0, t]]
            rows.append([o, *[name(int(x[0, t])) for x in (g.a, g.b, g.c)[:ARITY[g.op[0, t]]]], *([int(g.slot[0, t])] if o in KIND else [])])
        return json.dumps(dict(nodes=rows, rounds=int(g.rounds[0]), v=name(int(g.nv[0])), s=name(int(g.ns[0])), out=name(int(g.out()[0]))))


def parse(texts):
    """Graphs from their JSON form. Raises if one is not a sentence of the language."""
    texts = [texts] if isinstance(texts, str) else list(texts)
    z = {f: torch.zeros(len(texts), N, dtype=torch.long) for f in Graphs.F[:5]}
    r, nv, ns = (torch.zeros(len(texts), dtype=torch.long) for _ in range(3))
    reg = lambda s: ("x", "v", "s").index(s) if s in ("x", "v", "s") else REG + int(s[1:])
    for i, t in enumerate(texts):
        d = json.loads(t) if isinstance(t, str) else t
        if len(d["nodes"]) > N:
            raise ValueError("too many nodes")
        for j, w in enumerate(d["nodes"]):
            o = OP[w[0]]
            k = int(ARITY[o])
            if len(w) != 1 + k + (w[0] in KIND):
                raise ValueError(f"wrong number of inputs: {w}")
            z["op"][i, j] = o
            for f, s in zip("abc", w[1:1 + k]):
                z[f][i, j] = reg(s)
            if w[0] in KIND:
                z["slot"][i, j] = int(w[-1])
        r[i], nv[i], ns[i] = d.get("rounds", 1), reg(d.get("v", "v")), reg(d.get("s", "s"))
    g = Graphs(**z, rounds=r, nv=nv, ns=ns)
    if g.wrong().any():
        raise ValueError(f"not in the language: {[i for i, x in enumerate(g.wrong().tolist()) if x]}")
    return g


# ---------------------------------------------------------------- parameters
class Params(dict):
    """Everything a batch of children learns: W, Wb (matrices), F, Fb (all positions to one vector), P (positions), C (vectors), O, Ob (reader)."""

    def map(self, f, *o):
        return Params({k: f(v, *[x[k] for x in o]) for k, v in self.items()})


def shapes(classes):
    s = SLOTS
    return dict(W=(s["W"], H, H), Wb=(s["W"], H), F=(s["F"], L * H, H), Fb=(s["F"], H), P=(s["P"], L, H), C=(s["C"], H), O=(1, H, classes), Ob=(1, classes))


def fresh(key, classes, name="start"):
    """Ordinary independent random starting weights, one set for every key."""
    std = dict(W=H ** -0.5, F=(L * H) ** -0.5 * 2, P=1.0, C=1.0, O=H ** -0.5 * 0.3)
    return Params({k: KE.normal(key, (name, k), *s) * std[k] if k in std else torch.zeros(len(key), *s, device=key.device) for k, s in shapes(classes).items()})


# ---------------------------------------------------------------- plan
FREE = (OP["shift"], OP["now"])                                                              # only point at values that are there already
_AR = ARITY.numpy()
Z = H ** -0.5


class Plan:
    """The live computations of a batch of graphs, equal operations together. ``prob`` [G]: which problem (row of the inputs) every graph works on.

    All vectors of all graphs lie in one heap [units, rows, H]: unit 0 is zero, then the L positions of every example, then what the nodes make (a V one unit, an S L units). An input is a list of L
    pointers to units, so shifting, taking one position and using a vector at every position cost nothing. A node that does not depend on the carried state is run once, not once a round."""

    def __init__(self, g, prob, problems, check=True):
        if check and g.wrong().any():
            raise ValueError("a graph is not in the language")
        self.g, self.prob, self.problems, self.G = g, prob, problems, len(g)
        dev, G = g.op.device, len(g)
        op, a, b, c, slot, T, rounds, nv, ns, out, pr = (x.cpu().numpy() for x in (g.op, g.a, g.b, g.c, g.slot, g.types(), g.rounds, g.nv, g.ns, g.out(), prob))
        ar, par = _AR[op], np.stack([a, b, c], 2)
        inv = np.ones((G, REG + N), bool)
        inv[:, 1:3] = False
        ids = np.arange(G)
        for t in range(N):
            ok = op[:, t] != OP["now"]
            for i in range(3):
                ok &= (ar[:, t] <= i) | inv[ids, par[:, t, i]]
            inv[:, REG + t] = ok
        most = max((op > 0).sum(1).max(), 1)
        # what every register holds in the round at hand: pointers to units (cell * L + l; -1 zero; -2 - l the example) and the cell to wait for (-1 none)
        vp, root = np.full((G, REG + N, L), -1, np.int64), np.full((G, REG + N), -1, np.int64)
        vp[:, 0] = vp[:, 2] = -2 - np.arange(L)
        parts, total, last, wait = [], 0, np.zeros((G, L), np.int64), np.full(G, -1)
        for q in range(int(rounds.max())):
            on = np.flatnonzero(rounds > q)
            if q:
                v1, r1, v2, r2 = vp[on, nv[on]], root[on, nv[on]], vp[on, ns[on]], root[on, ns[on]]
                vp[on, 1], root[on, 1], vp[on, 2], root[on, 2] = v1, r1, v2, r2
            for t in range(most):
                w = on[(op[on, t] > 0) & ~(inv[on, REG + t] & (q > 0))]
                o = op[w, t]
                f = np.isin(o, FREE)
                e = w[f]
                if len(e):
                    x = vp[e, a[e, t]]
                    sh = np.concatenate([np.full((len(e), 1), -1), x[:, :-1]], 1)
                    vp[e, REG + t] = np.where((op[e, t] == OP["shift"])[:, None], sh, x[:, q % L, None])
                    root[e, REG + t] = root[e, a[e, t]]
                e = w[~f]
                if len(e):
                    ptr = par[e, t]
                    use = np.arange(3)[None] < ar[e, t][:, None]
                    k = total + np.arange(len(e))
                    parts.append((e, np.full(len(e), t), vp[e[:, None], ptr], np.where(use, root[e[:, None], ptr], -1)))
                    kind = T[e, REG + t]
                    vp[e, REG + t] = k[:, None] * L + np.where((kind == S)[:, None], np.arange(L), 0)
                    root[e, REG + t] = k
                    total += len(e)
            end = np.flatnonzero(rounds == q + 1)
            last[end], wait[end] = vp[end, out[end]], root[end, out[end]]
        live, at = np.zeros(total + 1, bool), total
        live[wait] = True
        live[total] = False
        if (wait < 0).any():
            live[-1] = False
        for e, _, _, rt in reversed(parts):
            at -= len(e)
            k = rt[live[at:at + len(e)]]
            live[k[k >= 0]] = True
        live = live[:total]
        gi, t, pt, rt = (np.concatenate([x[i] for x in parts]) if parts else np.zeros((0,) + z, np.int64) for i, z in enumerate(((), (), (3, L), (3,))))
        o, kind = op[gi, t], T[gi, REG + t]
        turn, codes = _turns(live, rt, o)
        cells = np.flatnonzero(live)
        cells = cells[np.argsort(turn[cells], kind="stable")]
        width = np.where(kind == S, L, 1)
        isr = kind == R
        u = np.where(isr, 0, width)[cells]
        start = np.zeros(total, np.int64)
        base = 1 + problems * L
        start[cells] = base + np.cumsum(u) - u
        start[cells[isr[cells]]] = np.arange(isr[cells].sum())
        self.units, self.rels = int(base + u.sum()), int(isr[cells].sum())
        full = lambda v, gr: np.where(v >= 0, start[np.maximum(v, 0) // L] + np.maximum(v, 0) % L, np.where(v == -1, 0, 1 + pr[gr].reshape(-1, *(1,) * (v.ndim - 1)) * L - 2 - v))
        cut = np.flatnonzero(np.diff(turn[cells], prepend=-1))
        bag, self.groups, size = [], [], 0

        def put(x):
            nonlocal size
            bag.append(x.reshape(-1))
            size += x.size
            return slice(size - x.size, size)
        cost, used = np.zeros(G), {k: np.zeros((G, n), bool) for k, n in SLOTS.items()}
        for w, z in zip(cut, [*cut[1:], len(cells)]):
            k = cells[w:z]
            name, gr = NAMES[o[k[0]]], gi[k]
            x = dict(name=name, n=len(k), src=[])
            W = width[k]
            one = np.repeat(np.arange(len(k)), W)                                            # which cell, and which position of it, every unit made here is
            pos = np.arange(len(one)) - np.repeat(np.cumsum(W) - W, W)
            if name in ("mean", "top", "flat"):
                x["src"] = [put(full(pt[k, 0], gr))]
            elif name == "match":
                x["src"] = [put(full(pt[k, 0], gr)), put(full(pt[k, 1], gr))]
            elif name == "read":
                x["src"] = [put(start[rt[k, 0]]), put(full(pt[k, 1], gr))]
            elif name == "flip":
                x["src"] = [put(start[rt[k, 0]])]
            else:
                x["src"] = [put(full(pt[k[one], i, pos], gr[one])) for i in range(_AR[o[k[0]]])]
            f = start[k[0]]
            x["at"] = slice(int(f), int(f + (len(k) if name in ("match", "flip") else W.sum())))
            if name in KIND:
                q = KIND[name]
                used[q][gr, slot[gr, t[k]]] = True
                p = gr * SLOTS[q] + slot[gr, t[k]]
                x["par"] = put(p[one] * L + pos if name == "pos" else p[one] if name in ("lin", "recall") else p)
            np.add.at(cost, gr, flops(name) * (1 if name in ("flat", "mean", "top", "match", "read", "flip") else W))
            self.groups.append(x)
        out_at = put(full(last[:, 0], ids))
        big = torch.as_tensor(np.concatenate(bag)).to(dev)
        for x in self.groups:
            x["src"] = [big[i] for i in x["src"]]
            if "par" in x:
                x["par"] = big[x["par"]]
        self.outcell = big[out_at]
        each = dict(W=H * H + H, F=L * H * H + H, P=L * H, C=H)
        self.flops = torch.as_tensor(cost + 2 * H * 4, dtype=torch.float32).to(dev)           # of one row, one pass forward, reader included
        self.size = torch.as_tensor(sum(used[k].sum(1) * each[k] for k in used) + (H + 1) * 4, dtype=torch.float32).to(dev)

    def forward(self, P, X, keep=False):
        """X [problems, n, L, H] -> logits [G, n, classes]"""
        n = X.shape[1]
        v = torch.zeros(self.units, n, H, device=X.device, dtype=X.dtype)
        r = torch.zeros(self.rels, n, L, L, device=X.device, dtype=X.dtype)
        v[1:1 + self.problems * L] = X.transpose(1, 2).flatten(0, 1)
        for x in self.groups:
            i = self._inputs(x, v, r)
            y = _run(x["name"], i, self._par(P, x))
            if x["name"] in ("match", "flip"):
                r[x["at"]] = y
            else:
                v[x["at"]] = y
        h = v.index_select(0, self.outcell)
        z = torch.baddbmm(P["Ob"][:, 0, None], h, P["O"][:, 0])
        return (z, (v, r), h) if keep else z

    @staticmethod
    def _inputs(x, v, r):
        k, out = x["name"], []
        for j, s in enumerate(x["src"]):
            if k == "flip" or k == "read" and j == 0:
                out.append(r.index_select(0, s))
            else:
                y = v.index_select(0, s)
                out.append(y.view(x["n"], L, *y.shape[1:]).transpose(1, 2) if k in WHOLE else y)
        return out

    @staticmethod
    def _par(P, x):
        k = KIND.get(x["name"])
        if k is None:
            return None
        if k == "P":
            return (P[k].flatten(0, 2).index_select(0, x["par"]),)
        get = lambda t: t.flatten(0, 1).index_select(0, x["par"])
        return (get(P[k]), get(P[k + "b"])) if k in "WF" else (get(P[k]),)

    def backward(self, P, heap, h, gz):
        """Gradient of sum(gz * logits) by every parameter."""
        G = P.map(torch.zeros_like)
        v, r = heap
        av, ar = torch.zeros_like(v), torch.zeros_like(r)
        G["O"][:, 0], G["Ob"][:, 0] = h.transpose(1, 2) @ gz, gz.sum(1)
        av.index_add_(0, self.outcell, gz @ P["O"][:, 0].transpose(1, 2))
        for x in reversed(self.groups):
            k = x["name"]
            i = self._inputs(x, v, r)
            rel = k in ("match", "flip")
            gi, gp = _back(k, (ar if rel else av)[x["at"]], i, (r if rel else v)[x["at"]], self._par(P, x))
            for j, (s, q) in enumerate(zip(x["src"], gi)):
                if k == "flip" or k == "read" and j == 0:
                    ar.index_add_(0, s, q)
                else:
                    av.index_add_(0, s, q.transpose(1, 2).flatten(0, 1) if k in WHOLE else q)
            if gp is not None:
                k = KIND[k]
                if k == "P":
                    G[k].flatten(0, 2).index_add_(0, x["par"], gp[0])
                else:
                    for f, q in zip((k, k + "b"), gp):
                        G[f].flatten(0, 1).index_add_(0, x["par"], q)
        return G

    def grad(self, P, X, y, w, classes):
        """Loss [G] (weighted mean over rows) and its gradient. y, w [problems, n]; classes [problems, C] = which exist."""
        z, heap, h = self.forward(P, X, True)
        z = z.masked_fill(~classes[self.prob][:, None], -1e9)
        lp, t = torch.log_softmax(z, -1), y[self.prob]
        ww = (w / w.sum(1, keepdim=True).clamp(min=1e-6))[self.prob]
        loss = -(lp.gather(2, t[..., None])[..., 0] * ww).sum(1)
        g = lp.exp()
        if "E" in P:                                                                         # a trained share e of answers that are random: p = (1 - e) softmax + e / k. The gradient is the usual one, every row weighted by the
            s, k, e = g.gather(2, t[..., None])[..., 0], classes[self.prob].sum(1, keepdim=True).float(), torch.sigmoid(P["E"])      # chance that its answer is not one of them
            p = ((1 - e) * s + e / k).clamp(min=1e-30)
            loss, ww_ = -(torch.log(p) * ww).sum(1), ww * (1 - e) * s / p
            g.scatter_add_(2, t[..., None], torch.full_like(g[..., :1], -1.0))
            G = self.backward(P, heap, h, g * ww_[..., None])
            G["E"] = ((s - 1 / k) / p * ww).sum(1, keepdim=True) * e * (1 - e)
            return loss, G
        g.scatter_add_(2, t[..., None], torch.full_like(g[..., :1], -1.0))
        return loss, self.backward(P, heap, h, g * ww[..., None])


WHOLE = ("mean", "top", "flat", "match", "read")                                             # operations that look at all positions together: [cells, n, L, H]


def _turns(live, dep, var):
    """When every live cell is run: equal operations at once, and an operation waits until as large a part as possible of what is left of it can run. Every input comes earlier."""
    total, nv = len(live), len(NAMES)
    turn = np.full(total, -1)
    dst, i = np.nonzero((dep >= 0) & live[:, None])
    src = dep[dst, i]
    o = np.argsort(src, kind="stable")
    src, dst = src[o], dst[o]
    first = np.searchsorted(src, np.arange(total + 1))
    pend = np.bincount(dst, minlength=total)
    left, ready, bag = np.bincount(var[live], minlength=nv).astype(float), np.zeros(nv), [[] for _ in range(nv)]

    def add(k):
        for v in np.unique(var[k]):
            m = k[var[k] == v]
            bag[v].append(m)
            ready[v] += len(m)
    add(np.flatnonzero(live & (pend == 0)))
    n = 0
    while left.sum() > 0:
        v = int(np.argmax(ready / np.maximum(left, 1) + 1e-6 * ready))
        k = np.concatenate(bag[v])
        bag[v], ready[v] = [], 0
        left[v] -= len(k)
        turn[k] = n
        n += 1
        c = first[k + 1] - first[k]
        e = np.repeat(first[k] - (np.cumsum(c) - c), c) + np.arange(c.sum())
        d, m = np.unique(dst[e], return_counts=True)
        pend[d] -= m
        d = d[pend[d] == 0]
        if len(d):
            add(d)
    return turn, n


def flops(name):
    """Floating point operations for one row (forward): of one unit made, or of the whole node where all positions are seen together."""
    return {"lin": 2 * H * H, "flat": 2 * L * H * H, "recall": 4 * H * H, "match": 2 * L * L * H, "read": 2 * L * L * H + 3 * L * L, "pos": 0, "const": 0, "flip": 0, "norm": 4 * H, "pick": 5 * H, "mean": L * H,
            "top": L * H}.get(name, H)


def _run(k, i, p):
    a = i[0] if i else None
    if k == "lin":
        return torch.baddbmm(p[1][:, None], a, p[0])
    if k == "flat":
        return torch.baddbmm(p[1][:, None], a.flatten(2), p[0])
    if k == "recall":
        return torch.softmax(torch.bmm(a, p[0].transpose(1, 2)) * Z * 4, -1) @ p[0] + p[1][:, None]
    if k in ("pos", "const"):
        return p[0].unsqueeze(1)
    if k == "add":
        return a + i[1]
    if k == "mul":
        return a * i[1]
    if k == "max2":
        return torch.maximum(a, i[1])
    if k == "relu":
        return a.clamp(min=0)
    if k == "tanh":
        return torch.tanh(a)
    if k == "sig":
        return torch.sigmoid(a)
    if k == "abs":
        return a.abs()
    if k == "sin":
        return torch.sin(a)
    if k == "norm":
        return a / (a.square().mean(-1, keepdim=True) + 1e-4).sqrt()
    if k == "mean":
        return a.mean(2)
    if k == "top":
        return a.amax(2)
    if k == "match":
        return a @ i[1].transpose(2, 3) * Z
    if k == "read":
        return (torch.softmax(a, -1) @ i[1]).transpose(1, 2).flatten(0, 1)
    if k == "flip":
        return a.transpose(2, 3)
    if k == "pick":
        g = torch.sigmoid(i[2])
        return g * a + (1 - g) * i[1]
    raise ValueError(k)


def _back(k, g, i, y, p):
    """(adjoints of the inputs, of the parameters) from the adjoint ``g`` of the result ``y``."""
    a = i[0] if i else None
    if k == "lin":
        return [torch.bmm(g, p[0].transpose(1, 2))], (torch.bmm(a.transpose(1, 2), g), g.sum(1))
    if k == "flat":
        return [torch.bmm(g, p[0].transpose(1, 2)).view(a.shape)], (torch.bmm(a.flatten(2).transpose(1, 2), g), g.sum(1))
    if k == "recall":
        q = torch.softmax(torch.bmm(a, p[0].transpose(1, 2)) * Z * 4, -1)
        s = torch.bmm(g, p[0].transpose(1, 2))
        s = q * (s - (q * s).sum(-1, keepdim=True)) * Z * 4
        return [torch.bmm(s, p[0])], (torch.bmm(q.transpose(1, 2), g) + torch.bmm(s.transpose(1, 2), a), g.sum(1))
    if k in ("pos", "const"):
        return [], (g.sum(1),)
    if k == "add":
        return [g.clone(), g.clone()], None
    if k == "mul":
        return [g * i[1], g * a], None
    if k == "max2":
        m = (a >= i[1]).to(g.dtype)
        return [g * m, g * (1 - m)], None
    if k == "relu":
        return [g * (a > 0)], None
    if k == "tanh":
        return [g * (1 - y * y)], None
    if k == "sig":
        return [g * y * (1 - y)], None
    if k == "abs":
        return [g * a.sign()], None
    if k == "sin":
        return [g * torch.cos(a)], None
    if k == "norm":
        return [(g - y * (y * g).mean(-1, keepdim=True)) / (a.square().mean(-1, keepdim=True) + 1e-4).sqrt()], None
    if k == "mean":
        return [g.unsqueeze(2).expand_as(a) / L], None
    if k == "top":
        return [torch.zeros_like(a).scatter_(2, a.argmax(2, keepdim=True), g.unsqueeze(2))], None
    if k == "match":
        return [g @ i[1] * Z, g.transpose(2, 3) @ a * Z], None
    if k == "read":
        g = g.view(len(a), L, *g.shape[1:]).transpose(1, 2)
        q, s = torch.softmax(a, -1), g @ i[1].transpose(2, 3)
        return [q * (s - (q * s).sum(-1, keepdim=True)), q.transpose(2, 3) @ g], None
    if k == "flip":
        return [g.transpose(2, 3).clone()], None
    if k == "pick":
        s = torch.sigmoid(i[2])
        return [g * s, g * (1 - s), g * (a - i[1]) * s * (1 - s)], None
    raise ValueError(k)


# ---------------------------------------------------------------- grammar
class Grammar:
    """What may be written next: masks for a batch of half-written graphs. The writer of the learner and the random writer both use it, so both can say exactly the same sentences."""

    def __init__(self, G, device="cuda", rounds=None):
        self.G, self.dev, self.t = G, device, 0
        z = lambda *s: torch.zeros(G, *s, dtype=torch.long, device=device)
        self.g = Graphs(op=z(N), a=z(N), b=z(N), c=z(N), slot=z(N), rounds=torch.ones(G, dtype=torch.long, device=device) if rounds is None else rounds, nv=z() + 1, ns=z() + 2)
        self.T = torch.full((G, REG + N + 1), 3, device=device)
        self.T[:, 0], self.T[:, 1], self.T[:, 2] = S, V, S
        self.used, self.done = z(4), torch.zeros(G, dtype=torch.bool, device=device)
        self.tab, self.ar, self.kind = fixed("table", device), fixed("arity", device), fixed("kinds", device)
        self.lim = fixed("limits", device)
        self.fits = [(self.tab >= 0).flatten(2).any(2), (self.tab >= 0).any(3), self.tab >= 0]  # by op and the types so far

    def there(self):
        """[G, REG + N] registers that can be read now."""
        r = self.T[:, :REG + N] < 3
        return r & (torch.arange(REG + N, device=self.dev)[None] < REG + self.t) & ~(((self.g.rounds == 1)[:, None]) & fixed("carried", self.dev)[None])

    def ops(self):
        has = torch.stack([(self.there() & (self.T[:, :-1] == k)).any(1) for k in (V, S, R)], 1)
        m = torch.zeros(self.G, len(NAMES), dtype=torch.bool, device=self.dev)
        m[:, 0] = (self.T[:, REG:-1] == V).any(1)
        last = self.t == N - 1
        for n, s in SIG.items():
            for i, o in s.items():
                q = torch.ones(self.G, dtype=torch.bool, device=self.dev)
                for k in i:
                    q &= has[:, k]
                m[:, OP[n]] |= q & m[:, 0] if last and o != V else q                         # the last place: only what leaves a vector behind, if there is none yet
        only = torch.zeros_like(m)
        only[:, 0] = True
        return torch.where(self.done[:, None], only, m)

    def inputs(self, op, chosen):
        """[G, REG + N] for the next input, given the operation and the inputs chosen already (registers). Where the operation has no such input only register 0 is open."""
        i, th = len(chosen), self.there()
        ty = [torch.where(self.ar[op] > j, self.T.gather(1, x[:, None])[:, 0], 3) for j, x in enumerate(chosen)]
        T = self.T[:, :-1]
        if i == 0:
            ok = self.fits[0][op].gather(1, T)
        elif i == 1:
            ok = self.fits[1][op, ty[0]].gather(1, T)
        else:
            ok = self.fits[2][op, ty[0], ty[1]].gather(1, T)
        if self.t == N - 1:                                                                  # the last node must be a vector where none is there
            need = ~(self.T[:, REG:-1] == V).any(1) & ~self.done
            if i == 0:
                want = torch.stack([(self.tab[op, k] == V).flatten(1).any(1) for k in range(3)] + [torch.zeros_like(need)], 1).gather(1, T)
                ok &= ~need[:, None] | want
        ok &= th
        none = torch.zeros_like(ok)
        none[:, 0] = True
        return torch.where((self.ar[op] > i)[:, None], ok, none)

    def slots(self, op):
        """[G, 6]: slots in use and the next free one"""
        k = self.kind[op]
        u, lim = self.used.gather(1, k.clamp(min=0)[:, None])[:, 0], self.lim[k.clamp(min=0)]
        s = torch.arange(max(SLOTS.values()), device=self.dev)[None]
        return torch.where((k >= 0)[:, None], (s <= u[:, None]) & (s < lim[:, None]), s == 0)

    def put(self, op, a, b, c, slot):
        t, g, ar = self.t, self.g, self.ar[op]
        for f, x in zip("abc", (a, b, c)):
            getattr(g, f)[:, t] = torch.where(ar > "abc".index(f), x, 0)
        g.op[:, t], g.slot[:, t] = op, slot
        ty = [torch.where(ar > i, self.T.gather(1, x[:, None])[:, 0], 3) for i, x in enumerate((a, b, c))]
        r = self.tab[op, ty[0], ty[1], ty[2]]
        self.T[:, REG + t] = torch.where(r < 0, 3, r)
        k = self.kind[op]
        self.used.scatter_reduce_(1, k.clamp(min=0)[:, None], torch.where(k >= 0, slot + 1, 0)[:, None], "amax")
        self.done |= op == 0
        self.t += 1

    def carried(self, k):
        """[G, REG + N]: what may become the carried vector (V) or positions (S): a node of that type, or the old one."""
        ok = (self.T[:, :-1] == k)
        ok[:, :REG] = False
        ok = ok & (self.g.rounds > 1)[:, None]
        ok[:, k + 1] = True
        return ok


def randomly(key, looped=0.4, stop=0.12, name="chance", base=None, cut=None):
    """Graphs written by chance, one for every key: the control for every learned writer. All allowed choices alike, except that ending is made rarer so that sizes vary. ``base``: graphs of
    which the first ``cut`` [G] nodes stay (their rounds too) and only the rest is written by chance."""
    G, device = len(key), key.device
    r = torch.where(KE.uniform(key, (name, "loop")) < looped, fixed("rounds", device)[1 + KE.integers(key, (name, "rounds"), 3)], 1)
    if base is not None:
        r = torch.where(cut > 0, base.rounds, r)
    w = Grammar(G, device, r)
    old = lambda f, t, x: x if base is None else torch.where(t < cut, getattr(base, f)[:, t], x)
    for t in range(N):
        m = w.ops()
        p = m.float()
        p[:, 1:] /= p[:, 1:].sum(1, keepdim=True).clamp(min=1)
        p[:, 0] *= torch.where(m[:, 1:].any(1), stop / (1 - stop), 1.0)
        op = old("op", t, KE.choose(p, key, (name, t, "op")))
        ch = []
        for i in range(3):
            q = w.inputs(op, ch).float()
            q[:, REG:] *= 1 + torch.arange(N, device=device)                                 # newer values are used more often
            ch.append(old("abc"[i], t, KE.choose(q, key, (name, t, i))))
        w.put(op, *ch, old("slot", t, KE.choose(w.slots(op).float(), key, (name, t, "slot"))))
    w.g.nv, w.g.ns = KE.choose(w.carried(V).float(), key, (name, "nv")), KE.choose(w.carried(S).float(), key, (name, "ns"))
    return w.g


def alive(g):
    """[G, N] nodes on which the result depends (what is carried counts when the body is repeated)."""
    dev, M = g.op.device, len(g)
    live = torch.zeros(M, REG + N, dtype=torch.bool, device=dev).scatter(1, g.out()[:, None], True)
    for r in (g.nv, g.ns):
        live |= torch.zeros_like(live).scatter(1, r[:, None], (g.rounds > 1)[:, None])
    ar = fixed("arity", dev)[g.op]
    for t in range(N - 1, -1, -1):
        for i, x in enumerate((g.a, g.b, g.c)):
            live |= torch.zeros_like(live).scatter(1, x[:, t:t + 1], (live[:, REG + t] & (ar[:, t] > i))[:, None])
    return live[:, REG:] & (g.op > 0)


EDITS = ("tail", "point", "insert", "delete", "loop", "cross")


def mutate(key, base, other=None, name="edit", kinds=(0.2, 0.3, 0.2, 0.12, 0.08, 0.1), by=None):
    """One small change of every graph ``base``, for every key: its tail written anew | one operation, input or slot | a node put into an edge | a node taken out | rounds and what is carried | the tail of ``other``. Everything else is
    said again word by word, and where a word no longer fits it is chosen by chance among those that do; so the child is always a sentence of the language. Places are drawn among nodes that matter. -> graphs, kind [G], place [G]
    ``by``: who decides instead of chance (workspace.py: Editor). It is shown what chance would do, weight by weight, and can only choose what chance could have chosen."""
    pick = lambda p, tag, **c: KE.choose(p, key, (name, *tag)) if by is None else by(p, key, (name, *tag), **c)
    M, dev = len(key), key.device
    n, pos, every = (base.op > 0).sum(1), torch.arange(N, device=dev)[None], torch.arange(M, device=dev)
    p = torch.tensor(kinds, device=dev).expand(M, -1).clone()
    p[:, 2] *= n < N
    p[:, 3] *= n > 1
    p[:, 5] *= other is not None
    kind = pick(p, ("kind",))
    at = pick(alive(base).float(), ("place",))
    F = {f: getattr(base, f) for f in ("op", "a", "b", "c", "slot")}
    k = lambda i: (kind == i)[:, None]
    # nodes after the place move by one; what they read moves with them
    src = torch.where(k(2) & (pos > at[:, None]), pos - 1, torch.where(k(3) & (pos >= at[:, None]), pos + 1, pos.expand(M, -1)))
    D = {f: torch.where(src < N, v.gather(1, src.clamp(max=N - 1)), 0) for f, v in F.items()}
    gone, first = REG + at[:, None], F["a"].gather(1, at[:, None])
    for f in "abc":
        x = D[f]
        D[f] = torch.where(k(2) & (x >= gone), x + 1, torch.where(k(3), torch.where(x == gone, first, torch.where(x > gone, x - 1, x)), x))
    here = pos == at[:, None]
    D["a"] = torch.where(k(2) & here, first, torch.where(k(2) & (pos == at[:, None] + 1), gone, D["a"]))      # the new node reads what the next one read, the next one reads it
    if other is not None:
        for f in D:
            D[f] = torch.where(k(5) & (pos >= at[:, None]), getattr(other, f), D[f])
    what = pick(torch.tensor([0.5, 0.2, 0.12, 0.05, 0.13], device=dev).expand(M, -1), ("what",), on=kind == 1)      # of a point: operation, inputs, slot
    ar, kn = fixed("arity", dev)[F["op"].gather(1, at[:, None])[:, 0]], fixed("kinds", dev)[F["op"].gather(1, at[:, None])[:, 0]]
    what = torch.where(((what >= 1) & (what <= 3) & (ar < what)) | ((what == 4) & (kn < 0)), 0, what)
    new = (k(0) & (pos >= at[:, None]))
    fresh = {f: new | (k(1) & here & (what[:, None] == i)) for i, f in enumerate(("op", "a", "b", "c", "slot"))}
    fresh["op"] = fresh["op"] | (k(2) & here)
    was = torch.searchsorted(fixed("rounds", dev), base.rounds)
    loop = 1 + KE.integers(key, (name, "rounds"), len(ROUNDS) - 1) if by is None else 1 + pick(torch.ones(M, len(ROUNDS) - 1, device=dev), ("rounds",), on=kind == 4)      # another number of rounds than before
    w = Grammar(M, dev, torch.where(kind == 4, fixed("rounds", dev)[(was + loop) % len(ROUNDS)], base.rounds))

    def say(f, t, p, op=None, ch=()):
        """The old word where it is to stay and still fits, else one by chance; a word that was to change does change if there is another."""
        o = D[f][:, t].clamp(max=p.shape[1] - 1)
        fits = p.gather(1, o[:, None])[:, 0] > 0
        q = p.scatter(1, o[:, None], 0.0)
        q = torch.where(((q.sum(1) > 0) & (k(1) & here)[:, t] & fresh[f][:, t])[:, None], q, p)
        stay = fits & ~fresh[f][:, t]
        return torch.where(stay, o, pick(q, (t, f), on=~stay & ~w.done, w=w, op=op, ch=ch))
    for t in range(N):
        m = w.ops()
        p = m.float()
        p[:, 1:] /= p[:, 1:].sum(1, keepdim=True).clamp(min=1)
        p[:, 0] *= torch.where(m[:, 1:].any(1), torch.where((kind == 0), 0.12 / 0.88, 0.0), 1.0)       # only a new tail may end where it likes; the others end where they ended
        p[:, 0] = torch.where((D["op"][:, t] == 0) & m[:, 0], p[:, 0].clamp(min=1e-6), p[:, 0])
        read = torch.zeros_like(p).index_fill(1, torch.tensor([OP[x] for x in ("flat", "mean", "top", "now")], device=dev), 1.0) * m
        p = torch.where(((D["op"][:, t] == 0) & ~m[:, 0] & (kind != 0))[:, None], read, p)   # it should end here but no vector is left: one is read off at once
        op = say("op", t, p)
        ch = []
        for f in "abc":
            q = w.inputs(op, ch).float()
            q[:, REG:] *= 1 + torch.arange(N, device=dev)
            ch.append(say(f, t, q, op, ch))
        w.put(op, *ch, say("slot", t, w.slots(op).float(), op, ch))
        if by is not None:
            by.put(w)
    move = lambda r: torch.where(r < REG, r, torch.where((kind == 2) & (r >= gone[:, 0]), r + 1, torch.where((kind == 3) & (r >= gone[:, 0]), r - 1, r)))
    for f, c in (("nv", V), ("ns", S)):
        m, r = w.carried(c).float(), move(getattr(base, f)).clamp(0, REG + N - 1)
        fits = (m.gather(1, r[:, None])[:, 0] > 0) & (kind != 4)
        setattr(w.g, f, torch.where(fits, r, pick(m, (f,), on=~fits & (w.g.rounds > 1), w=w)))
    return w.g, kind, at


def canon(text):
    """The computation of a graph without names, order of writing, unused nodes and numbers: nested tuples of what the output is made of. Equal means the same syntax tree with the same sharing."""
    d = json.loads(text) if isinstance(text, str) else text
    name = {}

    def f(x):
        if x in ("x", "v", "s"):
            return x
        if x not in name:
            o, *a = d["nodes"][int(x[1:])]
            k = int(ARITY[OP[o]])
            t = [f(y) for y in a[:k]]
            name[x] = (o, *(sorted(t, key=repr) if o in ("add", "mul", "max2") else t), *(["#%s%d" % (KIND[o], a[-1])] if o in KIND else []))
        return name[x]
    out = f(d["out"])
    use = repr(out)
    if d.get("rounds", 1) > 1 and ("'v'" in use or "'s'" in use or "now" in use):
        st = (f(d["v"]), f(d["s"]))
        out = (out, d["rounds"], st[0] if "'v'" in repr((out, st)) else 0, st[1] if "'s'" in repr((out, st)) else 0)
    use, seen = repr(out), {}
    import re
    return re.sub(r"#([WFPC])(\d)", lambda m: seen.setdefault(m[0], "#%s%d" % (m[1], sum(k[1] == m[1] for k in seen))), use)
