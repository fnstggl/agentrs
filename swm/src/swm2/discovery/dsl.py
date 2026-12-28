"""Typed term language: the only thing a learner or an improver can put into a model. Interpreted, never executed as code.

A term is a nested list such as ["mul", ["rbf", "s1", 0.8, 0.4], "q1"]. Types: N = one number per entity, E = one number per ordered pair (i receives from
j), V = a vector per entity (C components), W = a vector per ordered pair. A model term must have type V or W; W terms are summed over j.
Arrays: N [n,...], E [n,n,...], V [C,n,...], W [C,n,n,...] with trailing axes (T,B) for whole recorded runs or (B,) while a model is rolled out.

Stateful operators (hidden state the learner itself introduces): ema, cum, latch, delay.
"""
from __future__ import annotations

import numpy as np

# leaves and what they mean. Which of them exist in a domain is part of the adapter (adapters.md), not of the learner.
LEAVES = {"y": "V", "yo": "V", "x": "V", "u": "V", "ub": "V", "gm": "V", "gu": "V", "c0": "V", "c1": "V",
          "s1": "E", "s2": "E", "q1": "W", "q2": "W", "q3": "W", "ay": "N", "au": "N", "near": "E"}
UNARY = {"rbf": 2, "inv": 1, "sat": 1, "sq": 0, "ema": 1, "cum": 1, "latch": 2, "delay": 1, "neg": 0}
STATEFUL = {"ema", "cum", "latch", "delay"}
SCALAR = ("N", "E")
MAX_NODES, MAX_DEPTH = 14, 6
NETS: dict = {}                                                                # small trained networks, keyed by the hash of their own weights


def register_net(w: dict) -> str:
    import hashlib
    h = hashlib.sha256(b"".join(k.encode() + np.asarray(w[k], np.float64).tobytes() for k in sorted(w))).hexdigest()[:12]
    NETS[h] = {k: np.asarray(v, float) for k, v in w.items()}
    return h


def net_eval(w, z, k):
    """tanh network on the stacked scalar inputs; output k."""
    s = z[0].shape
    x = np.stack([np.broadcast_to(a, s).ravel() for a in z], 1)
    return np.tanh((np.tanh(x @ w["a"] + w["b"])) @ w["c"][:, int(k)] + w["d"][int(k)]).reshape(s)
SHARES = {"V": ("one", "recv"), "W": ("one", "src", "recv", "pair")}


class TypeErr(ValueError):
    pass


def typ(e) -> str:
    """Type of a term; raises TypeErr for anything outside the grammar (this is the gate every proposal passes)."""
    if isinstance(e, str):
        if e not in LEAVES:
            raise TypeErr(f"leaf {e!r}")
        return LEAVES[e]
    if not isinstance(e, (list, tuple)) or not e:
        raise TypeErr("node")
    op = e[0]
    if op in UNARY:
        if len(e) != 2 + UNARY[op]:
            raise TypeErr(f"arity {op}")
        t = typ(e[1])
        for c in e[2:]:
            if isinstance(c, bool) or not isinstance(c, (int, float)) or not np.isfinite(c) or abs(c) > 50:
                raise TypeErr("constant")
        if op in ("rbf", "inv", "sat", "sq", "latch", "cum") and t not in SCALAR:
            raise TypeErr(f"{op} on {t}")
        if op in ("ema", "cum", "inv", "sat") and e[2] <= 0:
            raise TypeErr("constant must be positive")
        if op == "rbf" and e[3] <= 0:
            raise TypeErr("width")
        if op == "delay" and not 1 <= int(e[2]) <= 12:
            raise TypeErr("lag")
        return t
    if op == "mul":
        a, b = typ(e[1]), typ(e[2])
        if a == b and a in SCALAR:
            return a
        if (a, b) in (("N", "V"), ("E", "W")):
            return b
        raise TypeErr(f"mul {a} {b}")
    if op in ("add", "sub"):
        a, b = typ(e[1]), typ(e[2])
        if a != b:
            raise TypeErr("add")
        return a
    if op == "nn":                                                             # ["nn", hash, k, input, ...]
        if e[1] not in NETS or not isinstance(e[2], int) or not 0 <= e[2] < NETS[e[1]]["c"].shape[1] or len(e) - 3 != NETS[e[1]]["a"].shape[0]:
            raise TypeErr("nn")
        ts = {typ(c) for c in e[3:]}
        if len(ts) != 1 or not ts <= set(SCALAR):
            raise TypeErr("nn inputs")
        return ts.pop()
    if op == "norm":
        if typ(e[1]) != "V":
            raise TypeErr("norm")
        return "N"
    if op in ("src", "rcv"):
        if typ(e[1]) != "N":
            raise TypeErr(op)
        return "E"
    if op == "sum":                                                            # over senders
        a = typ(e[1])
        if a not in ("E", "W"):
            raise TypeErr("sum")
        return {"E": "N", "W": "V"}[a]
    if op == "tot":                                                            # over all entities
        if typ(e[1]) != "N":
            raise TypeErr("tot")
        return "N"
    if op == "lift":                                                           # the sender's vector as a pair vector
        if typ(e[1]) != "V":
            raise TypeErr("lift")
        return "W"
    raise TypeErr(f"op {op!r}")


def kids(e):
    """Sub-terms of a node with their positions."""
    return [(i, c) for i, c in enumerate(e) if i > (2 if e[0] == "nn" else 0) and isinstance(c, (list, tuple, str))]


def size(e) -> int:
    return 1 if isinstance(e, str) or not isinstance(e, (list, tuple)) else 1 + sum(size(c) for _, c in kids(e))


def depth(e) -> int:
    return 1 if isinstance(e, str) or not isinstance(e, (list, tuple)) else 1 + max([depth(c) for _, c in kids(e)])


def leaves(e) -> set:
    if isinstance(e, str):
        return {e}
    return set().union(*[leaves(c) for _, c in kids(e)])


def ops(e) -> set:
    if isinstance(e, str):
        return set()
    return {e[0]}.union(*[ops(c) for _, c in kids(e)])


def valid(e, root: bool = True) -> bool:
    try:
        t = typ(e)
    except TypeErr:
        return False
    return size(e) <= MAX_NODES and depth(e) <= MAX_DEPTH and (not root or t in ("V", "W"))


def key(e) -> str:
    if isinstance(e, str):
        return e
    if isinstance(e, (list, tuple)):
        return "(" + " ".join(key(c) for c in e) + ")"
    return f"{float(e):.4g}"


def subterms(e, path=()):
    yield path, e
    if isinstance(e, (list, tuple)):
        for i, c in kids(e):
            yield from subterms(c, path + (i,))


def replace(e, path, new):
    if not path:
        return new
    e = list(e)
    e[path[0]] = replace(e[path[0]], path[1:], new)
    return e


# ---- compiled evaluation -----------------------------------------------------------------------------------------------------------
class Compiled:
    """All terms of a model as one list of instructions with shared sub-terms."""

    def __init__(self, terms: list, n_ctrl: int):
        self.ins, self.index, self.roots = [], {}, []
        for e in terms:                                                        # a term that uses "u" exists once per control channel
            ms = range(n_ctrl) if "u" in leaves(e) or "gu" in leaves(e) or "au" in leaves(e) else [0]
            self.roots.append([self._add(e, m) for m in ms])
        self.leaf = {i[1] for i in self.ins if i[0] == "leaf"}

    def _add(self, e, m):
        k = key(e) + (f"@{m}" if leaves(e) & {"u", "gu", "au"} else "")
        if k in self.index:
            return self.index[k]
        if isinstance(e, str):
            node = ("leaf", e, m, None)
        else:
            args = tuple(self._add(c, m) for _, c in kids(e))
            par = (e[1], e[2]) if e[0] == "nn" else tuple(float(c) for c in e[1:] if not isinstance(c, (list, tuple, str)))
            node = (e[0], args, par, typ(e))
        self.ins.append(node)
        self.index[k] = len(self.ins) - 1
        return self.index[k]

    def run(self, leaf, state=None):
        """``leaf(name, m)`` gives arrays. ``state`` None: arrays carry (T,B) at the end and stateful operators scan T; else one step."""
        out = []
        for j, (op, a, p, t) in enumerate(self.ins):
            if op == "leaf":
                out.append(leaf(a, p))
                continue
            v = [out[i] for i in a]
            z = v[0]
            if op == "mul":
                r = v[0] * v[1]
            elif op == "add":
                r = v[0] + v[1]
            elif op == "sub":
                r = v[0] - v[1]
            elif op == "neg":
                r = -z
            elif op == "rbf":
                r = np.exp(-0.5 * ((z - p[0]) / p[1]) ** 2)
            elif op == "inv":
                r = p[0] / (p[0] + np.abs(z))
            elif op == "sat":
                r = z / (p[0] + np.abs(z))
            elif op == "sq":
                r = z * z
            elif op == "nn":
                r = net_eval(NETS[p[0]], v, p[1])
            elif op == "norm":
                r = np.sqrt((z * z).sum(0) + 1e-12)
            elif op == "src":
                r = z[None]
            elif op == "rcv":
                r = z[:, None]
            elif op == "lift":
                r = z[:, None]
            elif op == "sum":
                r = z.sum(1) if t == "N" else z.sum(2)
            elif op == "tot":
                r = np.broadcast_to(z.sum(0, keepdims=True), z.shape)
            else:
                r = _stateful(op, p, z, None if state is None else state, j)
            out.append(r)
        return out


def _stateful(op, p, z, state, j):
    if state is None:
        T = z.shape[-2]
        r = np.empty(z.shape)
        if op == "delay":
            k = int(p[0])
            r[..., :k, :] = z[..., :1, :]
            r[..., k:, :] = z[..., :T - k, :] if k < T else r[..., k:, :]
            return r
        s = np.zeros(z.shape[:-2] + z.shape[-1:])
        for t in range(T):
            s, o = _upd(op, p, s, z[..., t, :])
            r[..., t, :] = o
        return r
    if op == "delay":
        k = int(p[0])
        q = state.setdefault(j, [])
        q.append(z)
        return q[-1 - k] if len(q) > k else q[0]
    s = state.get(j)
    s, o = _upd(op, p, np.zeros(z.shape) if s is None else s, z)
    state[j] = s
    return o


def _upd(op, p, s, z):
    if op == "ema":
        s = s + (z - s) / (1.0 + p[0])
        return s, s
    if op == "cum":
        s = s + np.abs(z) / p[0]
        return s, 1.0 - np.exp(-np.minimum(s, 50.0))
    s = np.where(z > p[0], 1.0, np.where(z < p[1], 0.0, s))                    # latch
    return s, s


# ---- random terms ------------------------------------------------------------------------------------------------------------------
GRAMMAR0 = {"ema": 1.0, "cum": 0.5, "latch": 0.5, "delay": 0.7, "rbf": 1.0, "inv": 0.6, "sat": 0.6, "sq": 0.4, "mul": 1.2, "src": 0.6, "rcv": 0.6,
            "sum": 0.6, "norm": 0.5, "tot": 0.3, "lift": 0.4, "leaf": 2.5}


def _const(op, r):
    if op == "ema":
        return [float(np.round(np.exp(r.uniform(np.log(1.5), np.log(14))), 2))]
    if op == "cum":
        return [float(np.round(np.exp(r.uniform(np.log(1.0), np.log(12))), 2))]
    if op == "latch":
        a = float(np.round(r.uniform(0.4, 1.6), 2))
        return [a, float(np.round(a * r.uniform(0.2, 0.8), 2))]
    if op == "delay":
        return [int(r.integers(1, 9))]
    if op == "rbf":
        return [float(np.round(r.uniform(0.1, 3.0), 2)), float(np.round(r.uniform(0.2, 0.8), 2))]
    if op in ("inv", "sat"):
        return [float(np.round(np.exp(r.uniform(np.log(0.2), np.log(2))), 2))]
    return []


def random_term(t: str, r: np.random.Generator, g: dict, avail: set, d: int = 0, macros=()):
    """A random term of type ``t``. ``g``: operator weights, ``avail``: leaves of the domain, ``macros``: learned sub-terms."""
    for m in macros:
        if m["type"] == t and r.random() < m["p"]:
            return m["term"]
    lv = [x for x in avail if LEAVES[x] == t]
    by = {"N": ["rbf", "inv", "sat", "sq", "ema", "cum", "latch", "delay", "mul", "norm", "sum", "tot"],
          "E": ["rbf", "inv", "sat", "sq", "ema", "cum", "latch", "delay", "mul", "src", "rcv"],
          "V": ["mul", "ema", "delay", "sum"], "W": ["mul", "ema", "delay", "lift"]}[t]
    w = np.array([g.get(o, 0.3) for o in by] + [g.get("leaf", 2.5) * (0.2 if d == 0 else 1 + 0.8 * d)] * bool(lv))
    if d >= MAX_DEPTH - 2 and lv:
        o = "leaf"
    else:
        o = str(r.choice(by + ["leaf"] * bool(lv), p=w / w.sum()))
    f = lambda s: random_term(s, r, g, avail, d + 1, macros)
    if o == "leaf":
        return str(r.choice(sorted(lv)))
    if o == "mul":
        return ["mul", f({"N": "N", "E": "E", "V": "N", "W": "E"}[t]), f(t)]
    if o in ("src", "rcv"):
        return [o, f("N")]
    if o == "norm":
        return ["norm", f("V")]
    if o == "lift":
        return ["lift", f("V")]
    if o == "sum":
        return ["sum", f({"N": "E", "V": "W"}[t])]
    if o == "tot":
        return ["tot", f("N")]
    return [o, f(t)] + _const(o, r)


def propose_term(r, g, avail, macros=(), want=("V", "W")):
    for _ in range(60):
        t = str(r.choice(list(want)))
        e = random_term(t, r, g, avail, 0, macros)
        if valid(e) and not isinstance(e, str):
            return e, str(r.choice(SHARES[t], p=[0.6, 0.4] if t == "V" else [0.55, 0.2, 0.1, 0.15]))
    return ["ema", "y", 4.0], "one"


def mutate_term(e, r, g, avail, macros=()):
    for _ in range(40):
        paths = list(subterms(e))
        p, s = paths[int(r.integers(0, len(paths)))]
        t = typ(s)
        if isinstance(s, (list, tuple)) and r.random() < 0.35:                 # change constants
            cs = [i for i, c in enumerate(s) if i > 0 and s[0] != "nn" and isinstance(c, (int, float))]
            if cs:
                n = replace(e, p, list(s[:cs[0]]) + _const(s[0], r))
                if valid(n):
                    return n
        if r.random() < 0.3 and t in SCALAR + ("V", "W"):                       # wrap
            o = str(r.choice(["ema", "delay"] if t in ("V", "W") else ["ema", "rbf", "sat", "cum", "latch", "delay"]))
            n = replace(e, p, [o, s] + _const(o, r))
        else:
            n = replace(e, p, random_term(t, r, g, avail, len(p) + 1, macros))
        if valid(n) and key(n) != key(e):
            return n
    return e
