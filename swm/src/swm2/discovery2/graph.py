"""A small typed language for computations, used for everything the system may build or change: features of a law, rules for weighing evidence, training rules of networks, and the habits of the
improver. Trusted interpreter; a program is plain data (nested tuples) and can reach nothing but its inputs.

node   ("s", i)  input slot      ("k", v)  number      (op, child, ...)      reals R, masks B (0/1)
Two ways to run the same program: on whole series (time is axis 1) or step by step with explicit memory. Tests require that both agree.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6
# op: (argument types, result type, numpy expression, commutative)
OPS = {
    "add": ("RR", "R", "({0}+{1})", True), "sub": ("RR", "R", "({0}-{1})", False), "mul": ("RR", "R", "({0}*{1})", True), "div": ("RR", "R", "pdiv({0},{1})", False),
    "neg": ("R", "R", "(-{0})", False), "abs": ("R", "R", "absolute({0})", False), "sq": ("R", "R", "square({0})", False), "sqrt": ("R", "R", "psqrt({0})", False),
    "exp": ("R", "R", "pexp({0})", False), "log": ("R", "R", "plog({0})", False), "tanh": ("R", "R", "tanh({0})", False), "sin": ("R", "R", "sin({0})", False), "cos": ("R", "R", "cos({0})", False),
    "max": ("RR", "R", "maximum({0},{1})", True), "min": ("RR", "R", "minimum({0},{1})", True), "relu": ("R", "R", "maximum({0},0.0)", False), "sign": ("R", "R", "sign({0})", False),
    "inv": ("R", "R", "pdiv(1.0,{0})", False), "gt": ("RR", "B", "gtr({0},{1})", False), "if": ("BRR", "R", "where({0}>0.5,{1},{2})", False), "gate": ("BR", "R", "({0}*{1})", False),
}
MEMORY = {"delay": 1, "leak": 1, "latch": 2, "peak": 0, "integ": 0}                         # op: number of constants after the one signal
SIZE, DEPTH, BOUND = 24, 9, 1e6


def _pdiv(a, b):
    return a / np.where(np.abs(b) < 1e-3, np.where(np.asarray(b) < 0, -1e-3, 1e-3), b)


FN = {"pdiv": _pdiv, "absolute": np.absolute, "square": np.square, "psqrt": lambda x: np.sqrt(np.absolute(x)), "pexp": lambda x: np.exp(np.minimum(np.maximum(x, -30.0), 10.0)),
      "plog": lambda x: np.log(np.absolute(x) + 1e-4), "tanh": np.tanh, "sin": np.sin, "cos": np.cos, "maximum": np.maximum, "minimum": np.minimum, "sign": np.sign,
      "gtr": lambda a, b: np.greater(a, b) * 1.0, "where": np.where}


class Bad(ValueError):
    pass


# ---- structure -----------------------------------------------------------------------------------------------------------------------------------------------
def kids(p):
    return () if p[0] in ("s", "k") else p[1:]


def rtype(p):
    return "R" if p[0] in ("s", "k") or p[0] in MEMORY else OPS[p[0]][1]


def check(p, slots=None, depth=0, memory=True):
    """Raises ``Bad`` unless the program is well typed, small and finite in its numbers. Returns the number of nodes."""
    if not isinstance(p, tuple) or not p or depth > DEPTH:
        raise Bad("shape or depth")
    if p[0] == "s":
        if len(p) != 2 or not isinstance(p[1], int) or p[1] < 0 or (slots is not None and p[1] >= slots):
            raise Bad("slot")
        return 1
    if p[0] == "k":
        if len(p) != 2 or not isinstance(p[1], (int, float)) or not np.isfinite(p[1]) or abs(p[1]) > 1e3:
            raise Bad("number")
        return 1
    if p[0] in MEMORY:
        if not memory or len(p) != 2 + MEMORY[p[0]] or rtype(p[1]) != "R" or any(q[0] != "k" for q in p[2:]):
            raise Bad("memory")
    elif p[0] in OPS:
        if len(p) - 1 != len(OPS[p[0]][0]) or any(rtype(q) != t for q, t in zip(p[1:], OPS[p[0]][0])):
            raise Bad("types")
    else:
        raise Bad(f"unknown operation {p[0]}")
    n = 1 + sum(check(q, slots, depth + 1, memory) for q in p[1:])
    if n > SIZE:
        raise Bad("too large")
    return n


def ok(p, slots=None, memory=True):
    try:
        check(p, slots, memory=memory)
        return True
    except Bad:
        return False


def size(p):
    return 1 + sum(size(q) for q in kids(p))


def slots(p):
    return {p[1]} if p[0] == "s" else set().union(*[slots(q) for q in kids(p)]) if kids(p) else set()


def nslots(p):
    s = slots(p)
    return max(s) + 1 if s else 0


def numbers(p):
    """The constants of a program from left to right."""
    return [p[1]] if p[0] == "k" else [v for q in kids(p) for v in numbers(q)]


def with_numbers(p, v):
    v = list(v)

    def go(q):
        if q[0] == "k":
            return ("k", float(v.pop(0)))
        return q if q[0] == "s" else (q[0],) + tuple(go(c) for c in q[1:])
    return go(p)


def rename(p, m):
    return ("s", m[p[1]]) if p[0] == "s" else p if p[0] == "k" else (p[0],) + tuple(rename(q, m) for q in p[1:])


def paths(p, at=()):
    yield at, p
    for i, q in enumerate(kids(p)):
        yield from paths(q, at + (i + 1,))


def put(p, at, new):
    return new if not at else p[:at[0]] + (put(p[at[0]], at[1:], new),) + p[at[0] + 1:]


def show(p):
    if p[0] == "s":
        return f"x{p[1]}"
    if p[0] == "k":
        return f"{p[1]:.3g}"
    a = [show(q) for q in p[1:]]
    return f"({a[0]} {dict(add='+', sub='-', mul='*', div='/')[p[0]]} {a[1]})" if p[0] in ("add", "sub", "mul", "div") else f"{p[0]}({', '.join(a)})"


# ---- canonical form ---------------------------------------------------------------------------------------------------------------------------------------------
def canon(p):
    """One form for programs that are trivially the same: constants folded, neutral elements removed, order of commuting arguments fixed."""
    if p[0] in ("s", "k"):
        return ("k", float(np.round(p[1], 12))) if p[0] == "k" else p
    a = tuple(canon(q) for q in p[1:])
    o = p[0]
    K = lambda q, v=None: q[0] == "k" and (v is None or abs(q[1] - v) < 1e-12)
    if o in OPS and all(K(q) for q in a) and OPS[o][1] == "R" and "B" not in OPS[o][0]:
        with np.errstate(all="ignore"):
            v = float(eval(OPS[o][2].format(*(f"({q[1]!r})" for q in a)), {"__builtins__": {}}, FN))          # noqa: S307  (constants only)
        return ("k", v) if np.isfinite(v) and abs(v) < 1e3 else ("k", 0.0)
    if o == "add":
        a = tuple(q for q in a if not K(q, 0))
        if len(a) < 2:
            return a[0] if a else ("k", 0.0)
        if a[0] == a[1]:
            return canon(("mul", ("k", 2.0), a[0]))
    if o == "sub":
        if K(a[1], 0):
            return a[0]
        if a[0] == a[1]:
            return ("k", 0.0)
        if K(a[0], 0):
            return canon(("neg", a[1]))
        if K(a[1]):
            return canon(("add", a[0], ("k", -a[1][1])))
    if o == "mul":
        if any(K(q, 0) for q in a):
            return ("k", 0.0)
        a = tuple(q for q in a if not K(q, 1))
        if len(a) < 2:
            return a[0] if a else ("k", 1.0)
        if a[0] == a[1]:
            return canon(("sq", a[0]))
        if K(a[0]) and a[1][0] == "mul" and any(K(q) for q in a[1][1:]):
            c, x = (a[1][1], a[1][2]) if K(a[1][1]) else (a[1][2], a[1][1])
            return canon(("mul", ("k", a[0][1] * c[1]), x))
    if o == "div":
        if K(a[1], 1):
            return a[0]
        if a[0] == a[1]:
            return ("k", 1.0)
        if K(a[1]) and abs(a[1][1]) > 1e-3:
            return canon(("mul", a[0], ("k", 1 / a[1][1])))
    if o == "neg" and a[0][0] == "neg":
        return a[0][1]
    if o == "neg":
        return canon(("mul", ("k", -1.0), a[0]))
    if o in ("abs", "sq", "cos"):
        while a[0][0] in ("neg", "abs") or (a[0][0] == "mul" and K(a[0][1], -1)):
            a = (a[0][-1],)
    if o in ("max", "min") and a[0] == a[1]:
        return a[0]
    if o == "relu" and a[0][0] in ("relu", "abs", "sq", "exp", "sqrt"):
        return a[0]
    if o == "abs" and a[0][0] in ("sq", "exp", "relu", "sqrt"):
        return a[0]
    if o == "if" and a[1] == a[2]:
        return a[1]
    if o == "delay" and K(a[1], 0):
        return a[0]
    if o in OPS and OPS[o][3]:
        a = tuple(sorted(a, key=lambda q: (q[0] != "k", repr(q))))
    return (o,) + a


def shape(p):
    """Structure without the values of the constants."""
    return ("k",) if p[0] == "k" else p if p[0] == "s" else (p[0],) + tuple(shape(q) for q in p[1:])


def compact(p):
    """Slots renumbered in order of appearance; returns (program, old slot of every new one)."""
    order = []
    for _, q in paths(p):
        if q[0] == "s" and q[1] not in order:
            order.append(q[1])
    return rename(p, {o: i for i, o in enumerate(order)}), order


def _smooth():
    r = np.random.default_rng(20261227)
    x, out = r.normal(0, 1, (4, 8)), []
    for _ in range(48):                                                                     # smooth wandering paths, as real ones are
        x = 0.9 * x + 0.436 * r.normal(0, 1, (4, 8))
        out.append(x)
    return np.stack(out, 1) * 1.1


_probe = _smooth()


def signature(p):
    """What a program computes on fixed smooth inputs, for every order of its slots up to three; centred and of unit length."""
    import itertools
    n = nslots(p)
    out = []
    for o in itertools.permutations(range(3), max(n, 1)):
        with np.errstate(all="ignore"):
            v = np.broadcast_to(np.asarray(series(p, [_probe[..., i] for i in o], 0.125), float), _probe.shape[:2]).ravel()
        v = np.nan_to_num(v, nan=0, posinf=BOUND, neginf=-BOUND)
        v = v - v.mean()
        s = np.linalg.norm(v)
        out.append(v / s if s > 1e-6 * len(v) ** 0.5 else np.zeros_like(v))
    return np.array(out)


def expressible(marks, b):
    """Share of a program (its first order of inputs) that a weighted sum of known programs already gives."""
    if not marks:
        return 0.0
    A = np.concatenate([m for m in marks])
    A = A[np.abs(A).sum(1) > 0]
    q, _, _ = np.linalg.svd(A.T, full_matrices=False)
    s = np.linalg.svd(A.T, compute_uv=False)
    q = q[:, s > 1e-6 * s[0]]
    return float(((q.T @ b[0]) ** 2).sum())


def same(a, b):
    """Largest agreement (absolute correlation) of two signatures over the orders of their inputs."""
    return float(np.abs(a @ b[0]).max()) if a.any() and b.any() else 1.0


# ---- running -----------------------------------------------------------------------------------------------------------------------------------------------------------
def _delay(x, lag, h):
    q = max(lag, 0.0) / h
    i, w = int(np.floor(q)), q - np.floor(q)
    n = x.shape[1]
    at = lambda j: np.take(x, np.maximum(np.arange(n) - j, 0), 1)
    return at(i) * (1 - w) + at(i + 1) * w


def _leak(x, tau, h):
    from scipy.signal import lfilter
    a = 1 - np.exp(-h / max(tau, 1e-3))
    return lfilter([a], [1, a - 1], x, axis=1)


def _latch(x, hi, lo, h):
    if hi < lo:
        hi, lo = lo, hi
    out, s = np.empty_like(x), np.zeros(x.shape[:1] + x.shape[2:])
    for t in range(x.shape[1]):
        s = np.where(x[:, t] > hi, 1.0, np.where(x[:, t] < lo, 0.0, s))
        out[:, t] = s
    return out


SERIES = {"delay": _delay, "leak": _leak, "latch": _latch, "peak": lambda x, h: np.maximum.accumulate(x, 1), "integ": lambda x, h: np.cumsum(x, 1) * h}


def series(p, x, h):
    """Value on whole series. x: list of arrays [runs, time, ...] (one per slot); h: time between points."""
    if p[0] == "s":
        return x[p[1]]
    if p[0] == "k":
        return p[1]
    if p[0] in MEMORY:
        v = series(p[1], x, h)
        ref = x[0]
        v = np.broadcast_to(v, ref.shape) if np.ndim(v) < np.ndim(ref) else v
        return SERIES[p[0]](v, *(q[1] for q in p[2:]), h)
    a = [series(q, x, h) for q in p[1:]]
    return _APPLY[p[0]](*a)


_APPLY = {o: eval("lambda " + ",".join("abc"[:len(v[0])]) + ": " + v[2].format(*"abc"), dict(FN)) for o, v in OPS.items()}           # noqa: S307  (fixed table above)


class Machine:
    """Many programs with bound inputs, run together step by step; equal parts are computed once. ``terms``: (program, tuple of input columns). Generated source uses only the table ``OPS``."""

    def __init__(self, terms, h):
        self.h, self.mem, self.names, lines = h, [], {}, []

        def emit(p, bind):
            if p[0] == "k":
                return repr(float(p[1]))
            key = (p[0],) + ((bind[p[1]],) if p[0] == "s" else tuple(emit(q, bind) for q in p[1:]))
            if key in self.names:
                return self.names[key]
            v = f"v{len(self.names)}"
            if p[0] == "s":
                lines.append(f"{v}=x[{int(bind[p[1]])}]")
            elif p[0] in MEMORY:
                self.mem.append((p[0], key[1], [q[1] for q in p[2:]]))
                lines.append(f"{v}=look({len(self.mem) - 1},{key[1]},m,part)")
            else:
                lines.append(f"{v}={OPS[p[0]][2].format(*key[1:])}")
            self.names[key] = v
            return v
        for p, b in terms:
            check(p, len(b))
        out = [emit(p, b) for p, b in terms]
        keep = "[" + ",".join(m[1] for m in self.mem) + "]"
        src = "def run(x,m,part):\n " + "\n ".join(lines or ["pass"]) + f"\n return [{','.join(out)}],{keep}"
        env = dict(FN, look=self.look, __builtins__={})
        exec(src, env)                                                                      # noqa: S102  (source built above from the checked tree and the fixed table)
        self.run = env["run"]

    def start(self, B):
        return [{"delay": lambda: [], "leak": lambda: np.zeros(B), "latch": lambda: np.zeros(B), "peak": lambda: np.full(B, -np.inf), "integ": lambda: np.zeros(B)}[o]() for o, _, _ in self.mem]

    def look(self, i, v, m, part):
        """What memory i says when its signal is v now; ``part``: which part of a grid step has passed since the memory was last written."""
        o, _, c = self.mem[i]
        s = m[i]
        if o == "delay":
            if not s:
                return v + 0.0 * np.asarray(v)
            q = max(c[0], 0.0) / self.h - part
            if q <= 0:
                return v
            j, w = int(np.floor(q)), q - np.floor(q)
            at = lambda k: s[max(len(s) - 1 - k, 0)]
            return at(j) * (1 - w) + at(j + 1) * w
        if o == "leak":
            return s + (1 - np.exp(-part * self.h / max(c[0], 1e-3))) * (v - s)
        if o == "latch":
            hi, lo = max(c), min(c)
            return np.where(v > hi, 1.0, np.where(v < lo, 0.0, s))
        return np.maximum(s, v) if o == "peak" else s + part * self.h * v

    def write(self, m, sig, B):
        out = []
        for i, v in enumerate(sig):
            v = np.broadcast_to(np.asarray(v, float), (B,))
            out.append(m[i] + [v] if self.mem[i][0] == "delay" else self.look(i, v, m, 1.0))
        return out


def torch_table():
    import torch as t
    one = lambda x, y: x if t.is_tensor(x) else t.full_like(y, float(x))
    two = lambda f: (lambda a, b: f(one(a, b), one(b, a)) if t.is_tensor(a) or t.is_tensor(b) else a)
    un = lambda f, g: (lambda a: f(a) if t.is_tensor(a) else g(a))
    div = lambda a, b: a / t.where(b.abs() < 1e-3, t.where(b < 0, -1e-3, 1e-3), b)
    return {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": two(div), "neg": lambda a: -a, "abs": un(t.abs, abs), "sq": lambda a: a * a,
            "sqrt": un(lambda a: a.abs().sqrt(), lambda a: abs(a) ** 0.5), "exp": un(lambda a: a.clamp(-30, 10).exp(), lambda a: float(np.exp(np.clip(a, -30, 10)))), "log": un(lambda a: (a.abs() + 1e-4).log(), lambda a: float(np.log(abs(a) + 1e-4))),
            "tanh": un(t.tanh, lambda a: float(np.tanh(a))), "sin": un(t.sin, lambda a: float(np.sin(a))), "cos": un(t.cos, lambda a: float(np.cos(a))), "max": two(t.maximum), "min": two(t.minimum), "relu": un(t.relu, lambda a: max(a, 0.0)),
            "sign": un(t.sign, lambda a: float(np.sign(a))), "inv": un(lambda a: div(t.ones_like(a), a), lambda a: float(_pdiv(1.0, a))), "gt": two(lambda a, b: (a > b).to(b.dtype)), "if": lambda c, a, b: c * a + (1 - c) * b, "gate": lambda c, a: c * a}


def torch_run(p, x, table):
    """A program without memory on torch tensors (update rules of networks)."""
    if p[0] == "s":
        return x[p[1]]
    if p[0] == "k":
        return p[1]
    return table[p[0]](*(torch_run(q, x, table) for q in p[1:]))
