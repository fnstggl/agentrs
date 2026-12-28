"""A small CPU kernel design language. No arbitrary source or task labels in a plan."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from time import perf_counter_ns as clock

import numpy as np


@dataclass(frozen=True)
class Task:
    dims: tuple[int, ...]
    layout: str

    def __post_init__(self):
        if not (4 <= len(self.dims) <= 7 and len(self.layout) == len(self.dims) - 1
                and set(self.layout) <= set("CFS")
                and all(type(x) is int and 1 <= x <= 256 for x in self.dims)):
            raise ValueError("invalid task")

    def inputs(self, seed):
        rng = np.random.default_rng(seed)
        out = []
        for m, n, order in zip(self.dims, self.dims[1:], self.layout):
            a = rng.standard_normal((m, n), dtype=np.float32) / np.float32(m**0.5)
            if order == "S":
                b = np.empty((m, n * 2), dtype=np.float32)
                b[:, 1::2] = np.nan
                b[:, ::2] = a
                a = b[:, ::2]
            elif order == "F":
                a = np.asfortranarray(a)
            out.append(a)
        return out


@lru_cache(None)
def programs(lo, hi):
    """All ordered binary trees. A transposed multiply returns (B.T @ A.T).T."""
    if hi == lo + 1:
        return (lo,)
    return tuple((a, b, t) for k in range(lo + 1, hi)
                 for a, b, t in product(programs(lo, k), programs(k, hi), (0, 1)))


def lower(tree, count):
    """Reject malformed plans, extra/missing factors and reordered products."""
    code, leaves = [], []

    def visit(node, depth):
        if depth > count:
            raise ValueError("excess depth")
        if type(node) in (list, tuple) and len(node) == 2 and node[0] == "pack" and type(node[1]) is int:
            leaves.append(node[1])
            code.append((node[1], -1, 0))
            return count + len(code) - 1
        if type(node) is int:
            leaves.append(node)
            return node
        if (type(node) not in (list, tuple) or len(node) != 3
                or type(node[2]) is not int or node[2] not in (0, 1)):
            raise ValueError("bad instruction")
        i, j = visit(node[0], depth + 1), visit(node[1], depth + 1)
        code.append((i, j, node[2]))
        return count + len(code) - 1

    visit(tree, 0)
    if leaves != list(range(count)):
        raise ValueError("not an ordered contraction")
    return tuple(code)


def execute(code, arrays):
    regs = list(arrays)
    for i, j, t in code:
        if j == -1:
            regs.append(np.ascontiguousarray(regs[i]))
            continue
        a, b = regs[i], regs[j]
        regs.append((b.T @ a.T).T if t else a @ b)
    # The deployment consumer expects the same output layout in every arm.
    return np.ascontiguousarray(regs[-1])


def reference(arrays):
    v = arrays[0].astype(np.float64)
    for b in arrays[1:]:
        v = v @ b.astype(np.float64)
    return v


def check(y, expected):
    if (y.shape != expected.shape or y.dtype != np.float32 or not y.flags.c_contiguous
            or not np.isfinite(y).all() or not np.isfinite(expected).all()
            or not np.allclose(y, expected, atol=3e-5, rtol=2e-4)):
        raise ValueError("incorrect result")


def features(task, code):
    """Generic, supplied cost features. No timing or expected winner in these."""
    shapes = [(m, n, s) for m, n, s in zip(task.dims, task.dims[1:], task.layout)]
    flops, traffic, strided, out, skinny, tails, flips, peak = [0] * 8
    copies = 0
    for i, j, t in code:
        m, k, a = shapes[i]
        if j == -1:
            shapes.append((m, k, "C"))
            copies += m * k
            traffic += 2 * m * k
            continue
        k2, n, b = shapes[j]
        assert k == k2
        work = 2 * m * k * n
        flops += work
        traffic += m * k + k * n + m * n
        strided += m * k * (a == "S") + k * n * (b == "S")
        out += m * n
        skinny += work * (min(m, k, n) <= 24)
        tails += work * bool((n if not t else m) % 16)
        flips += t
        peak = max(peak, m * n)
        shapes.append((m, n, "F" if t else "C"))
    return [1, np.log1p(flops), np.log1p(traffic), np.log1p(strided),
            np.log1p(out), skinny / flops, tails / flops, flips, np.log1p(peak),
            code[-1][-1], len(code), np.log1p(copies)]


def measure(fn, expected, repeats=3):
    """Validate outside timing. Each measurement is one paid probe including warmup."""
    check(fn(), expected)
    samples = []
    for _ in range(repeats):
        start = clock()
        for _ in range(4):
            y = fn()
        samples.append((clock() - start) / 4)
        check(y, expected)
    return float(np.median(samples))


def pack(tree, index):
    if type(tree) is int:
        return ("pack", index) if tree == index else tree
    return (pack(tree[0], index), pack(tree[1], index), tree[2])


def dynamic(task):
    """Standalone O(n^3) baseline. No enumeration or benchmark timing needed."""
    d = task.dims
    n = len(d) - 1
    tab = {(i, i+1): (0, i) for i in range(n)}
    for size in range(2, n+1):
        for lo in range(n+1-size):
            hi = lo + size
            tab[lo, hi] = min(((tab[lo, k][0] + tab[k, hi][0] + d[lo]*d[k]*d[hi],
                                (tab[lo, k][1], tab[k, hi][1], 0))
                               for k in range(lo+1, hi)), key=lambda t: t[0])
    tree = tab[0, n][1]
    return tree, pack(tree, task.layout.index("S")) if "S" in task.layout else tree


class Space:
    def __init__(self, task):
        self.task = task
        base = programs(0, len(task.layout))
        self.trees = base
        if "S" in task.layout:
            self.trees += tuple(pack(t, task.layout.index("S")) for t in base)
        self.code = [lower(t, len(task.layout)) for t in self.trees]
        self.x = np.array([features(task, c) for c in self.code])
        # Same scalar multiply minimum as classical matrix chain DP. Preplanned
        # baseline uses ordinary products and no replanning inside timed calls.
        self.dp = base.index(dynamic(task)[0])
        self.packed_dp = self.dp + len(base) if "S" in task.layout else self.dp


class Bench:
    """Only the host has the input buffers and the measurement function."""
    def __init__(self, space, seed):
        self.space = space
        self.data = space.task.inputs(seed)
        self.expected = reference(self.data)

    def buy(self, i):
        if type(i) is not int or not 0 <= i < len(self.space.code):
            raise ValueError("invalid probe")
        return measure(lambda: execute(self.space.code[i], self.data), self.expected)
