"""Generator of reaction-condition expressions (contract v2.1 section 4).

Each condition is a random BOOL-typed tree drawn under the world's LawBudget (depth <= D, size <= S): a size target
t is drawn uniformly among the feasible sizes in [3, S]; at every node an operator is drawn uniformly among the
productions of the required type for which the remaining size can be split among the children within the
remaining depth, then a split is drawn uniformly among the feasible ones. There is no list of condition kinds:
the shapes are whatever typed trees fit the budget, and their number grows combinatorially with D and S.

Degenerate draws are rejected (recorded per reason): constant-only operator nodes, double negation, operator nodes
that are constant or pass one child through unchanged on a fixed probe bank of realistic cells, near-constant roots
and irrelevant subexpressions (contract 4.4). Draws use ``rng.hash4(np, seed, 1 + r, STREAM_GEN, (PHASE_LAW << 24)
+ i)`` with an explicit counter i per reaction r, so conditions are independent of each other and of every other
generator phase (which use tick 0).
"""
from __future__ import annotations

import functools
from collections import Counter

import numpy as np

from .. import rng
from . import lang
from .budget import LawBudget, budget_of
from .evaluate import cell_fields, bond_degree
from .lang import (ADD, AND, BOOL, CONST, EQ, INT, ITE, LT, MAX, MIN, MUL, NOT, OR, READ, SHR, SUB, INT32_MAX,
                   INT32_MIN, PRODUCTIONS, SIGNATURE)

PHASE_LAW = 18             # generator counter phase (gen.draws uses 1..17); index = (PHASE_LAW << 24) + i
PHASE_LAW_BANK = 19        # probe-bank draws
BANK_SEED = 0x1A3B2C4D     # the probe bank is a fixed function of (K, bond_max, refractory), not of the world seed
BANK_GRIDS = 8
BANK_SIDE = 16
SIZE_MIN = 3               # smallest BOOL tree: CMP(leaf, leaf)
REASONS = ("stack_depth", "const_subtree", "double_negation", "constant_node", "passthrough", "trivial_root",
           "irrelevant")


# ---------------------------------------------------------------- draws
class _Draws:
    """Sequential draws: the i-th call returns hash4(seed, tick, STREAM_GEN, base + i). Values are computed in
    vectorised blocks (a pure function of the counter, so buffering changes no value)."""
    BLOCK = 512

    def __init__(self, seed: int, tick: int, phase: int):
        self.seed = np.uint32(int(seed) & 0xFFFFFFFF)
        self.tick = np.int64(tick)
        self.base = int(phase) << 24
        self.i = 0
        self._buf: list[int] = []
        self._buf_start = 0

    def u32(self) -> int:
        i = self.i
        if i >= (1 << 24):
            raise RuntimeError("law generation exhausted its counter range")
        if not (self._buf_start <= i < self._buf_start + len(self._buf)):
            idx = (np.arange(self.BLOCK, dtype=np.uint64) + np.uint64(self.base + i)).astype(np.uint32)
            self._buf = rng.hash4(np, self.seed, self.tick, rng.STREAM_GEN, idx).tolist()
            self._buf_start = i
        self.i += 1
        return int(self._buf[i - self._buf_start])

    def below(self, n: int) -> int:
        return self.u32() % int(n)

    def between(self, lo: int, hi: int) -> int:
        return int(lo) + self.below(int(hi) - int(lo) + 1)

    def p1024(self, p: int) -> bool:
        return (self.u32() & 1023) < int(p)


# ---------------------------------------------------------------- feasible sizes
@functools.lru_cache(maxsize=None)
def achievable(typ: str, d: int, cap: int) -> frozenset:
    """Sizes n <= cap of trees of type typ with depth <= d."""
    if d <= 0:
        return frozenset()
    out = {1} if typ == INT else set()
    for op in PRODUCTIONS[typ]:
        for split in _splits_all(op, d, cap):
            out.add(1 + sum(split))
    return frozenset(n for n in out if n <= cap)


def _splits_all(op: int, d: int, cap: int):
    kids = SIGNATURE[op][1]
    sets = [sorted(achievable(k, d - 1, cap)) for k in kids]
    if any(not s for s in sets):
        return []
    out = [()]
    for s in sets:
        out = [o + (n,) for o in out for n in s if sum(o) + n + 1 <= cap]
    return out


@functools.lru_cache(maxsize=None)
def feasible_splits(op: int, n: int, d: int) -> tuple:
    """Child-size tuples (lexicographic) summing to n - 1 with each child feasible at depth d - 1."""
    kids = SIGNATURE[op][1]
    sets = [achievable(k, d - 1, n) for k in kids]
    out = [()]
    for i, s in enumerate(sets):
        rest_min = sum(min(achievable(k, d - 1, n), default=10 ** 9) for k in kids[i + 1:])
        out = [o + (m,) for o in out for m in sorted(s) if sum(o) + m + rest_min <= n - 1]
    return tuple(o for o in out if sum(o) == n - 1)


def feasible_sizes(budget: LawBudget) -> list[int]:
    return sorted(n for n in achievable(BOOL, budget.depth_max, budget.size_max) if n >= SIZE_MIN)


# ---------------------------------------------------------------- tree sampling
def _leaf(dr: _Draws, K: int, budget: LawBudget) -> tuple:
    if dr.p1024(budget.p_const_1024):
        m = dr.below(budget.const_bits + 1)
        c = dr.below(1 << m) if m > 0 else 0
        if dr.p1024(budget.p_neg_1024):
            c = -c
        return (CONST, c, ())
    w = budget.family_weights
    u = dr.below(sum(w))
    f = 0
    while u >= w[f]:
        u -= w[f]
        f += 1
    fam = lang.FAMILIES[f]
    nsum = dr.below(2) == 1
    k = dr.below(K) if fam == "matter" else 0
    return (READ, lang.field_index(fam, K, k, nsum), ())


def sample_tree(dr: _Draws, typ: str, n: int, d: int, K: int, budget: LawBudget) -> tuple:
    """A tree of type typ with exactly n nodes and depth <= d (n must be feasible)."""
    if n == 1:
        assert typ == INT
        return _leaf(dr, K, budget)
    ops = [op for op in PRODUCTIONS[typ] if feasible_splits(op, n, d)]
    if not ops:
        raise AssertionError(f"infeasible size {n} for {typ} at depth {d}")
    op = ops[dr.below(len(ops))]
    splits = feasible_splits(op, n, d)
    split = splits[dr.below(len(splits))]
    arg = dr.between(1, budget.shift_max) if op == SHR else 0
    kids = tuple(sample_tree(dr, kt, m, d - 1, K, budget) for kt, m in zip(SIGNATURE[op][1], split))
    return (op, arg, kids)


# ---------------------------------------------------------------- probe bank
@functools.lru_cache(maxsize=16)
def probe_bank(K: int, bond_max: int = 4, refractory: int = 3) -> np.ndarray:
    """Fixed bank of realistic cells, int32[F, BANK_GRIDS * BANK_SIDE**2] (contract 4.4): per grid a density, a
    heat level and gradient with noise and rare hot spots, sparse matter (1..12 units), excitation states on 1/4 of
    matter cells, bonds on 1/4 of the edges between matter cells; neighbour sums computed on each grid."""
    G, H = BANK_GRIDS, BANK_SIDE
    n_draw = G * (8 + H * H * (4 + K) + H * H * 2 + H * H * 4)
    idx = (np.arange(n_draw, dtype=np.uint64) + np.uint64(PHASE_LAW_BANK << 24)).astype(np.uint32)
    h = rng.hash4(np, np.uint32(BANK_SEED), np.int64(K * 65536 + bond_max * 256 + refractory), rng.STREAM_GEN,
                  idx).astype(np.int64)
    pos = [0]

    def take(shape):
        n = int(np.prod(shape))
        out = h[pos[0]:pos[0] + n].reshape(shape)
        pos[0] += n
        return out

    cols = []
    for _g in range(G):
        gd = take((8,))
        density = (1, 2, 4)[gd[0] % 3]                       # per-species presence probability density / 8
        base = gd[1] % 385
        slope = gd[2] % 17
        cell = take((H, H, 4 + K))
        x = np.arange(H)[None, :]
        heat = base + slope * x + (cell[..., 0] % 64) + np.where(cell[..., 1] % 32 == 0, 128 + cell[..., 2] % 384, 0)
        empty = cell[..., 3] % 8 == 0
        u = cell[..., 4:]
        present = (u % 8) < density
        amount = 1 + (u >> 8) % 12
        matter = np.where(present & ~empty[..., None], amount, 0)
        holds = matter.sum(-1) > 0
        ex_draw = take((H, H, 2))
        excite = np.where(holds & (ex_draw[..., 0] % 4 == 0), -refractory + ex_draw[..., 1] % (refractory + 2), 0)
        bd = take((H, H, 2, 2))
        bonded = (bd[..., 0] % 4 == 0)
        strength = 1 + bd[..., 1] % bond_max
        bond = np.where(bonded, strength, 0)
        # bonds only between two matter cells, never across the border
        east_ok = np.zeros((H, H), bool)
        east_ok[:, :-1] = holds[:, :-1] & holds[:, 1:]
        south_ok = np.zeros((H, H), bool)
        south_ok[:-1, :] = holds[:-1, :] & holds[1:, :]
        bond[..., 0] = np.where(east_ok, bond[..., 0], 0)
        bond[..., 1] = np.where(south_ok, bond[..., 1], 0)
        deg = bond_degree(np, bond.astype(np.int32))
        f = cell_fields(np, heat.astype(np.int32), excite.astype(np.int32), deg,
                        np.moveaxis(matter, -1, 0).astype(np.int32))
        cols.append(f.reshape(f.shape[0], -1))
    out = np.concatenate(cols, axis=1).astype(np.int32)
    out.setflags(write=False)
    return out


# ---------------------------------------------------------------- degeneracy checks
def _apply(op, arg, v):
    if op == ADD:
        return np.clip(v[0] + v[1], INT32_MIN, INT32_MAX)
    if op == SUB:
        return np.clip(v[0] - v[1], INT32_MIN, INT32_MAX)
    if op == MUL:
        return np.clip(v[0] * v[1], INT32_MIN, INT32_MAX)
    if op == MIN:
        return np.minimum(v[0], v[1])
    if op == MAX:
        return np.maximum(v[0], v[1])
    if op == SHR:
        return v[0] >> arg
    if op == LT:
        return (v[0] < v[1]).astype(np.int64)
    if op == EQ:
        return (v[0] == v[1]).astype(np.int64)
    if op == AND:
        return ((v[0] != 0) & (v[1] != 0)).astype(np.int64)
    if op == OR:
        return ((v[0] != 0) | (v[1] != 0)).astype(np.int64)
    if op == NOT:
        return (v[0] == 0).astype(np.int64)
    if op == ITE:
        return np.where(v[0] != 0, v[1], v[2])
    raise ValueError(op)


def _flatten(t):
    """Postorder node list [(op, arg, child ids)], parent ids."""
    nodes, parent = [], []

    def rec(n):
        ids = [rec(c) for c in n[2]]
        nodes.append((n[0], n[1], ids))
        parent.append(-1)
        me = len(nodes) - 1
        for i in ids:
            parent[i] = me
        return me

    rec(t)
    return nodes, parent


def check_tree(t, bank64: np.ndarray, budget: LawBudget) -> str | None:
    """None if t is acceptable, else the first failed reason in REASONS order."""
    if lang.tree_stack_need(t) > lang.machine_slots(budget.size_max, budget.stack_max):
        return "stack_depth"
    nodes, parent = _flatten(t)
    for op, arg, ids in nodes:
        if ids and all(nodes[i][0] == CONST for i in ids):
            return "const_subtree"
        if op == NOT and nodes[ids[0]][0] == NOT:
            return "double_negation"
    ncell = bank64.shape[1]
    vals = []
    for op, arg, ids in nodes:
        if op == CONST:
            vals.append(np.full(ncell, arg, dtype=np.int64))
        elif op == READ:
            vals.append(bank64[arg])
        else:
            vals.append(_apply(op, arg, [vals[i] for i in ids]))
    for (op, arg, ids), v in zip(nodes, vals):
        if not ids:
            continue
        if np.all(v == v[0]):
            return "constant_node"
    for (op, arg, ids), v in zip(nodes, vals):
        if ids and any(np.array_equal(v, vals[i]) for i in ids):
            return "passthrough"
    root = len(nodes) - 1
    q = budget.nontrivial_1024
    frac = int(np.count_nonzero(vals[root])) * 1024
    if frac < q * ncell or frac > (1024 - q) * ncell:
        return "trivial_root"
    shifts = (ncell // 2 + 7, ncell // 3 + 11)
    for i, (op, arg, ids) in enumerate(nodes[:-1]):
        if op == CONST:
            delta = (abs(arg) >> 1) + 1
            alts = [np.full(ncell, arg - delta, dtype=np.int64), np.full(ncell, arg + delta, dtype=np.int64)]
        else:
            alts = [np.roll(vals[i], s) for s in shifts]
        if not any(_changes_root(nodes, parent, vals, i, a) for a in alts):
            return "irrelevant"
    return None


def _changes_root(nodes, parent, vals, i, new):
    cur, cv = i, new
    while parent[cur] != -1:
        p = parent[cur]
        op, arg, ids = nodes[p]
        cv = _apply(op, arg, [cv if j == cur else vals[j] for j in ids])
        cur = p
    return not np.array_equal(cv, vals[cur])


# ---------------------------------------------------------------- generation
def _fallback(K: int, bank64: np.ndarray) -> tuple:
    med = int(np.median(bank64[lang.F_HEAT]))
    return (LT, 0, ((READ, lang.F_HEAT, ()), (CONST, med, ())))


def generate_condition(seed: int, r: int, K: int, budget: LawBudget, bank64: np.ndarray):
    """(tree, info) for reaction r of the world with this seed."""
    dr = _Draws(seed, 1 + int(r), PHASE_LAW)
    sizes = feasible_sizes(budget)
    target = sizes[dr.below(len(sizes))]
    reasons: Counter = Counter()
    attempts = 0
    for t in [s for s in sizes if s <= target][::-1]:
        for _ in range(budget.max_tries):
            attempts += 1
            tree = sample_tree(dr, BOOL, t, budget.depth_max, K, budget)
            why = check_tree(tree, bank64, budget)
            if why is None:
                return tree, {"target": target, "size": t, "depth": lang.depth(tree), "attempts": attempts,
                              "rejections": dict(reasons), "fallback": False}
            reasons[why] += 1
    tree = _fallback(K, bank64)
    return tree, {"target": target, "size": lang.size(tree), "depth": lang.depth(tree), "attempts": attempts,
                  "rejections": dict(reasons), "fallback": True}


def _bank_args(cfg):
    m2 = getattr(cfg, "m2", None)
    bond_max = int(getattr(m2, "bond_max", 4)) if m2 is not None else 4
    rr = getattr(m2, "ex_refractory_range", (1, 3)) if m2 is not None else (1, 3)
    return bond_max, int(rr[1])


def generate_with_info(cfg, seed: int, n_reactions: int, budget: LawBudget | None = None):
    """(bytecode int32[n_reactions, L], info). ``info["conditions"][r]`` holds target size, accepted size and
    depth, attempts and rejection counts per reason; ``info["rejection_rate"]`` = rejected / attempted draws."""
    budget = budget_of(cfg) if budget is None else budget
    K = int(cfg.chemistry.n_species)
    bank64 = probe_bank(K, *_bank_args(cfg)).astype(np.int64)
    L = budget.length
    out = np.zeros((int(n_reactions), L), dtype=np.int32)
    infos = []
    for r in range(int(n_reactions)):
        tree, info = generate_condition(seed, r, K, budget, bank64)
        out[r] = lang.encode(tree, L)
        infos.append(info)
    att = sum(i["attempts"] for i in infos)
    rej = sum(sum(i["rejections"].values()) for i in infos)
    tot = Counter()
    for i in infos:
        tot.update(i["rejections"])
    return out, {"conditions": infos, "attempts": att, "rejected": rej,
                 "rejection_rate": (rej / att) if att else 0.0, "rejections": dict(tot),
                 "fallbacks": sum(int(i["fallback"]) for i in infos)}


def generate(cfg, seed: int, n_reactions: int, budget: LawBudget | None = None) -> np.ndarray:
    """Condition bytecode int32[n_reactions, L] for the world (cfg, seed); deterministic, independent per reaction
    (condition r depends only on (seed, r, K, budget, bank)). A v2 world with ``law_conditions = False`` stores
    all-NOP rows instead (``empty``)."""
    return generate_with_info(cfg, seed, n_reactions, budget)[0]


def empty(n_reactions: int, L: int) -> np.ndarray:
    """All-NOP rows: 'no condition' (always true), used when law_conditions is off and for batched padding."""
    return np.zeros((int(n_reactions), int(L)), dtype=np.int32)
