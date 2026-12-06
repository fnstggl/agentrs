"""Reference (numpy) evaluation of law expressions and the per-cell field builder (contract v2.1 sections 2-3).

* ``eval_np``: the obviously-correct reference. It decodes each program into its typed tree and evaluates the tree
  recursively on int64 arrays, clipping to int32 after every arithmetic node.
* ``eval_np_machine``: a literal transcription of the total stack machine (contract 3.3) that ``eval_jax``
  implements; it is defined for ANY int32 words (reserved opcodes, underflow, overflow, out-of-range arguments).
  On well-formed programs it equals ``eval_np``; on arbitrary words it equals ``eval_jax`` (tested).
* ``cell_fields`` / ``bond_degree``: the field-major per-cell input vector [F, H, W] (numpy or jax.numpy).
"""
from __future__ import annotations

import numpy as np

from . import lang
from .lang import (ADD, AND, CONST, EQ, ITE, LT, MAX, MIN, MUL, NOT, OR, READ, SHR, SUB, INT32_MAX, INT32_MIN)

I64 = np.int64


def _sat(v):
    return np.clip(v, INT32_MIN, INT32_MAX)


# ---------------------------------------------------------------- fields
def _is_numpy(xp) -> bool:
    return getattr(xp, "__name__", "") == "numpy"


def sat_add(xp, a, b):
    """int32 saturating addition, identical on numpy and jax.numpy (numpy: exact int64 then clip; jax: int32 with
    the two's-complement overflow test, no int64 needed)."""
    if _is_numpy(xp):
        return _sat(np.asarray(a, I64) + np.asarray(b, I64)).astype(np.int32)
    a = xp.asarray(a, xp.int32)
    b = xp.asarray(b, xp.int32)
    r = a + b
    over = ((a ^ r) & (b ^ r)) < 0
    return xp.where(over, xp.where(a < 0, xp.int32(INT32_MIN), xp.int32(INT32_MAX)), r)


def _shift_planes(xp, v):
    """The four neighbour values (N, E, S, W) of every cell of v[..., H, W], 0 outside the grid."""
    pad = [(0, 0)] * (v.ndim - 2) + [(1, 1), (1, 1)]
    p = xp.pad(v, pad)
    n = p[..., :-2, 1:-1]
    s = p[..., 2:, 1:-1]
    w = p[..., 1:-1, :-2]
    e = p[..., 1:-1, 2:]
    return n, e, s, w


def neighbour_sum(xp, v):
    """((N + E) + S) + W with saturating int32 additions, 0 outside the grid (contract 2.2)."""
    n, e, s, w = _shift_planes(xp, v)
    return sat_add(xp, sat_add(xp, sat_add(xp, n, e), s), w)


def bond_degree(xp, cell_bond):
    """deg(c) = sum of the strengths of c's bonds (contract v2 3.1): own east + own south + west neighbour's east +
    north neighbour's south (saturating, in that order). cell_bond: int32[..., H, W, 2] -> int32[..., H, W]."""
    east = cell_bond[..., 0]
    south = cell_bond[..., 1]
    pad = [(0, 0)] * (east.ndim - 2) + [(1, 1), (1, 1)]
    pe = xp.pad(east, pad)
    ps = xp.pad(south, pad)
    west_e = pe[..., 1:-1, :-2]
    north_s = ps[..., :-2, 1:-1]
    return sat_add(xp, sat_add(xp, sat_add(xp, east, south), west_e), north_s)


def cell_fields(xp, heat, excite, deg, matter_planes):
    """The field-major input of the condition evaluator: int32[F, ..., H, W], F = 2 (3 + K), rows in the order
    heat, excite, bond degree, matter[0..K-1], then the 4-neighbour sums of those rows in the same order.
    ``matter_planes`` is species-major int32[K, ..., H, W] (ref callers pass ``np.moveaxis(matter, -1, 0)``)."""
    local = xp.concatenate([xp.asarray(heat, xp.int32)[None], xp.asarray(excite, xp.int32)[None],
                            xp.asarray(deg, xp.int32)[None], xp.asarray(matter_planes, xp.int32)], axis=0)
    return xp.concatenate([local, neighbour_sum(xp, local)], axis=0)


# ---------------------------------------------------------------- reference tree evaluation
def eval_tree(t, fields64):
    """Value of tree t (int64 array over the cells, always within int32; booleans are 0/1)."""
    op, arg, ch = t
    if op == CONST:
        return np.full(fields64.shape[1:], arg, dtype=I64)
    if op == READ:
        return fields64[arg]
    v = [eval_tree(c, fields64) for c in ch]
    if op == ADD:
        return _sat(v[0] + v[1])
    if op == SUB:
        return _sat(v[0] - v[1])
    if op == MUL:
        return _sat(v[0] * v[1])            # |int32 * int32| <= 2**62: exact in int64
    if op == MIN:
        return np.minimum(v[0], v[1])
    if op == MAX:
        return np.maximum(v[0], v[1])
    if op == SHR:
        return v[0] >> arg                  # arithmetic shift = floor(x / 2**arg)
    if op == LT:
        return (v[0] < v[1]).astype(I64)
    if op == EQ:
        return (v[0] == v[1]).astype(I64)
    if op == AND:
        return ((v[0] != 0) & (v[1] != 0)).astype(I64)
    if op == OR:
        return ((v[0] != 0) | (v[1] != 0)).astype(I64)
    if op == NOT:
        return (v[0] == 0).astype(I64)
    if op == ITE:
        return np.where(v[0] != 0, v[1], v[2])
    raise ValueError(f"opcode {op}")


def _fields_k(fields) -> int:
    F = int(fields.shape[0])
    if F % 2 or F < 6:
        raise ValueError(f"field array has {F} rows; expected 2 * (3 + K)")
    return F // 2 - 3


def eval_np(bytecode, fields):
    """Reference evaluation. bytecode int32[L] or int32[R, L]; fields int32[F, *cells] (``cell_fields``).
    Returns int32[*cells] or int32[R, *cells] (conditions: 0/1; the empty program gives 1 = no condition)."""
    b = np.asarray(bytecode)
    f64 = np.asarray(fields).astype(I64)
    K = _fields_k(f64)
    if b.ndim == 1:
        t = lang.decode(b, K)
        if t is None:
            return np.ones(f64.shape[1:], dtype=np.int32)
        return eval_tree(t, f64).astype(np.int32)
    return np.stack([eval_np(row, fields) for row in b.reshape(-1, b.shape[-1])]).reshape(
        b.shape[:-1] + f64.shape[1:])


# ---------------------------------------------------------------- the total stack machine (mirror of eval_jax)
machine_slots = lang.machine_slots


def eval_np_machine(bytecode, fields, stack_max: int = lang.DEFAULT_STACK_MAX):
    """The contract 3.3 machine, literally: any int32 words, stack of M slots, top first, zero-filled."""
    b = np.asarray(bytecode)
    if b.ndim > 1:
        return np.stack([eval_np_machine(row, fields, stack_max) for row in b.reshape(-1, b.shape[-1])]).reshape(
            b.shape[:-1] + np.asarray(fields).shape[1:])
    f64 = np.asarray(fields).astype(I64)
    F = f64.shape[0]
    L = b.shape[0]
    M = machine_slots(L, stack_max)
    zero = np.zeros(f64.shape[1:], dtype=I64)
    stack = [zero.copy() for _ in range(M)]
    sp = 0
    for w in b.astype(np.int32):
        w = int(w)
        op, arg = w & 31, w >> 5
        if op >= lang.N_OPS:
            op = lang.NOP
        if op == lang.NOP:
            continue
        s0, s1, s2 = stack[0], stack[1], stack[2]
        if op == CONST:
            res = np.full(zero.shape, arg, dtype=I64)
        elif op == READ:
            res = f64[min(max(arg, 0), F - 1)]
        elif op == ADD:
            res = _sat(s1 + s0)
        elif op == SUB:
            res = _sat(s1 - s0)
        elif op == MUL:
            res = _sat(s1 * s0)
        elif op == MIN:
            res = np.minimum(s1, s0)
        elif op == MAX:
            res = np.maximum(s1, s0)
        elif op == SHR:
            res = s0 >> min(max(arg, 0), 31)
        elif op == LT:
            res = (s1 < s0).astype(I64)
        elif op == EQ:
            res = (s1 == s0).astype(I64)
        elif op == AND:
            res = ((s1 != 0) & (s0 != 0)).astype(I64)
        elif op == OR:
            res = ((s1 != 0) | (s0 != 0)).astype(I64)
        elif op == NOT:
            res = (s0 == 0).astype(I64)
        elif op == ITE:
            res = np.where(s2 != 0, s1, s0)
        else:
            raise AssertionError(op)
        pops = int(lang.POPS[op])
        rest = stack[pops:] + [zero.copy() for _ in range(pops)]   # pop, zeros shift in at the bottom
        stack = [res] + rest[:M - 1]                                # push (an overflowing push drops the bottom)
        sp = min(max(sp - pops, 0) + 1, M)
    out = stack[0] if sp >= 1 else np.ones(zero.shape, dtype=I64)
    return out.astype(np.int32)
