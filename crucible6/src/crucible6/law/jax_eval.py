"""Batched evaluation of law expressions in JAX (contract v2.1 section 3.3).

``eval_jax(bytecode, fields, stack_max)`` runs the total stack machine over the L words: a fixed-length loop,
unrolled at trace time, vectorised over every cell, with the stack held top-first as M planes
(M = max(3, min(stack_max, (2L + 1) // 3))). Each step computes every opcode's result branch-free and selects by
opcode; the stack shift is a select among four static slices (push / unary / binary / ternary), so there is no
data-dependent control flow, no gather on the stack and no int64 (exact with and without ``jax_enable_x64``).
jit- and vmap-compatible: bytecode int32[..., L] (leading axes, e.g. reactions, are vmapped), fields int32[F, *cells];
L, F, the cell shape and stack_max are static.

Why unrolled, not ``lax.scan``: XLA then fuses the whole program into one elementwise loop over the cells and nothing
is materialised between steps. Measured alternatives (64 worlds x 8 conditions, 32 x 32): a per-step scan, a scan
over unrolled chunks, optimization barriers between chunks and a hoisted READ gather were each 10-500x slower,
because every step (or chunk boundary) then writes all M stack planes and every intermediate to memory.
"""
from __future__ import annotations

from . import lang
from .lang import (AND, EQ, LT, MIN, NOP, NOT, OR, SUB, INT32_MAX, INT32_MIN, DEFAULT_STACK_MAX, machine_slots)

# float32 product magnitude above which an int32 product certainly overflows (contract 2.3): with float32 inputs
# and product each rounded (relative error <= 3 * 2**-24 overall) a product below this is certainly < 2**32 and one
# above it is certainly > 2**31, so the wrapped int32 product's sign settles the remaining band exactly.
_MUL_BIG = float(2 ** 31 + 2 ** 21)


def _jnp():
    import jax.numpy as jnp
    return jnp


def sat_mul_i32(a, b):
    """int32 saturating multiplication without int64 or division."""
    jnp = _jnp()
    r = a * b                                            # two's-complement wrapping product
    neg = (a < 0) != (b < 0)
    nonzero = (a != 0) & (b != 0)
    big = jnp.abs(a.astype(jnp.float32) * b.astype(jnp.float32)) > jnp.float32(_MUL_BIG)
    over = nonzero & (big | ((r < 0) != neg) | (r == 0))
    return jnp.where(over, jnp.where(neg, jnp.int32(INT32_MIN), jnp.int32(INT32_MAX)), r)


def sat_add_i32(a, b):
    jnp = _jnp()
    r = a + b
    over = ((a ^ r) & (b ^ r)) < 0
    return jnp.where(over, jnp.where(a < 0, jnp.int32(INT32_MIN), jnp.int32(INT32_MAX)), r)


def sat_sub_i32(a, b):
    jnp = _jnp()
    r = a - b
    over = ((a ^ b) & (a ^ r)) < 0
    return jnp.where(over, jnp.where(a < 0, jnp.int32(INT32_MIN), jnp.int32(INT32_MAX)), r)


# per-opcode tables (index = opcode after mapping reserved opcodes to NOP)
#   class: 0 NOP, 1 CONST, 2 READ, 3 ADD/SUB, 4 MUL, 5 MIN/MAX, 6 SHR, 7 boolean (LT EQ AND OR NOT), 8 ITE
_CLASS = (0, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 7, 7, 7, 8)
#   boolean truth tables over idx = 2a + b, with (a, b) = (x < y, x == y) for LT / EQ and (x != 0, y != 0) for
#   AND / OR / NOT (NOT uses only y): result = (table >> idx) & 1
_TRUTH = {LT: 0b1100, EQ: 0b1010, AND: 0b1000, OR: 0b1110, NOT: 0b0101}


def _eval_one(words, x, stack_max=DEFAULT_STACK_MAX):
    """One program int32[L] over x int32[F, N] -> int32[N].

    Two exact static bounds skip dead stack work without changing any result, for any words: before step i only
    slots 0..i-1 can be nonzero (each step pushes at most one value), and after step i a slot j > 2 (L - 1 - i) can
    never reach the top again (each step lifts a value by at most two slots), so it is not computed. A NOP shifts
    like a unary operator whose result is the old top. Per step the opcode results are grouped into 9 classes:
    ADD/SUB share one saturating adder (x - y = x + ~y + 1, overflow iff both addends share a sign the result lacks),
    MIN/MAX share one select, and the five boolean opcodes share one 4-entry truth-table lookup."""
    from jax import lax
    jnp = _jnp()
    L = words.shape[0]
    F, N = x.shape
    M = machine_slots(L, stack_max)
    words = words.astype(jnp.int32)
    ops = words & jnp.int32(31)
    ops = jnp.where(ops >= lang.N_OPS, jnp.int32(NOP), ops)
    args = words >> jnp.int32(5)
    pops_all = jnp.asarray(lang.POPS, dtype=jnp.int32)[ops]
    shift_all = jnp.where(ops == NOP, 1, pops_all)
    cls_all = jnp.asarray(_CLASS, dtype=jnp.int32)[ops]
    truth_all = jnp.asarray([_TRUTH.get(o, 0) for o in range(lang.N_OPS)], dtype=jnp.int32)[ops]
    is_sub_all = (ops == SUB).astype(jnp.int32)
    is_min_all = ops == MIN
    is_cmp_all = (ops == LT) | (ops == EQ)
    zero = jnp.zeros((N,), jnp.int32)
    one = jnp.int32(1)
    i32min, i32max = jnp.int32(INT32_MIN), jnp.int32(INT32_MAX)
    st = [zero] * M                      # top first; entries beyond the live range stay the shared zero plane
    sp = jnp.int32(0)
    for i in range(L):
        op, arg, cls = ops[i], args[i], cls_all[i]
        live = min(i, M)                 # slots that may be nonzero before step i
        ext = [st[j] if j < live else zero for j in range(M)] + [zero, zero, zero]
        s0, s1, s2 = ext[0], ext[1], ext[2]
        # ADD / SUB: r = s1 + y + c with (y, c) = (s0, 0) or (~s0, 1)
        c = is_sub_all[i]
        y = jnp.where(c != 0, ~s0, s0)
        r = s1 + y + c
        addsub = jnp.where(((s1 ^ r) & (y ^ r)) < 0, jnp.where(s1 < 0, i32min, i32max), r)
        lt = s1 < s0
        minmax = jnp.where(lt == is_min_all[i], s1, s0)
        a = jnp.where(is_cmp_all[i], lt, s1 != 0).astype(jnp.int32)
        b = jnp.where(is_cmp_all[i], s1 == s0, s0 != 0).astype(jnp.int32)
        boolean = (truth_all[i] >> (2 * a + b)) & one
        read = lax.dynamic_index_in_dim(x, jnp.clip(arg, 0, F - 1), axis=0, keepdims=False)
        res = jnp.where(s2 != 0, s1, s0)                  # class 8: ITE
        for code, val in ((7, boolean), (6, s0 >> jnp.clip(arg, 0, 31)), (5, minmax), (4, sat_mul_i32(s1, s0)),
                          (3, addsub), (2, read), (1, jnp.broadcast_to(arg, (N,))), (0, s0)):
            res = jnp.where(cls == code, val, res)
        shift = shift_all[i]
        keep = min(i + 1, M, 2 * (L - 1 - i) + 1)        # slots worth computing after step i
        new = [res]
        for j in range(1, keep):
            new.append(jnp.where(shift == 0, ext[j - 1],
                                 jnp.where(shift == 1, ext[j], jnp.where(shift == 2, ext[j + 1], ext[j + 2]))))
        st = new + [zero] * (M - keep)
        sp = jnp.where(op == NOP, sp, jnp.minimum(jnp.maximum(sp - pops_all[i], 0) + one, jnp.int32(M)))
    return jnp.where(sp >= 1, st[0], one)


def eval_jax(bytecode, fields, stack_max: int = DEFAULT_STACK_MAX):
    """Batched evaluation: bytecode int32[..., L], fields int32[F, *cells] -> int32[..., *cells]. Equal to
    ``eval_np`` on every well-formed program within the stack bound and to ``eval_np_machine`` (same stack_max) on
    arbitrary words. ``stack_max`` must be a Python int (static); pass the world's ``LawBudget.stack_max``."""
    import jax
    jnp = _jnp()
    b = jnp.asarray(bytecode, jnp.int32)
    f = jnp.asarray(fields, jnp.int32)
    cells = f.shape[1:]
    x = f.reshape(f.shape[0], -1)

    def fn(w, xx):
        return _eval_one(w, xx, int(stack_max))

    for _ in range(b.ndim - 1):
        fn = jax.vmap(fn, in_axes=(0, None))
    out = fn(b, x)
    return out.reshape(b.shape[:-1] + tuple(cells))


_JIT = {}


def eval_jax_jit(bytecode, fields, stack_max: int = DEFAULT_STACK_MAX):
    """``jax.jit(eval_jax)`` with stack_max static (cached)."""
    import jax
    if "f" not in _JIT:
        _JIT["f"] = jax.jit(eval_jax, static_argnums=(2,))
    return _JIT["f"](bytecode, fields, int(stack_max))


def conditions_jax(bytecode, fields, stack_max: int = DEFAULT_STACK_MAX):
    """bool[R, *cells]: condition r holds in a cell (value != 0); the reaction gate of contract 1.2."""
    return eval_jax(bytecode, fields, stack_max) != 0


__all__ = ["eval_jax", "eval_jax_jit", "conditions_jax", "sat_add_i32", "sat_sub_i32", "sat_mul_i32"]
