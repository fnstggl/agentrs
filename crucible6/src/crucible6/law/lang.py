"""The law-expression language: types, opcodes, field layout, postfix bytecode, typed validation, pretty-printing
(contract v2.1 sections 2-3).

Trees are nested tuples ``(op, arg, children)``; leaves have ``children == ()``. A program is the postorder
serialisation of a BOOL-typed tree: one int32 word per node, ``word = op + 32 * arg`` (so ``op = word & 31`` and
``arg = word >> 5`` with an arithmetic shift), padded with NOP words (0) to the fixed length L.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- types
INT, BOOL = "I", "B"

# ---------------------------------------------------------------- opcodes (5 bits; 15..31 reserved = NOP on the machine)
NOP, CONST, READ, ADD, SUB, MUL, MIN, MAX, SHR, LT, EQ, AND, OR, NOT, ITE = range(15)
N_OPS = 15
OP_BITS = 5
OP_MASK = (1 << OP_BITS) - 1
ARG_LIMIT = 1 << 26                  # |arg| < 2**26 always fits in the int32 word

OP_NAMES = ("NOP", "CONST", "READ", "ADD", "SUB", "MUL", "MIN", "MAX", "SHR", "LT", "EQ", "AND", "OR", "NOT", "ITE")
# (result type, operand types) per opcode; NOP has none
SIGNATURE = {
    CONST: (INT, ()), READ: (INT, ()),
    ADD: (INT, (INT, INT)), SUB: (INT, (INT, INT)), MUL: (INT, (INT, INT)),
    MIN: (INT, (INT, INT)), MAX: (INT, (INT, INT)), SHR: (INT, (INT,)),
    LT: (BOOL, (INT, INT)), EQ: (BOOL, (INT, INT)),
    AND: (BOOL, (BOOL, BOOL)), OR: (BOOL, (BOOL, BOOL)), NOT: (BOOL, (BOOL,)),
    ITE: (INT, (BOOL, INT, INT)),
}
# stack effect on the machine (pops, pushes); index = opcode, reserved opcodes behave as NOP
POPS = np.array([0, 0, 0, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 1, 3] + [0] * (32 - N_OPS), dtype=np.int32)
PUSHES = np.array([0] + [1] * (N_OPS - 1) + [0] * (32 - N_OPS), dtype=np.int32)
COMMUTATIVE = frozenset({ADD, MUL, MIN, MAX, EQ, AND, OR})
ASSOCIATIVE = frozenset({ADD, MUL, MIN, MAX, AND, OR})       # flattened by the canonical form (fingerprint.py)
# productions available to the generator per result type, in fixed order (contract 4.3)
PRODUCTIONS = {INT: (ADD, SUB, MUL, MIN, MAX, SHR, ITE), BOOL: (LT, EQ, AND, OR, NOT)}

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

# ---------------------------------------------------------------- field layout (per cell, field-major arrays [F, ...])
F_HEAT, F_EXCITE, F_BOND = 0, 1, 2
FAMILIES = ("heat", "excite", "bond", "matter")


def n_base(K: int) -> int:
    """Local fields per cell: heat, excite, bond degree, matter[0..K-1]."""
    return 3 + int(K)


def n_fields(K: int) -> int:
    """F = 2 * (3 + K): the local fields followed by their 4-neighbour sums in the same order."""
    return 2 * n_base(K)


def field_index(family: str, K: int, k: int = 0, nsum: bool = False) -> int:
    base = {"heat": F_HEAT, "excite": F_EXCITE, "bond": F_BOND}.get(family)
    if base is None:
        if family != "matter" or not (0 <= k < K):
            raise ValueError(f"bad field {family}[{k}] for K={K}")
        base = 3 + int(k)
    return base + (n_base(K) if nsum else 0)


def field_info(j: int, K: int) -> tuple[str, int, bool]:
    """(family, species or -1, is_neighbour_sum) of field index j."""
    nb = n_base(K)
    if not (0 <= j < 2 * nb):
        raise ValueError(f"field index {j} out of range for K={K}")
    nsum = j >= nb
    b = j - nb if nsum else j
    if b < 3:
        return FAMILIES[b], -1, nsum
    return "matter", b - 3, nsum


def field_name(j: int, K: int) -> str:
    fam, k, nsum = field_info(j, K)
    s = f"matter[{k}]" if fam == "matter" else fam
    return f"nsum({s})" if nsum else s


# ---------------------------------------------------------------- words
def word(op: int, arg: int = 0) -> int:
    if not (-ARG_LIMIT < arg < ARG_LIMIT):
        raise ValueError(f"argument {arg} out of range")
    return int(op) + (int(arg) << OP_BITS)


def split_word(w: int) -> tuple[int, int]:
    w = int(np.int32(w))
    return w & OP_MASK, w >> OP_BITS


def stack_bound(L: int) -> int:
    """Machine stack slots M for programs of length L: every well-formed program of <= L words has at most
    (2L + 1) // 3 leaves (each ternary op consumes two more values than it pushes), hence never a deeper stack."""
    return max(1, (2 * int(L) + 1) // 3)


DEFAULT_STACK_MAX = 8


def machine_slots(L: int, stack_max: int = DEFAULT_STACK_MAX) -> int:
    """Stack slots M of the evaluation machine (contract 3.3): max(3, min(stack_max, (2L + 1) // 3))."""
    return max(3, min(int(stack_max), stack_bound(L)))


def stack_depth(program) -> int:
    """Largest stack depth a program reaches (non-NOP words; reserved opcodes count as NOP)."""
    d = m = 0
    for w in np.asarray(program).reshape(-1):
        op = int(w) & OP_MASK
        if op == NOP or op >= N_OPS:
            continue
        d = max(d - int(POPS[op]), 0) + 1
        m = max(m, d)
    return m


def tree_stack_need(t: tuple) -> int:
    """Stack slots needed by the left-to-right postorder serialisation of t."""
    return max((i + tree_stack_need(c) for i, c in enumerate(t[2])), default=0) if t[2] else 1


# ---------------------------------------------------------------- trees
def node(op: int, arg: int = 0, *children) -> tuple:
    return (int(op), int(arg), tuple(children))


def tree_type(t: tuple) -> str:
    return SIGNATURE[t[0]][0]


def size(t: tuple) -> int:
    return 1 + sum(size(c) for c in t[2])


def depth(t: tuple) -> int:
    return 1 + max((depth(c) for c in t[2]), default=0)


def iter_nodes(t: tuple):
    """Preorder."""
    yield t
    for c in t[2]:
        yield from iter_nodes(c)


def encode(t: tuple, L: int) -> np.ndarray:
    """Postorder serialisation, NOP-padded to L words."""
    out: list[int] = []

    def post(n):
        for c in n[2]:
            post(c)
        out.append(word(n[0], n[1]))

    post(t)
    if len(out) > L:
        raise ValueError(f"expression of size {len(out)} exceeds bytecode length {L}")
    return np.array(out + [0] * (L - len(out)), dtype=np.int32)


class InvalidProgram(ValueError):
    pass


def decode(program, K: int, root_type: str | None = BOOL) -> tuple | None:
    """Typed parse of one program (int32[L]) -> tree, or None for the empty (all-NOP) program ("no condition").
    Raises InvalidProgram unless: the non-NOP words form a prefix; every opcode is defined; every argument is in
    range (CONST |c| < 2**26, READ 0 <= j < F, SHR 1 <= k <= 31, otherwise 0); operand types match; exactly one
    value of ``root_type`` (BOOL for conditions) remains."""
    words = [int(w) for w in np.asarray(program, dtype=np.int64).reshape(-1)]
    F = n_fields(K)
    stack: list[tuple] = []
    seen_nop = False
    for i, w in enumerate(words):
        if not (INT32_MIN <= w <= INT32_MAX):
            raise InvalidProgram(f"word {i} is not int32")
        op, arg = split_word(w)
        if op == NOP:
            if arg != 0:
                raise InvalidProgram(f"word {i}: NOP with argument")
            seen_nop = True
            continue
        if seen_nop:
            raise InvalidProgram(f"word {i}: instruction after NOP padding")
        if op >= N_OPS:
            raise InvalidProgram(f"word {i}: undefined opcode {op}")
        if op == CONST:
            if not (-ARG_LIMIT < arg < ARG_LIMIT):
                raise InvalidProgram(f"word {i}: constant out of range")
        elif op == READ:
            if not (0 <= arg < F):
                raise InvalidProgram(f"word {i}: field {arg} out of range (F={F})")
        elif op == SHR:
            if not (1 <= arg <= 31):
                raise InvalidProgram(f"word {i}: shift {arg} out of range")
        elif arg != 0:
            raise InvalidProgram(f"word {i}: {OP_NAMES[op]} takes no argument")
        rtype, argtypes = SIGNATURE[op]
        n = len(argtypes)
        if len(stack) < n:
            raise InvalidProgram(f"word {i}: stack underflow")
        kids = tuple(stack[len(stack) - n:]) if n else ()
        for kid, want in zip(kids, argtypes):
            if tree_type(kid) != want:
                raise InvalidProgram(f"word {i}: {OP_NAMES[op]} expects {argtypes}")
        del stack[len(stack) - n:]
        stack.append((op, arg, kids))
    if not stack:
        return None
    if len(stack) != 1:
        raise InvalidProgram(f"{len(stack)} values left on the stack")
    if root_type is not None and tree_type(stack[0]) != root_type:
        raise InvalidProgram(f"root has type {tree_type(stack[0])}, expected {root_type}")
    return stack[0]


def validate(bytecode, K: int, size_max: int | None = None, depth_max: int | None = None,
             stack_max: int | None = None) -> None:
    """Check every row of int32[..., L] (raises InvalidProgram); optionally also the size / depth / stack budget."""
    b = np.asarray(bytecode)
    if b.dtype != np.int32:
        raise InvalidProgram(f"bytecode dtype {b.dtype}, expected int32")
    for row in b.reshape(-1, b.shape[-1]):
        t = decode(row, K)
        if t is None:
            continue
        if size_max is not None and size(t) > size_max:
            raise InvalidProgram(f"size {size(t)} > {size_max}")
        if depth_max is not None and depth(t) > depth_max:
            raise InvalidProgram(f"depth {depth(t)} > {depth_max}")
        if stack_max is not None and stack_depth(row) > machine_slots(b.shape[-1], stack_max):
            raise InvalidProgram(f"stack depth {stack_depth(row)} > {machine_slots(b.shape[-1], stack_max)}")


# ---------------------------------------------------------------- pretty (evaluator-side reports only)
_INFIX = {ADD: "+", SUB: "-", MUL: "*", LT: "<", EQ: "==", AND: "and", OR: "or"}


def pretty_tree(t: tuple | None, K: int) -> str:
    if t is None:
        return "true"
    op, arg, ch = t
    if op == CONST:
        return str(arg)
    if op == READ:
        return field_name(arg, K)
    if op in _INFIX:
        return f"({pretty_tree(ch[0], K)} {_INFIX[op]} {pretty_tree(ch[1], K)})"
    if op in (MIN, MAX):
        return f"{OP_NAMES[op].lower()}({pretty_tree(ch[0], K)}, {pretty_tree(ch[1], K)})"
    if op == SHR:
        return f"({pretty_tree(ch[0], K)} >> {arg})"
    if op == NOT:
        return f"not {pretty_tree(ch[0], K)}"
    if op == ITE:
        return f"(if {pretty_tree(ch[0], K)} then {pretty_tree(ch[1], K)} else {pretty_tree(ch[2], K)})"
    raise ValueError(op)


def pretty(program, K: int) -> str:
    """Human-readable infix form of one program (evaluator-side reports only; never shown to learners)."""
    return pretty_tree(decode(program, K), K)
