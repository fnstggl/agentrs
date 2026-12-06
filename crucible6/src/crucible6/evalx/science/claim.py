"""The claim format c6claim/1 (INTERFACE_CONTRACTS_v4 6.1, ruling N4): a conditional prediction about local dynamics in
the v2.1 law language plus READ0.

    Claim(pre, obs, lo, hi, h, p, rho)
    "For a cell c at time t0 where pre(c) holds on the fields at t0, and no alive agent is within Chebyshev rho of c
     during (t0, t0 + h], obs(c) evaluated at t0 + h lies in [lo, hi] with probability p (in 1/1024 units)."

* ``pre`` is a B-program over the F fields at t0 (``law.cell_fields``: local fields and 4-neighbour sums).
* ``obs`` is an I-program over 2F fields: ``READ j`` (j < F) reads t0 + h, ``READ0 j`` = word op READ with
  ``arg = F + j`` reads t0. It is decoded with the v2.1 typed decoder at K' = 2K + 3 (n_fields(K') = 2F) and evaluated
  with the reference tree evaluator on the concatenation [fields(t0 + h), fields(t0)].
* Budgets: size <= 32, depth <= 8 per program; h in [1, 64]; p in [0, 1024]; rho in [0, 8].
* Words: MAGIC 0xC6C1A101, h, p, rho, lo, hi, n_pre, pre words, n_obs, obs words, CRC32 (zlib) of the preceding words
  serialised as little-endian uint32. Symbols (S >= 16): 1..16 are nibbles 0..15; each word is 8 nibbles,
  little-endian (low nibble first).

``decode_words`` never raises: a bad claim comes back as ``Malformed(reason)`` (verdict MALFORMED). The canonical
form used for DUPLICATE (6.2) is computed here independently: AC-flattened associative operators (ADD, MUL, MIN, MAX,
AND, OR), commutative children sorted (ADD, MUL, MIN, MAX, EQ, AND, OR), constants and shift amounts kept (the v2.1
"exact" level), READ / READ0 kept apart.
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass

import numpy as np

from ...law import lang
from ...law.evaluate import eval_tree

MAGIC = 0xC6C1A101
SIZE_MAX, DEPTH_MAX = 32, 8
WORDS_MAX = SIZE_MAX          # a program of more than 32 words cannot have size <= 32 (no padding in c6claim/1)
H_MAX, P_MAX, RHO_MAX = 64, 1024, 8
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


@dataclass(frozen=True)
class Claim:
    pre: tuple          # int32 words (postfix v2.1 bytecode, no padding)
    obs: tuple
    lo: int
    hi: int
    h: int
    p: int              # claimed probability in 1/1024 units
    rho: int


@dataclass(frozen=True)
class Malformed:
    reason: str


def _u32(x: int) -> int:
    return int(x) & 0xFFFFFFFF


def _s32(x: int) -> int:
    x = int(x) & 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def crc32_words(words) -> int:
    return zlib.crc32(b"".join(struct.pack("<I", _u32(w)) for w in words)) & 0xFFFFFFFF


def encode_words(c: Claim) -> list[int]:
    """Claim -> c6claim/1 words (uint32 values)."""
    body = [MAGIC, _u32(c.h), _u32(c.p), _u32(c.rho), _u32(c.lo), _u32(c.hi), len(c.pre)] + [_u32(w) for w in c.pre]
    body += [len(c.obs)] + [_u32(w) for w in c.obs]
    return body + [crc32_words(body)]


def words_to_symbols(words) -> list[int]:
    out = []
    for w in words:
        w = _u32(w)
        out += [1 + ((w >> (4 * i)) & 0xF) for i in range(8)]
    return out


def symbols_to_words(symbols) -> list[int] | Malformed:
    try:
        s = [int(x) for x in symbols]
    except (TypeError, ValueError, OverflowError) as e:
        return Malformed(f"symbols are not integers ({type(e).__name__})")
    if len(s) % 8:
        return Malformed(f"symbol count {len(s)} is not a multiple of 8")
    if any(not 1 <= x <= 16 for x in s):
        return Malformed("symbol outside 1..16 (a nibble is 1 + value)")
    return [sum((s[8 * k + i] - 1) << (4 * i) for i in range(8)) for k in range(len(s) // 8)]


def n_fields(K: int) -> int:
    return lang.n_fields(K)


def tree_size_depth(t) -> tuple[int, int]:
    """(size, depth) of a decoded tree, iteratively (no recursion limit; R-E11v5-3)."""
    size, depth, stack = 0, 0, [(t, 1)]
    while stack:
        node, d = stack.pop()
        size += 1
        depth = max(depth, d)
        stack.extend((c, d + 1) for c in node[2])
    return size, depth


def _check_program(words, K_dec: int, root: str, what: str) -> tuple | Malformed:
    if len(words) > WORDS_MAX:                       # the contract's limit, checked BEFORE decoding (R-E11v5-3)
        return Malformed(f"{what}: {len(words)} words > {WORDS_MAX}")
    try:
        t = lang.decode(np.asarray([_s32(w) for w in words], dtype=np.int64), K_dec, root_type=root)
    except lang.InvalidProgram as e:
        return Malformed(f"{what}: {e}")
    except (RecursionError, MemoryError, ValueError, OverflowError) as e:      # never raise on content
        return Malformed(f"{what}: undecodable ({type(e).__name__})")
    if t is None:
        return Malformed(f"{what}: empty program")
    size, depth = tree_size_depth(t)
    if size > SIZE_MAX:
        return Malformed(f"{what}: size {size} > {SIZE_MAX}")
    if depth > DEPTH_MAX:
        return Malformed(f"{what}: depth {depth} > {DEPTH_MAX}")
    return t


def decode_words(words, K: int) -> Claim | Malformed:
    """c6claim/1 words -> Claim (validated against K species), or Malformed(reason). Never raises on content."""
    try:
        return _decode_words(words, K)
    except Exception as e:                                  # noqa: BLE001 - learner-authored input (R-E11v5-3)
        return Malformed(f"undecodable claim ({type(e).__name__})")


def _decode_words(words, K: int) -> Claim | Malformed:
    w = [_u32(x) for x in words]
    if len(w) < 9:
        return Malformed("too few words")
    if w[0] != MAGIC:
        return Malformed("bad magic")
    if crc32_words(w[:-1]) != w[-1]:
        return Malformed("CRC mismatch")
    h, p, rho, lo, hi = w[1], w[2], w[3], _s32(w[4]), _s32(w[5])
    n_pre = w[6]
    if n_pre > WORDS_MAX:
        return Malformed(f"pre: {n_pre} words > {WORDS_MAX}")
    if 7 + n_pre + 1 > len(w) - 1:
        return Malformed("pre length overruns the claim")
    pre = tuple(_s32(x) for x in w[7:7 + n_pre])
    k = 7 + n_pre
    n_obs = w[k]
    if n_obs > WORDS_MAX:
        return Malformed(f"obs: {n_obs} words > {WORDS_MAX}")
    if k + 1 + n_obs != len(w) - 1:
        return Malformed("obs length does not end at the CRC word")
    obs = tuple(_s32(x) for x in w[k + 1:k + 1 + n_obs])
    if not 1 <= h <= H_MAX:
        return Malformed(f"h={h} outside [1, {H_MAX}]")
    if not 0 <= p <= P_MAX:
        return Malformed(f"p={p} outside [0, {P_MAX}]")
    if not 0 <= rho <= RHO_MAX:
        return Malformed(f"rho={rho} outside [0, {RHO_MAX}]")
    if lo > hi:
        return Malformed("lo > hi")
    t = _check_program(pre, K, lang.BOOL, "pre")
    if isinstance(t, Malformed):
        return t
    t = _check_program(obs, 2 * K + 3, lang.INT, "obs")
    if isinstance(t, Malformed):
        return t
    return Claim(pre, obs, lo, hi, int(h), int(p), int(rho))


def decode_symbols(symbols, K: int) -> Claim | Malformed:
    w = symbols_to_words(symbols)
    return w if isinstance(w, Malformed) else decode_words(w, K)


def claim_sha256(words) -> str:
    return hashlib.sha256(b"".join(struct.pack("<I", _u32(x)) for x in words)).hexdigest()


# ---------------------------------------------------------------------------------------------- canonical form
_ASSOC = {lang.ADD, lang.MUL, lang.MIN, lang.MAX, lang.AND, lang.OR}
_COMM = {lang.ADD, lang.MUL, lang.MIN, lang.MAX, lang.EQ, lang.AND, lang.OR}


def _canon(t, F: int) -> str:
    op, arg, ch = t
    if op == lang.CONST:
        return f"c{arg}"
    if op == lang.READ:
        return f"r{arg}" if arg < F else f"r0_{arg - F}"
    kids = []
    for c in ch:
        if op in _ASSOC and c[0] == op:
            kids.extend(_canon(g, F) for g in _flatten(c, op))
        else:
            kids.append(_canon(c, F))
    if op in _COMM:
        kids = sorted(kids)
    name = lang.OP_NAMES[op] + (str(arg) if op == lang.SHR else "")
    return f"{name}({','.join(kids)})"


def _flatten(t, op):
    out = []
    for c in t[2]:
        if c[0] == op:
            out.extend(_flatten(c, op))
        else:
            out.append(c)
    return out


def canonical_key(c: Claim, K: int) -> str:
    """Duplicate key (6.2): canonical exact forms of both programs plus the numbers."""
    F = n_fields(K)
    tp = lang.decode(np.asarray(c.pre, np.int64), K)
    to = lang.decode(np.asarray(c.obs, np.int64), 2 * K + 3, root_type=lang.INT)
    return f"pre={_canon(tp, F)}|obs={_canon(to, F)}|lo={c.lo}|hi={c.hi}|h={c.h}|p={c.p}|rho={c.rho}"


# ---------------------------------------------------------------------------------------------- evaluation
def pre_tree(c: Claim, K: int):
    return lang.decode(np.asarray(c.pre, np.int64), K)


def obs_tree(c: Claim, K: int):
    return lang.decode(np.asarray(c.obs, np.int64), 2 * K + 3, root_type=lang.INT)


def eval_pre(tree, fields_t0) -> np.ndarray:
    """bool over cells: pre on int fields [F, *cells] at t0."""
    return eval_tree(tree, np.asarray(fields_t0).astype(np.int64)) != 0


def eval_obs(tree, fields_t0h, fields_t0) -> np.ndarray:
    """int64 over cells: obs on [fields(t0 + h), fields(t0)] (READ j and READ0 j)."""
    f = np.concatenate([np.asarray(fields_t0h).astype(np.int64), np.asarray(fields_t0).astype(np.int64)], axis=0)
    return eval_tree(tree, f)


# ---------------------------------------------------------------------------------------------- building claims
def word(op: int, arg: int = 0) -> int:
    return lang.word(op, arg)


def read0(j: int, K: int) -> int:
    """The READ0 j word (field j at t0) for K species."""
    return lang.word(lang.READ, n_fields(K) + int(j))


def make_claim(pre_words, obs_words, lo, hi, h, p, rho=0) -> Claim:
    return Claim(tuple(int(w) for w in pre_words), tuple(int(w) for w in obs_words), int(lo), int(hi), int(h), int(p),
                 int(rho))


__all__ = ["Claim", "Malformed", "MAGIC", "encode_words", "decode_words", "words_to_symbols", "symbols_to_words",
           "decode_symbols", "claim_sha256", "canonical_key", "pre_tree", "obs_tree", "eval_pre", "eval_obs",
           "make_claim", "read0", "word", "n_fields", "crc32_words", "SIZE_MAX", "DEPTH_MAX", "WORDS_MAX",
           "tree_size_depth"]
