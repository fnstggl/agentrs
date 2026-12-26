"""Sets of positive integers as a second domain for the learner of ops.py.

An object is an integer 1..M, a rule is a set of integers, a task says for some integers whether they belong. The language has only basic
arithmetic, divisors and digits (no primes, no squares-free, ...), was fixed before any result was seen, and is the same for every learner.

    all, 1, 2, 3, 10                      the full set and single numbers
    not S, up S, down S                   complement, S + 1, S - 1
    sq S, sqrt S                          {s^2}, {n : n^2 in S}
    twosum S, twoprod S, mult S           {s + t}, {s t} with s, t in S; multiples of members
    dsum S, drev S, dall S, dany S        n whose digit sum / reversal is in S; all / some digits in S
    bits S                                n whose number of binary ones is in S
    and, or, plus, minus, times (S, T)    minus: {s - t > 0} with s <= M
    at (S, T)                             members of S whose rank is in T
    ndiv (S, T)                           n whose number of divisors in S is in T (0 allowed through "not")

Module interface as rules.py; the search itself is in sets.py.
"""
from __future__ import annotations

import numpy as np

from .rules import expand, size, symbols                                       # noqa: F401  (shared with the grid domain)
from .sets import Domain

M = 1024
FULL = (1 << (M + 1)) - 2                                                     # bits 1..M
_n = np.arange(M + 1)
_I, _J = (np.array(v) for v in zip(*[(i, j) for i in range(1, M + 1) for j in range(1, M // i + 1)]))
_IJ = _I * _J
_T = _I <= _J
_DS = np.array([sum(map(int, str(k))) for k in range(M + 1)])
_RV = np.array([int(str(k)[::-1]) for k in range(M + 1)])
_RV[_RV > M] = 0
_PC = np.array([bin(k).count("1") for k in range(M + 1)])
_DIG = np.array([[str(k).count(str(d)) > 0 for d in range(10)] for k in range(M + 1)])


def arr(s: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(s.to_bytes(M // 8 + 1, "little"), dtype=np.uint8), bitorder="little")[:M + 1].astype(bool)


def num(a) -> int:
    return int.from_bytes(np.packbits(a, bitorder="little").tobytes(), "little") & FULL


def members(s: int) -> list:
    out, i = [], 0
    while s:
        z = (s & -s).bit_length() - 1
        out.append(z)
        s &= s - 1
    return out


def plus(s: int, t: int) -> int:
    if bin(s).count("1") > bin(t).count("1"):
        s, t = t, s
    out = 0
    for k in members(s):
        out |= t << k
        if out & FULL == FULL:
            break
    return out & FULL


def minus(s: int, t: int) -> int:
    out = 0
    for k in members(t):
        out |= s >> k
    return out & FULL


def times(s: int, t: int) -> int:
    out = np.zeros(M + 1, dtype=bool)
    out[_IJ[arr(s)[_I] & arr(t)[_J]]] = True
    return num(out)


def at(s: int, t: int) -> int:
    m, a = np.flatnonzero(arr(s)), arr(t)
    out = np.zeros(M + 1, dtype=bool)
    out[m[a[1:len(m) + 1]]] = True
    return num(out)


def ndiv(s: int, t: int) -> int:
    c = np.bincount(_IJ[arr(s)[_I]], minlength=M + 1)
    return num(arr(t)[c])


def _digits(s: int, every: bool) -> int:
    """Digit d of n counts as "in S" if d is in S; 0 never is, so sets of digits with 0 are stated through "not"."""
    ok = arr(s)[:10]
    return num(~_DIG[:, ~ok].any(1) if every else _DIG[:, ok].any(1))


def _sq(s: int) -> int:
    return sum(1 << (k * k) for k in members(s & ((1 << 33) - 1)) if k * k <= M)


UN = {"not": lambda s: FULL & ~s, "up": lambda s: (s << 1) & FULL, "down": lambda s: (s >> 1) & FULL, "sq": _sq,
      "sqrt": lambda s: sum(1 << k for k in range(1, 33) if s >> (k * k) & 1), "twosum": lambda s: plus(s, s), "twoprod": lambda s: times(s, s), "mult": lambda s: times(s, FULL),
      "dsum": lambda s: num(arr(s)[_DS]), "drev": lambda s: num(arr(s)[_RV]), "dall": lambda s: _digits(s, True), "dany": lambda s: _digits(s, False),
      "bits": lambda s: num(arr(s)[_PC])}
BI = {"and": lambda s, t: s & t, "or": lambda s, t: s | t, "plus": plus, "minus": minus, "times": times, "at": at, "ndiv": ndiv}
SYM = {"and", "or", "plus", "times"}
ATOMS = {"all": FULL, "1": 2, "2": 4, "3": 8, "10": 1 << 10}
INNATE = {"all": 1.0, "and": 1.0, "not": 1.0}                                 # the same mild preferences as in the grid domain


DOMAIN = Domain(ATOMS, UN, BI, SYM, INNATE, FULL, M)
View, value, costs, search, UNARY, BINARY = DOMAIN.View, DOMAIN.value, DOMAIN.costs, DOMAIN.search, DOMAIN.UNARY, DOMAIN.BINARY
