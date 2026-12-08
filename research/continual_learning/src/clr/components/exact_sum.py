"""Exact accumulation and canonical (BLAS-independent) linear algebra for bitwise-reproducible evidence.

Why: float64 addition is not associative, so sum_i w_i z_i z_i^T accumulated in a different order, chunking or merge
tree differs in the last bits (R2-NUM on X1, O1: 1,646 / 10,682 entries of b differ after a task permutation), and
"retraction by subtraction" is algebraically but not bitwise exact (O9). R2-NUM verified that canonical key order +
exactly rounded accumulation + a cold solve + a canonical dot order give bitwise identity. This module provides the
pieces, with one strengthening: accumulation is EXACT (an integer), not merely exactly rounded, so it is also a
commutative GROUP: retraction (subtraction) and merge (addition) are bitwise exact and associative.

Construction [THM-ours, elementary]. Every finite float64 x equals M * 2**E with integers |M| < 2**53 (``np.frexp``:
x = m 2**e, M = m 2**53 exactly, E = e - 53). A product of float64 numbers is therefore exactly an integer times a
power of two, and a finite sum of such products is exactly k * 2**(-s) for integers k, s. ``ExactAccumulator`` keeps
(k, s) per entry as Python integers (arbitrary precision), with one common scale s that only grows when a term needs
a finer grid and is canonicalised (reduced to the smallest scale representing all entries) on request. Reading a
value returns the correctly rounded float64 of the exact rational k / 2**s (CPython's int true division is correctly
rounded, round-half-even). Hence for a fixed multiset of terms the integer state and every derived float64 are
identical, bit for bit, for every order, chunking, merge tree and add/retract history [THM-ours]. Cost: Python
big-integer arithmetic, O(entries) interpreter operations per added sample (about 1 ms per sample for a 64 x 64
upper triangle on this machine) — a reference / protected mode, not a throughput mode.

Canonical solve and dot. ``canonical_cholesky`` / ``canonical_solve`` / ``canonical_matmul`` use only IEEE-754 single
operations (elementwise multiply, sqrt, division) and ``math.fsum`` (exactly rounded sum of the rounded products, so
independent of summation order) — their results are a deterministic function of the input bits on any IEEE-754
binary64 platform, independent of BLAS/LAPACK build, kernel, thread count and query batching. ``exact_matmul`` goes
further: each output is the correctly rounded value of the EXACT dot product (integers), so it is also independent of
how the products round. All are O(n d^2 / interpreter speed); use them where bitwise protection matters.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------------------------------------------------------------
# float64 <-> (integer mantissa, exponent)
# ---------------------------------------------------------------------------------------------------------------------
def decompose(a: Array) -> tuple[Array, Array]:
    """a == M * 2.0**E exactly, elementwise; M int64 with |M| < 2**53, E int64. Zeros give M = 0, E = 0.
    Raises on non-finite input (an exact accumulator cannot represent inf / nan)."""
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("exact accumulation needs finite float64 inputs")
    m, e = np.frexp(a)
    M = (m * 9007199254740992.0).astype(np.int64)          # m * 2**53 is an exact integer
    E = e.astype(np.int64) - 53
    E[M == 0] = 0
    return M, E


def _min_exp(E: Array, M: Array) -> int:
    nz = M != 0
    return int(E[nz].min()) if nz.any() else 0


def int_to_float(k: int, s: int) -> float:
    """Correctly rounded float64 of k * 2**(-s)."""
    if k == 0:
        return 0.0
    if s >= 0:
        return k / (1 << s)
    return float(k << (-s))


# ---------------------------------------------------------------------------------------------------------------------
# Exact accumulator
# ---------------------------------------------------------------------------------------------------------------------
class ExactAccumulator:
    """An array of exact sums. ``add_terms(M, E, sign)`` adds sign * M * 2**E elementwise (M int objects/ints, E ints).

    State: ``k`` (numpy object array of Python ints) and the common scale ``s``: entry value = k * 2**(-s).
    """

    def __init__(self, shape: tuple[int, ...]):
        self.shape = tuple(int(n) for n in shape)
        self.k = np.zeros(self.shape, dtype=object)
        self.k[...] = 0
        self.s = 0

    # -- core ---------------------------------------------------------------------------------------------------------
    def _rescale_to(self, s_new: int) -> None:
        if s_new > self.s:
            sh = s_new - self.s
            self.k = np.frompyfunc(lambda v: v << sh, 1, 1)(self.k)
            self.s = s_new

    def add_terms(self, M: Array, E: Array, sign: int = 1, index: Optional[tuple] = None) -> None:
        """Add sign * M * 2**E (exact) into ``self.k[index]`` (whole array if index is None). M: object/int64 array of
        integer mantissas (any size), E: int64 exponents, same shape as the target slice."""
        M = np.asarray(M, dtype=object)
        E = np.asarray(E, dtype=np.int64)
        nz = np.frompyfunc(lambda v: v != 0, 1, 1)(M).astype(bool)
        if not nz.any():
            return
        need = int(-E[nz].min())
        if need > self.s:
            self._rescale_to(need)
        sh = (E + self.s).astype(object)
        sh[~nz] = 0
        terms = M << sh
        if sign < 0:
            terms = -terms
        if index is None:
            self.k = self.k + terms
        else:
            self.k[index] = self.k[index] + terms

    def add(self, other: "ExactAccumulator", sign: int = 1) -> None:
        if other.shape != self.shape:
            raise ValueError("shape mismatch")
        s = max(self.s, other.s)
        self._rescale_to(s)
        ok = other.k if other.s == s else np.frompyfunc(lambda v: v << (s - other.s), 1, 1)(other.k)
        self.k = self.k + ok if sign > 0 else self.k - ok

    def copy(self) -> "ExactAccumulator":
        c = ExactAccumulator(self.shape)
        c.k = self.k.copy()
        c.s = self.s
        return c

    def canonicalize(self) -> None:
        """Reduce to the smallest common scale (strip common trailing zero bits). Makes the integer state a function
        of the exact VALUES only (independent of which finer grids were ever needed by since-retracted terms)."""
        flat = [v for v in self.k.ravel() if v != 0]
        if not flat:
            self.k[...] = 0
            self.s = 0
            return
        tz = min((v & -v).bit_length() - 1 for v in flat)
        if tz > 0:
            self.k = np.frompyfunc(lambda v: v >> tz, 1, 1)(self.k)
            self.s -= tz

    def to_float(self) -> Array:
        s = self.s
        f = np.frompyfunc(lambda v: int_to_float(v, s), 1, 1)
        return np.asarray(f(self.k), dtype=np.float64).reshape(self.shape)

    def is_zero(self) -> bool:
        return all(v == 0 for v in self.k.ravel())

    # -- persistence ---------------------------------------------------------------------------------------------------
    def to_arrays(self) -> dict:
        """Lossless encoding as plain arrays (no pickle): concatenated little-endian two's-complement bytes + lengths."""
        lens, chunks = [], []
        for v in self.k.ravel():
            n = (int(v).bit_length() + 8) // 8 + 1
            chunks.append(int(v).to_bytes(n, "little", signed=True))
            lens.append(n)
        return {"bytes": np.frombuffer(b"".join(chunks), np.uint8).copy() if chunks else np.zeros(0, np.uint8),
                "lens": np.asarray(lens, np.int64), "shape": np.asarray(self.shape, np.int64),
                "scale": int(self.s)}

    @staticmethod
    def from_arrays(d: dict) -> "ExactAccumulator":
        shape = tuple(int(v) for v in np.asarray(d["shape"]))
        acc = ExactAccumulator(shape)
        raw = np.asarray(d["bytes"], np.uint8).tobytes()
        vals, off = [], 0
        for n in np.asarray(d["lens"], np.int64):
            vals.append(int.from_bytes(raw[off:off + int(n)], "little", signed=True))
            off += int(n)
        k = np.empty(len(vals), dtype=object)
        k[:] = vals
        acc.k = k.reshape(shape) if shape else k.reshape(())
        acc.s = int(d["scale"])
        return acc

    def nbytes(self) -> int:
        return int(sum((int(v).bit_length() + 8) // 8 + 1 for v in self.k.ravel())) + 8 * (len(self.shape) + 1)


# ---------------------------------------------------------------------------------------------------------------------
# Exact sufficient statistics of a weighted least-squares problem
# ---------------------------------------------------------------------------------------------------------------------
class ExactLSStats:
    """Exact S = sum w z z^T (upper triangle), B = sum w z y^T, sw = sum w, syy = sum w y^2 (per output).

    ``update(Z, Y, w, sign)`` adds (sign=+1) or retracts (sign=-1) rows. Weights must be finite float64 >= 0.
    """

    def __init__(self, d: int, k: int):
        self.d, self.k = int(d), int(k)
        self.iu = np.triu_indices(self.d)
        self.S = ExactAccumulator((len(self.iu[0]),))
        self.B = ExactAccumulator((self.d, self.k))
        self.sw = ExactAccumulator((1,))
        self.syy = ExactAccumulator((self.k,))

    def update(self, Z: Array, Y: Array, w: Array, sign: int = 1) -> None:
        Z = np.asarray(Z, np.float64).reshape(-1, self.d)
        Y = np.asarray(Y, np.float64).reshape(len(Z), self.k)
        w = np.asarray(w, np.float64).reshape(len(Z))
        if np.any(w < 0):
            raise ValueError("weights must be >= 0")
        iu, ju = self.iu
        for r in range(len(Z)):
            Mz, Ez = decompose(Z[r])
            My, Ey = decompose(Y[r])
            Mw, Ew = decompose(w[r:r + 1])
            mw, ew = int(Mw[0]), int(Ew[0])
            if mw == 0:
                continue
            Mzo = Mz.astype(object)
            Myo = My.astype(object)
            # S upper triangle
            self.S.add_terms(Mzo[iu] * Mzo[ju] * mw, Ez[iu] + Ez[ju] + ew, sign)
            # B
            self.B.add_terms(np.multiply.outer(Mzo, Myo) * mw, Ez[:, None] + Ey[None, :] + ew, sign)
            self.sw.add_terms(np.array([mw], dtype=object), np.array([ew]), sign)
            self.syy.add_terms(Myo * Myo * mw, 2 * Ey + ew, sign)

    def add(self, other: "ExactLSStats", sign: int = 1) -> None:
        for a, b in ((self.S, other.S), (self.B, other.B), (self.sw, other.sw), (self.syy, other.syy)):
            a.add(b, sign)

    def copy(self) -> "ExactLSStats":
        c = ExactLSStats.__new__(ExactLSStats)
        c.d, c.k, c.iu = self.d, self.k, self.iu
        c.S, c.B, c.sw, c.syy = self.S.copy(), self.B.copy(), self.sw.copy(), self.syy.copy()
        return c

    def canonicalize(self) -> None:
        for a in (self.S, self.B, self.sw, self.syy):
            a.canonicalize()

    def floats(self) -> tuple[Array, Array, float, Array]:
        """Correctly rounded float64 (S full symmetric, B, sw, syy)."""
        u = self.S.to_float()
        S = np.zeros((self.d, self.d))
        S[self.iu] = u
        S = S + np.triu(S, 1).T
        return S, self.B.to_float(), float(self.sw.to_float()[0]), self.syy.to_float()

    def to_arrays(self) -> dict:
        return {"d": self.d, "k": self.k, "S": self.S.to_arrays(), "B": self.B.to_arrays(),
                "sw": self.sw.to_arrays(), "syy": self.syy.to_arrays()}

    @staticmethod
    def from_arrays(a: dict) -> "ExactLSStats":
        st = ExactLSStats(int(a["d"]), int(a["k"]))
        st.S, st.B = ExactAccumulator.from_arrays(a["S"]), ExactAccumulator.from_arrays(a["B"])
        st.sw, st.syy = ExactAccumulator.from_arrays(a["sw"]), ExactAccumulator.from_arrays(a["syy"])
        return st

    def nbytes(self) -> int:
        return self.S.nbytes() + self.B.nbytes() + self.sw.nbytes() + self.syy.nbytes()


# ---------------------------------------------------------------------------------------------------------------------
# Canonical (BLAS-independent) linear algebra
# ---------------------------------------------------------------------------------------------------------------------
def canonical_cholesky(A: Array) -> Array:
    """Lower-triangular L with L L^T = A, computed column by column (Cholesky-Crout) with fsum inner products.
    Raises np.linalg.LinAlgError if A is not numerically positive definite."""
    A = np.asarray(A, np.float64)
    n = A.shape[0]
    L = np.zeros((n, n))
    for j in range(n):
        s = math.fsum(np.concatenate([[A[j, j]], -(L[j, :j] * L[j, :j])]))
        if not s > 0.0:
            raise np.linalg.LinAlgError(f"canonical_cholesky: pivot {j} = {s!r} not positive")
        ljj = math.sqrt(s)
        L[j, j] = ljj
        for i in range(j + 1, n):
            L[i, j] = math.fsum(np.concatenate([[A[i, j]], -(L[i, :j] * L[j, :j])])) / ljj
    return L


def canonical_solve_chol(L: Array, B: Array) -> Array:
    """Solve (L L^T) X = B by forward and backward substitution with fsum inner products."""
    L = np.asarray(L, np.float64)
    B = np.asarray(B, np.float64)
    B2 = B.reshape(len(B), -1)
    n, m = B2.shape
    X = np.zeros((n, m))
    for c in range(m):
        y = np.zeros(n)
        for i in range(n):
            y[i] = math.fsum(np.concatenate([[B2[i, c]], -(L[i, :i] * y[:i])])) / L[i, i]
        x = np.zeros(n)
        for i in range(n - 1, -1, -1):
            x[i] = math.fsum(np.concatenate([[y[i]], -(L[i + 1:, i] * x[i + 1:])])) / L[i, i]
        X[:, c] = x
    return X.reshape(B.shape)


def canonical_matmul(Z: Array, W: Array) -> Array:
    """Z @ W with every output an exactly rounded sum (math.fsum) of IEEE-rounded products: deterministic and
    independent of BLAS, thread count, batch composition and summation order."""
    Z = np.asarray(Z, np.float64)
    W = np.asarray(W, np.float64)
    W2 = W.reshape(W.shape[0], -1)
    out = np.empty((len(Z), W2.shape[1]))
    for i in range(len(Z)):
        for j in range(W2.shape[1]):
            out[i, j] = math.fsum(Z[i] * W2[:, j])
    return out if W.ndim == 2 else out[:, 0]


def exact_matmul(Z: Array, W: Array) -> Array:
    """Z @ W with every output the correctly rounded value of the EXACT dot product (integer arithmetic)."""
    Z = np.asarray(Z, np.float64)
    W = np.asarray(W, np.float64)
    W2 = W.reshape(W.shape[0], -1)
    Mw, Ew = decompose(W2)
    Mwo = Mw.astype(object)
    out = np.empty((len(Z), W2.shape[1]))
    for i in range(len(Z)):
        Mz, Ez = decompose(Z[i])
        Mzo = Mz.astype(object)
        for j in range(W2.shape[1]):
            P = Mzo * Mwo[:, j]
            E = Ez + Ew[:, j]
            nz = [t for t in range(len(P)) if P[t] != 0]
            if not nz:
                out[i, j] = 0.0
                continue
            s = -min(int(E[t]) for t in nz)
            k = sum(int(P[t]) << (int(E[t]) + s) for t in nz)
            out[i, j] = int_to_float(k, s)
    return out if W.ndim == 2 else out[:, 0]


def fsum_rows(a: Iterable[float]) -> float:
    return math.fsum(a)
