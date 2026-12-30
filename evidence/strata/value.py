"""Seven empirical count-probe utilities for a finite bank of predictions."""
import ctypes as ct
from functools import lru_cache
from math import fsum
import os
from pathlib import Path

import numpy as np

FIELDS = ("entropy", "collision", "bins", "maximum", "bayes", "resample", "atom")


@lru_cache(1)
def _native():
    path = os.environ.get("STRATA_VALUE_LIB") or Path(__file__).with_name("_value.so").resolve()
    fn = ct.CDLL(str(path)).measure_banks
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    fp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_int, ct.c_int, ct.c_int, u8, u8, fp, u8, fp]
    fn.restype = ct.c_int
    return fn


def prepare():
    """Load the shared library before timing."""
    _native()


def _validate(x, bound, name):
    if x.dtype.kind not in "iu" or (x.size and (x.min() < 0 or x.max() > bound)):
        raise ValueError(f"expected integer {name} in 0..{bound}")


def _prior(weights, n):
    x = np.asarray(weights)
    if x.shape != (n,) or x.dtype.kind not in "iuf":
        raise ValueError("expected one numeric weight per row")
    with np.errstate(over="ignore", under="ignore"):
        p = np.asarray(x, np.float64)
        high = p.max()
        if not np.isfinite(high) or high <= 0 or p.min() < 0:
            raise ValueError("expected finite nonnegative weights with positive total")
        scaled = p / high
        scaled /= fsum(scaled)
        # Maintain the count of positive bins even at the subnormal limit.
        scaled[(p>0) & (scaled==0)] = np.finfo(np.float64).smallest_subnormal
    return np.ascontiguousarray(scaled)


def measure(replies, goals, weights, anchor=None):
    """Return float64 [questions,7] in FIELDS order.

    Rows align to bank atoms. Replies and the optional anchor are integer
    counts in 0..32, goals in 0..48. The last three scores are prior-weighted
    successes, with exact agreement averaged uniformly over goal columns.
    """
    q = np.asarray(replies)
    y = np.asarray(goals)
    if q.ndim != 2 or y.ndim != 2:
        raise ValueError("expected two prediction matrices")
    n, w = q.shape
    g = y.shape[1]
    if y.shape[0] != n or not (1 <= n <= 65536 and w <= 65536 and 1 <= g <= 4096):
        raise ValueError("invalid or mismatched dimensions")
    _validate(q, 32, "replies")
    _validate(y, 48, "goals")
    p = _prior(weights, n)
    if anchor is None:
        a = np.zeros(n, np.uint8)
    else:
        a = np.asarray(anchor)
        if a.shape != (n,):
            raise ValueError("expected one anchor reply per row")
        _validate(a, 32, "anchor")
        a = np.ascontiguousarray(a, np.uint8)
    out = np.empty((w, len(FIELDS)), np.float64)
    if w:
        error = _native()(n, w, g, np.ascontiguousarray(q.T, np.uint8),
                          np.ascontiguousarray(y, np.uint8), p, a, out)
        if error or not np.isfinite(out).all():
            raise ArithmeticError("native summary failed")
    return out
