"""Single-word acquisition by deterministic grouped entropy search."""
import ctypes as ct
from functools import lru_cache
from math import fsum, isfinite, log2
import os
from pathlib import Path

import numpy as np

_SEEDS = 5
_WORDS = 160_000
_PREDICTIONS = 12_000_000
_COUNTERS = ("generated full_words coordinates moves seeds reached_upper cap_hit origin "
             "menu_pick improvements menu_trillionths trillionths").split()


@lru_cache(1)
def _native():
    path = os.environ.get("STRATA_PROBE_LIB") or Path(__file__).with_name("_probe.so").resolve()
    api = ct.CDLL(str(path)).entropy_word
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    fp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    api.argtypes = [ct.c_int, u8, u8, fp, ct.c_int, u8, ct.c_int, u8,
                    ct.c_double, ct.c_int, ct.c_int, u8, i64]
    api.restype = ct.c_int
    return api


def prepare():
    """Load the same sibling shared library used by propose."""
    _native()


def _entropy(p):
    return max(0., -fsum(x * log2(x) for x in p if x > 0.))


def _upper(mass, mode):
    """Conditional entropy bounds for indivisible behavior and count ranges."""
    n = len(mass)
    bins = 17 if all(mode) else 33
    r = fsum(x for x, m in zip(mass, mode, strict=True) if m)
    # Only dose can occupy the sixteen bins above 16.
    v = min(16/33, max(0., 1-r))
    cap = _entropy([v, 1-v]) + v*4 + (1-v)*log2(17)
    # A deterministic histogram majorizes its atom masses. Repeatedly peel
    # an exceptionally heavy atom and spread the remaining mass equally.
    ordered = sorted(map(float, mass), reverse=True)
    if n <= bins:
        atom = _entropy(ordered)
    elif ordered[0] == ordered[-1]:
        lo, rem = divmod(n, bins)
        atom = _entropy([(lo+1)/n]*rem + [lo/n]*(bins-rem))
    else:
        tail = 1.
        k = 0
        while k < bins-1 and ordered[k] > tail/(bins-k):
            tail -= ordered[k]
            k += 1
        atom = _entropy(ordered[:k] + [tail/(bins-k)]*(bins-k))
    return min(atom, cap, _entropy(mass)), min(r, 1.)


def _joint(bank, masses):
    n = len(bank)
    if not 1 <= n <= 4096 or n != len(masses) or any(len(g) != 3 for g in bank):
        raise ValueError("expected one weight per program")
    path = np.asarray([g[:2] for g in bank])
    mode = np.asarray([g[2] for g in bank])
    if (path.shape != (n, 2, 16) or path.dtype.kind not in "iu" or
            np.any(path < 0) or np.any(path > 11) or
            np.max(np.abs(np.diff(path.astype(np.int16), axis=-1))) > 1 or
            mode.shape != (n,) or mode.dtype.kind not in "iu" or
            np.any(mode < 0) or np.any(mode > 1)):
        raise ValueError("invalid physical program")
    weights = np.asarray(masses, dtype=np.float64)
    if (weights.shape != (n,) or not np.isfinite(weights).all() or
            np.any(weights < 0.) or not weights.max() > 0.):
        raise ValueError("invalid masses")
    with np.errstate(under="ignore"):
        scaled = weights/weights.max()
        weights = scaled/fsum(scaled)
    # Site 192 is the blank, inactive for every program.
    field = np.zeros((n, 193), np.uint8)
    active = abs(path.astype(np.int16)[..., None]-np.arange(12)) <= 1
    field[:, :192] = active.any(1).reshape(n, 192)
    classes = {}
    for row, sensor, w in zip(field, mode, weights, strict=True):
        if w > 0:
            classes.setdefault((row.tobytes(), int(sensor)), []).append(w)
    keys = sorted(classes)
    hit = np.frombuffer(b"".join(k[0] for k in keys), np.uint8).reshape(-1, 193).T.copy()
    sensors = np.array([k[1] for k in keys], np.uint8)
    p = np.array([fsum(classes[k]) for k in keys])
    p /= fsum(p)
    choices = {}
    for t in [192, *range(192)]:
        choices.setdefault(hit[t].tobytes(), t)
    return hit, sensors, p, np.array(list(choices.values()), np.uint8), field, mode, weights


def _check(word, field, mode, weights, scaled):
    """Recompute uncompressed counts using adjacent pairs instead of run starts."""
    bits = field[:, word]
    dose = bits.sum(axis=1, dtype=np.int32)
    runs = dose - (bits[:, :-1] * bits[:, 1:]).sum(axis=1, dtype=np.int32)
    pred = np.where(mode, runs, dose)
    groups = [[] for _ in range(33)]
    for value, weight in zip(pred, weights, strict=True):
        groups[value].append(weight)
    counts = [fsum(group) for group in groups]
    total = fsum(counts)
    counts = [v/total for v in counts]
    score = _entropy(counts)
    if (not isfinite(score) or np.any(runs > 16) or np.any(runs < 0)
            or abs(score-scaled/1.e12) > 2.e-11):
        raise ArithmeticError("entropy reconstruction failed")
    return score, counts


def propose(bank, masses, menu):
    """Return a legal 32-token word and deterministic work and entropy records.

    Every menu word competes. Only strictly better rounded scores replace it.
    A zero-sized menu uses the blank as its initial incumbent.
    """
    hit, sensor, p, choices, field, mode, weights = _joint(bank, masses)
    offers = np.asarray(menu) if len(menu) else np.empty((0, 32), np.uint8)
    if (len(menu) > 100_000 or offers.shape != (len(menu), 32)
            or offers.dtype.kind not in "iu" or np.any(offers < 0) or np.any(offers > 192)):
        raise ValueError("invalid offer")
    offers = np.ascontiguousarray(offers, dtype=np.uint8)
    upper, r = _upper(p, sensor)
    n = len(p)
    limit = min(_WORDS, _PREDICTIONS//n)
    word = np.empty(32, np.uint8)
    costs = np.empty(len(_COUNTERS), np.int64)
    error = _native()(n, hit, sensor, p, len(offers), offers, len(choices), choices,
                      upper, limit, _SEEDS, word, costs)
    if error or np.any(word > 192):
        raise RuntimeError("invalid native proposal")
    cost = dict(zip(_COUNTERS, costs.tolist(), strict=True))
    score, hist = _check(word, field, mode, weights, cost["trillionths"])
    menu_score = None
    if len(offers):
        menu_score, _ = _check(offers[cost["menu_pick"]], field, mode, weights,
                               cost["menu_trillionths"])
    if score > upper + 2.e-11 or (menu_score is not None and menu_score > score + 2.e-11):
        raise ArithmeticError("violated histogram bounds")
    cost.update(bank=len(bank), atoms=n, profiles=len(choices), menu=len(offers),
                recovery_mass=r, upper=upper, menu_entropy=menu_score,
                gain=None if menu_score is None else score-menu_score,
                entropy=score, expected=hist, separation=max(0., 1.-fsum(x*x for x in hist)),
                limit=limit, seed_limit=_SEEDS,
                evaluated=n*(cost["generated"]+cost["full_words"]),
                popcounts=n*(2*cost["coordinates"]+cost["full_words"]),
                native_site_queries=n*(32*cost["full_words"] + cost["generated"] + cost["moves"]),
                field_comparisons=len(bank)*384, check_predictions=len(bank)*(1+bool(len(offers))))
    return word.tolist(), cost
