"""Counter-based deterministic random streams, bit-identical in numpy and jax.numpy.

A random draw is a pure function of (seed, tick, stream, index): no hidden generator state, so a world can be
replayed, forked or advanced on either backend and draw the same numbers. All arithmetic is uint32 with wraparound.

    h = hash4(xp, seed, tick, stream, index)   # uint32 array, broadcasting over index

Streams are named constants below; a new use of randomness gets a new stream id (never reuse one).
"""
from __future__ import annotations

STREAM_ORDER = 1        # per-tick agent action order (conflict resolution)
STREAM_GEN = 2          # world generation (used only by the generator, outside transitions)
STREAM_INIT = 3         # initial agent placement
STREAM_ENV = 4          # stochastic environment processes (reserved; M1 transitions use none)
STREAM_LEARNER = 5      # reserved for learner-side seeding helpers (never used by the world)
STREAM_FORMAL = 6       # crucible6.formal (formal/rand.py): generated foundations, provers, mutations (never the world)

_M1 = 0x7FEB352D
_M2 = 0x846CA68B
_MASK = 0xFFFFFFFF


def mix32(xp, x):
    """lowbias32 finaliser (Chris Wellons): a well-mixed uint32 -> uint32 bijection (wraparound is intended)."""
    if getattr(xp, "__name__", "") == "numpy":
        with xp.errstate(over="ignore"):
            return _mix32(xp, x)
    return _mix32(xp, x)


def _mix32(xp, x):
    x = xp.asarray(x, dtype=xp.uint32)
    x = x ^ (x >> xp.uint32(16))
    x = x * xp.uint32(_M1)
    x = x ^ (x >> xp.uint32(15))
    x = x * xp.uint32(_M2)
    x = x ^ (x >> xp.uint32(16))
    return x


def hash4(xp, seed, tick, stream, index):
    """uint32 hash of (seed, tick, stream, index); tick may exceed 2**32 (its high word is mixed in too)."""
    seed = xp.asarray(seed).astype(xp.uint32)
    t = xp.asarray(tick)
    t_lo = (t & _MASK).astype(xp.uint32) if hasattr(t, "astype") else xp.uint32(int(t) & _MASK)
    t_hi = ((t >> 32) & _MASK).astype(xp.uint32) if hasattr(t, "astype") else xp.uint32((int(t) >> 32) & _MASK)
    h = mix32(xp, seed ^ xp.uint32(0x9E3779B9))
    h = mix32(xp, h ^ t_lo)
    h = mix32(xp, h ^ t_hi)
    h = mix32(xp, h ^ xp.asarray(stream).astype(xp.uint32))
    return mix32(xp, h ^ xp.asarray(index).astype(xp.uint32))


def uniform_int(xp, seed, tick, stream, index, n):
    """Integer in [0, n) from hash4 (modulo; bias < n / 2**32, documented and accepted)."""
    return (hash4(xp, seed, tick, stream, index) % xp.uint32(n)).astype(xp.int32)


def agent_order(xp, seed, tick, n_agents):
    """The per-tick action order: agents sorted by (hash, index). Identical on both backends."""
    idx = xp.arange(n_agents, dtype=xp.uint32)
    keys = hash4(xp, seed, tick, STREAM_ORDER, idx)
    # lexsort sorts by the last key first: primary = keys, secondary = index (ties are practically impossible)
    return xp.lexsort((idx, keys)).astype(xp.int32)
