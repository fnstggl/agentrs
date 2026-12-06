"""Explicit-counter random draws for world generation (INTERFACE_CONTRACTS section 2).

Every draw is ``rng.hash4(np, seed, 0, stream, counter)``. Each generation phase owns a disjoint counter range
(``PHASE_* << 24``), so adding draws to one phase never shifts the numbers another phase sees. Nothing here keeps
hidden generator state beyond the explicit counter of a ``Draws`` object, and ``np.random`` is never used.
"""
from __future__ import annotations

import numpy as np

from .. import rng

# Counter ranges (each phase may use up to 2**24 counters).
PHASE_ATOMS = 1
PHASE_SPECIES = 2
PHASE_SPECIES_PROPS = 3
PHASE_REACTIONS = 4
PHASE_TERRAIN_COARSE = 5
PHASE_TERRAIN_FINE = 6
PHASE_SOIL_COARSE = 7
PHASE_SOIL_FINE = 8
PHASE_SOURCES = 9
PHASE_SUN = 10
PHASE_DEPOSITS = 11
PHASE_PLACEMENT = 12     # STREAM_INIT
PHASE_SEED_WALK = 13     # generate_admitted successor seeds
PHASE_M2_SPECIES = 14    # contract v2 section 4
PHASE_M2_REACTIONS = 15
PHASE_M2_SCALARS = 16
PHASE_M2_VM = 17
PHASE_LAW = 18           # RESERVED for crucible6.law.generate (condition r draws with tick 1 + r; amendment v2.1 4.1)
PHASE_LAW_BANK = 19      # RESERVED for crucible6.law.probe_bank (seed-independent degeneracy screen)
PHASE_L17 = 20           # staged G5 correlated species-property draws (proposed ruling L17)
PHASE_M3_PROFILES = 21   # contract v3: profile species masks ("draw" profiles)
PHASE_M3_BOULDERS = 22   # contract v3: loose heavy matter (boulder_fraction)
PHASE_M3_PLACEMENT = 23  # contract v3: "split" placement (STREAM_INIT)
PHASE_M4_IDENT = 24      # contract v4 4.3: identifiability target choice and lab placement (evaluator-side)
PHASE_M4_ALT = 25        # contract v4 4.3: skeleton-matched alternative programs (evaluator-side)

_PHASE_BITS = 24


def counter_base(phase: int) -> int:
    return int(phase) << _PHASE_BITS


def hash_block(seed: int, stream: int, phase: int, n: int, tick: int = 0) -> np.ndarray:
    """n consecutive uint32 draws of one phase (vectorised; counters base .. base + n - 1)."""
    idx = np.arange(n, dtype=np.uint64) + np.uint64(counter_base(phase))
    return rng.hash4(np, np.uint32(seed & 0xFFFFFFFF), np.int64(tick), stream, idx.astype(np.uint32))


class Draws:
    """Sequential draws within one phase: the i-th call uses counter ``(phase << 24) + i``."""

    def __init__(self, seed: int, stream: int, phase: int, tick: int = 0):
        self.seed = int(seed) & 0xFFFFFFFF
        self.stream = int(stream)
        self.base = counter_base(phase)
        self.tick = int(tick)
        self.counter = 0

    def u32(self) -> int:
        c = self.base + self.counter
        self.counter += 1
        if self.counter >= (1 << _PHASE_BITS):
            raise RuntimeError("generation phase exhausted its counter range")
        return int(rng.hash4(np, np.uint32(self.seed), np.int64(self.tick), self.stream, np.uint32(c)))

    def below(self, n: int) -> int:
        """Integer in [0, n) (modulo; bias < n / 2**32, as rng.uniform_int)."""
        if n <= 0:
            raise ValueError("below(n) needs n >= 1")
        return self.u32() % int(n)

    def between(self, lo: int, hi: int) -> int:
        """Integer in [lo, hi] inclusive."""
        return int(lo) + self.below(int(hi) - int(lo) + 1)

    def chance(self, p: float) -> bool:
        """True with probability p, decided by an integer threshold on a uint32 draw."""
        thresh = int(round(float(p) * 4294967296.0))
        return self.u32() < thresh

    def sample(self, n: int, m: int) -> list[int]:
        """m distinct indices from range(n) in draw order (partial Fisher-Yates)."""
        m = min(int(m), int(n))
        pool = list(range(int(n)))
        for i in range(m):
            j = i + self.below(n - i)
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:m]
