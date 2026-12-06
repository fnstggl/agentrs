"""Counter-based draws for crucible6.formal, bit-identical to crucible6.rng.hash4 but numpy-free.

A draw is a pure function of (seed, tick, STREAM_FORMAL, index). STREAM_FORMAL = 6 is new (crucible6.rng defines
streams 1-5; the lead is asked to reserve 6 there, see docs/status/H.json). Each use owns a distinct `tick`
(phase) so adding draws to one use never shifts another.
"""
from __future__ import annotations

STREAM_FORMAL = 6
_M = 0xFFFFFFFF

# phases (the tick argument)
PH_GEN = 1            # formal.gen: foundation draws
PH_GEN_WALK = 2       # formal.gen: admitted seed walk
PH_DERIVE = 3         # formal.provers.derive: forward random derivation
PH_SELECT = 4         # formal.provers: target selection order
PH_MUTATE = 5         # formal.mutate: proof mutations
PH_CASES = 6          # formal.mmdiff: differential case generation
PH_ENV = 7            # formal.env: goal sampling (reserved)
PH_BUDGET = 8         # E8 T5: hash-chosen step budgets
PH_F0_MODELS = 9      # f0.f0_models_strong: random F0 test models
PH_WALK = 10          # E8/v2 T10: kernel-guided random proofs and random hypotheses
PH_AGENT = 11         # E8/v2 T12: random FormalEnv agent


def mix32(x: int) -> int:
    x &= _M
    x ^= x >> 16
    x = (x * 0x7FEB352D) & _M
    x ^= x >> 15
    x = (x * 0x846CA68B) & _M
    return x ^ (x >> 16)


def hash4(seed: int, tick: int, stream: int, index: int) -> int:
    h = mix32((seed & _M) ^ 0x9E3779B9)
    h = mix32(h ^ (tick & _M))
    h = mix32(h ^ ((tick >> 32) & _M))
    h = mix32(h ^ (stream & _M))
    return mix32(h ^ (index & _M))


class Draws:
    """Sequential draws of one (seed, phase): the i-th call uses index i."""

    def __init__(self, seed: int, phase: int):
        self.seed, self.phase, self.i = int(seed), int(phase), 0

    def u32(self) -> int:
        v = hash4(self.seed, self.phase, STREAM_FORMAL, self.i)
        self.i += 1
        return v

    def below(self, n: int) -> int:
        """Integer in [0, n) (modulo; bias < n / 2**32)."""
        return self.u32() % n if n > 1 else (self.u32() and 0)

    def between(self, lo_hi) -> int:
        lo, hi = lo_hi
        return lo + self.below(hi - lo + 1)

    def chance(self, p1024: int) -> bool:
        return self.u32() % 1024 < p1024
