"""Law-expression budget (contract v2.1 section 4). Dependency-free on purpose: ``crucible6.config`` may import it
(``M2Config.law: LawBudget``) without an import cycle, and nothing here imports another crucible6 module.

All fields are integers (probabilities are per-1024), so the budget enters the world's spec hash exactly.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LawBudget:
    """Bounds of the generated reaction-condition expressions. Larger budgets give structurally richer conditions:
    the size target of every condition is drawn uniformly in [3, size_max], so expected size and nesting grow with
    the budget; the bytecode length per condition is L = size_max."""
    depth_max: int = 4           # D: nodes on the longest root-to-leaf path (a leaf has depth 1)
    size_max: int = 8            # S: nodes per expression = bytecode length L (postfix, one word per node)
    const_bits: int = 9          # constants c: |c| < 2**const_bits, magnitude class drawn log-uniformly
    shift_max: int = 4           # SHR amounts k in [1, shift_max]
    p_const_1024: int = 256      # P(int leaf is a constant) * 1024
    p_neg_1024: int = 128        # P(constant is negated) * 1024
    nontrivial_1024: int = 32    # root true-fraction on the probe bank must lie in [q, 1 - q], q = this / 1024
    max_tries: int = 64          # attempts per size target before the target is lowered by one
    family_weights: tuple = (1, 1, 1, 1)   # relative weights of read families (heat, excite, bond, matter)
    stack_max: int = 8           # machine stack slots M = max(3, min(stack_max, (2L + 1) // 3)); deeper trees rejected

    def __post_init__(self):
        if not (2 <= self.depth_max <= 16):
            raise ValueError("depth_max must be in [2, 16]")
        if not (3 <= self.size_max <= 128):
            raise ValueError("size_max must be in [3, 128]")
        if not (0 <= self.const_bits <= 24):
            raise ValueError("const_bits must be in [0, 24]")
        if not (1 <= self.shift_max <= 31):
            raise ValueError("shift_max must be in [1, 31]")
        for name in ("p_const_1024", "p_neg_1024"):
            if not (0 <= getattr(self, name) <= 1024):
                raise ValueError(f"{name} must be in [0, 1024]")
        if not (0 <= self.nontrivial_1024 < 512):
            raise ValueError("nontrivial_1024 must be in [0, 512)")
        if self.max_tries < 1:
            raise ValueError("max_tries must be >= 1")
        if not (3 <= self.stack_max <= 64):
            raise ValueError("stack_max must be in [3, 64]")
        w = tuple(int(x) for x in self.family_weights)
        if len(w) != 4 or min(w) < 0 or sum(w) <= 0:
            raise ValueError("family_weights must be 4 non-negative integers with a positive sum")
        object.__setattr__(self, "family_weights", w)

    @property
    def length(self) -> int:
        """Bytecode length L per condition."""
        return int(self.size_max)


def budget_of(cfg) -> LawBudget:
    """The world's law budget: ``cfg.m2.law`` when the config carries one (contract v2.1 section 5), else defaults."""
    m2 = getattr(cfg, "m2", None)
    law = getattr(m2, "law", None) if m2 is not None else None
    return law if isinstance(law, LawBudget) else LawBudget()


def conditions_enabled(cfg) -> bool:
    """``cfg.m2.law_conditions`` (default True for v2 worlds); v1 worlds (m2 = None) have no conditions."""
    m2 = getattr(cfg, "m2", None)
    if m2 is None:
        return False
    return bool(getattr(m2, "law_conditions", True))
