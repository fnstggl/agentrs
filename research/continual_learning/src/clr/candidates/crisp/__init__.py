"""CRISP-lite (IMPL-B, Phase 5): clr.evalx learner for CRISP (reviews/R3/SYN-WILD/DESIGN.md), operator CRISP-0c
(sealed, seal_revert) + the Round-4 changes; pool-vs-isolate rule as the design's (``crisp-design``) or ADV-EMP's
POST-HOC 100-nat Bayes-factor threshold (``crisp-posthoc100``). Scope: E-B7 and E-B3. Factories:
``clr.candidates.crisp:build_design``, ``clr.candidates.crisp:build_posthoc100`` (or ``build`` with ``arm=``).
README.md documents every deviation and Round-4 change; READY lists factories, families and the dev-seed grid."""
from .learner import ARMS, CrispLearner, build, build_design, build_posthoc100

__all__ = ["ARMS", "CrispLearner", "build", "build_design", "build_posthoc100"]
