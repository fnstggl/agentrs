"""Observatory labelling of learners into the architecture categories of DIRECTIVE Part 5 §31.

This is a display grouping chosen by the observatory (not a claim by any team). Ordered regex rules; first match wins.
"""
from __future__ import annotations

import re

CATEGORIES = [
    "existing CAM", "fine-tuning", "replay", "joint training", "analytic learning", "ICL",
    "protected sparse memory", "modular world model", "protected nonlinear (H3)", "regularisation",
    "gradient/output projection", "expansion/isolation", "plasticity maintenance", "frozen/retrieval",
    "fresh/random reference", "model-free RL", "proposed hybrid variant", "other",
]

RULES = [
    (r"(?i)^cam\b|cam[_-]?live", "existing CAM"),
    (r"(?i)\bV[0-6]\b|hybrid-v", "proposed hybrid variant"),
    (r"(?i)joint", "joint training"),
    (r"(?i)replay|^mir\b|^mir\[|derpp|clear", "replay"),
    (r"(?i)^ewc|^si$|^si\[", "regularisation"),
    (r"(?i)^a?gem\b|^a?gem\[|^ogd|^gpm|evron", "gradient/output projection"),
    (r"(?i)^pnn|^experts", "expansion/isolation"),
    (r"(?i)^cbp|^redo|^snp", "plasticity maintenance"),
    (r"(?i)frozen|^knn", "frozen/retrieval"),
    (r"(?i)^random|^fresh$", "fresh/random reference"),
    (r"(?i)^fqi", "model-free RL"),
    (r"(?i)finetune|^ft$|mlp_seq|mlp-ft|tilesgd|rfsgd", "fine-tuning"),
    (r"ICL", "ICL"),
    (r"(?i)psm", "protected sparse memory"),
    (r"(?i)mechlib|^fml|^tml|^oa\b|^oa-|^oa$", "modular world model"),
    (r"(?i)^nsp|^kns|^psp|evo-repair", "protected nonlinear (H3)"),
    (r"(?i)aen|analytic|rfexact|rfridge|dictridge|ridge|ftl|lace|routed|hybrid|kernel|sketch|tpr|dense|wta|arrow|"
     r"approx|rff|linear", "analytic learning"),
]


def family(learner: str) -> str:
    for pat, cat in RULES:
        if re.search(pat, learner):
            return cat
    return "other"
