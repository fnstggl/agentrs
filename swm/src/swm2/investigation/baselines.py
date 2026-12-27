"""Strong conventional opponents, tuned on training tasks only: the best single rule in three families, and a greedy portfolio."""
from __future__ import annotations

import numpy as np
import torch

from . import lab as L
from . import rule as R
from . import sources as S
from .scorer import Scorer

BOX = {"adamw": {"power": 1.0, "scope": 1.0, "nesterov": -1.0, "relative": -1.0, "tilt": 0.0, "bias": 0.0},
       "sgdm": {"power": -1.0, "scope": 1.0, "relative": -1.0, "tilt": 0.0, "bias": 0.0, "beta2": 0.0}, "free": {}}


def clamp(z, family):
    z = np.clip(z, -1, 1)
    for k, v in BOX[family].items():
        z[:, R.NAMES.index(k)] = v
    return z


def finals(spec, z, seeds=1, first=5000):
    """Private final loss ratios of rules on a TRAINING task (its private rows are the label source of meta-training)."""
    return Scorer(spec).score(z, seeds, every=spec.T, first=first)[:, :, -1].mean(1)


def ranks(y, ref):
    """Shortfall against the reference rows of the same task, in units that no single task can dominate."""
    return np.clip(y - ref, -1.0, 1.0)


def usable(split, arch, n, salt, start=0):
    out, i = [], start
    while len(out) < n:
        sp = L.draw(split, arch, i, salt)
        i += 1
        try:
            S.build(sp.source, sp.target, sp.norm, sp.seed % 97)
        except (ValueError, FileNotFoundError):
            continue
        out.append(sp)
    return out
