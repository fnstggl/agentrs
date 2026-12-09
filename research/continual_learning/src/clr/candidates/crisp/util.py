"""Small helpers shared by IMPL-B's candidate learners (clr.candidates.crisp, clr.candidates.certgate)."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import numpy as np


def state_nbytes(o: Any) -> int:
    """Bytes of a state tree under the evaluator's rule (clr.evalx.accounting.measure_state_file): every array leaf at
    its stored dtype (nbytes), every non-array leaf at the length of the JSON encoding clr.verify.save_state gives it
    (int -> decimal string, float -> hex string, str, bool, None = 4). Computed in memory so that a learner's
    self-reported ``persistent_bytes`` equals what the evaluator measures from the saved file."""
    if isinstance(o, Mapping):
        return sum(state_nbytes(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(state_nbytes(v) for v in o)
    if isinstance(o, (np.ndarray, np.generic)):
        return int(np.asarray(o).nbytes)
    if isinstance(o, bool):
        return len(json.dumps(o))
    if isinstance(o, int):
        return len(json.dumps(str(o)))
    if isinstance(o, float):
        return len(json.dumps(o.hex()))
    if isinstance(o, str):
        return len(json.dumps(o))
    if o is None:
        return 4
    raise TypeError(f"unsupported state leaf {type(o).__name__}")


def seed_of(*parts: Any) -> int:
    """Deterministic 32-bit seed from a tuple of labels (no global RNG, no wall clock)."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "little")


def rng_of(*parts: Any) -> np.random.Generator:
    """The SYN-WILD prototypes' seeded generator (crisp0.py `_rng`): sha256 of the joined labels, first 8 bytes."""
    h = hashlib.sha256(("|".join(map(str, parts))).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))
