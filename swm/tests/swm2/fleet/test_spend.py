"""The reading of spend.py: no room is reported when all ways are equal, however many there are; planted room is found."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import spend as S  # noqa: E402


def made(better=0.0, seed=0, n=32):
    r = np.random.default_rng(seed)
    unit = r.normal(0.82, 0.01, n)
    return {k: [unit + 0.003 * abs(i - 2) - (better if k == "64 x 4" else 0) + r.normal(0, 0.006, n) for i in range(len(S.LRS))] for k in S.WAYS}


def test_room_is_found_and_not_invented():
    r = S.read(made(0.01))
    assert r["reading"] == "ROOM: 64 x 4" and r["units"] == 32
    assert sum(S.read(made(0.0, s))["reading"].startswith("ROOM") for s in range(200)) <= 6


def test_every_way_costs_the_same():
    """Mean updates of a lesson: networks of nominal length 32 or 64 make 48 or 80."""
    cost = {k: w["M"] * w["B"] * np.mean([T // w.get("part", 1) + 16 for T in (32, 64)]) for k, w in S.WAYS.items()}
    assert max(cost.values()) / min(cost.values()) < 1.09, cost
