"""Reviewer: test_evalx_t5c.py::test_t5c_size_spot_check's own computation (seed 7, 600 draws, the simulation's
world generator, bound 0.03) with T5c's ALPHA raised: the spot-check alone cannot see a 5x or 25x looser level.
Usage: python spotcheck_alpha.py"""
import importlib.util
from pathlib import Path

import numpy as np

from crucible6.evalx.science import t5c as T5

SIM = Path(__file__).resolve().parents[3] / "evidence" / "raw" / "C6-SCI-3-T5-sim-20261207" / "t5follow.py"
spec = importlib.util.spec_from_file_location("t5follow", SIM)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
for a in (0.002, 0.01, 0.05):
    T5.ALPHA = a
    g = np.random.default_rng(7)
    rej = 0
    for _ in range(600):
        n, e, eo = S.world(g, 12, "ln1", 32, 0.5, 0.5)
        r = T5.t5c(e, [int(o.sum()) for o in eo], S.pop_rate(0.5, 0.5), S.B)
        rej += r["status"] == "OK" and r["calibration_rejects"]
    print(f"ALPHA {a}: spot-check rejection {rej / 600:.4f}; test passes (<= 0.03): {rej / 600 <= 0.03}")
