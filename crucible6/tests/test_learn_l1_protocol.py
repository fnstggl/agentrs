"""L1 protocol helpers (crucible6/scripts/l1_common.py): seed-set disjointness and the preregistered statistics."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
C = pytest.importorskip("l1_common")


def test_seed_sets_disjoint_and_deterministic():
    tr = set(C.train_seeds())
    ev = C.eval_seeds(salt="secret-a")
    pv = C.eval_seeds(pilot=True)
    assert len(tr) == C.N_TRAIN_WORLDS and len(ev) == len(set(ev)) == C.N_EVAL_WORLDS
    assert not tr & set(ev) and not tr & set(pv) and not set(ev) & set(pv)
    assert all(s >= 2**31 for s in ev) and all(s < 2**31 for s in tr)
    assert ev == C.eval_seeds(salt="secret-a") != C.eval_seeds(salt="secret-b")
    assert C.seed_commitment(ev) != C.seed_commitment(C.eval_seeds(salt="secret-b"))


def test_paired_bootstrap_and_holm():
    g = np.random.default_rng(0)
    pos = C.paired_bootstrap(1.0 + g.normal(0, 1, 128))
    null = C.paired_bootstrap(g.normal(0, 1, 128))
    assert pos["ci95"][0] > 0 and pos["p_one_sided"] < 0.001
    assert null["ci95"][0] < 0 < null["ci95"][1]
    adj = C.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adj["a"] == (pytest.approx(0.04), True)            # 4 * 0.01
    assert adj["c"] == (pytest.approx(0.09), False)           # max(0.04, 3 * 0.03) -> not rejected
    assert adj["b"][1] is False and adj["d"][1] is False      # step-down stops at the first non-rejection
