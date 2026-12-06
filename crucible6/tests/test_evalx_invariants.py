"""E2 transition checker: silent on real reference transitions, and each injected fault is caught (power)."""
import copy
from collections import Counter

import numpy as np
import pytest

from crucible6 import ref, schema
from crucible6.evalx import worlds as W
from crucible6.evalx.invariants import ALL_CHECKS, FAULTS, TransitionChecker, certainly_solid_at_move, inject
from crucible6.evalx.policies import ChemistPolicy, HashRandomPolicy, OnlineLearner


@pytest.fixture(scope="module")
def dense_world():
    w = W.generate("dense", 9_990_001)
    return W.CONFIGS["dense"], w["params"], w["state0"]


def test_checker_silent_on_reference_and_faults_detected(dense_world):
    cfg, params, s0 = dense_world
    chk = TransitionChecker(cfg, params, s0)
    pol = ChemistPolicy(cfg, params, 5)
    s = s0
    found = Counter()
    for t in range(300):
        a = pol(s)
        sn, ev = ref.step(cfg, params, s, a)
        for f, need in FAULTS.items():
            if found[f]:
                continue
            inj = inject(f, cfg, params, s, sn, ev)
            if inj is None:
                continue
            c2 = copy.copy(chk)
            c2.coverage = Counter()
            got = c2.check(s, a, *inj)
            assert all(n in got for n in need), (f, got)
            found[f] += 1
        assert chk.check(s, a, sn, ev) == [], t
        s = sn
    assert chk.coverage["react_ok"] > 0 and chk.coverage["transitions"] == 300
    missing = [f for f in FAULTS if not found[f]]
    assert missing in ([], ["move_into_heavy_cell"], ["resurrection"], ["move_into_heavy_cell", "resurrection"])


def test_solid_bound_is_sound(dense_world):
    """A heavy cell certainly blocks a move unless enough could have been grasped from it this tick."""
    cfg, params, s0 = dense_world
    s = {k: np.array(v, copy=True) for k, v in s0.items()}
    mass = params["species_mass"].astype(np.int64)
    y, x = (int(v) for v in s["agent_pos"][0])
    s["agent_dir"][0] = 1
    tx = x + 1 if x + 1 < cfg.width else x - 1
    s["agent_dir"][0] = 1 if tx == x + 1 else 3
    k = int(np.argmax(mass))
    s["cell_terrain"][y, tx] = 0
    s["cell_matter"][y, tx] = 0
    s["cell_matter"][y, tx, k] = (cfg.solid_mass + mass[k] - 1) // mass[k]        # just solid
    ev = {"actions": np.zeros(cfg.n_agents, np.int32), "ok": np.zeros(cfg.n_agents, np.int32)}
    assert certainly_solid_at_move(cfg, mass, s, ev, 0, y, tx)
    # another agent facing that cell grasped from it this tick: no longer certain
    s["agent_alive"][1] = 1
    s["agent_pos"][1] = (y + 1, tx) if y + 1 < cfg.height else (y - 1, tx)
    s["agent_dir"][1] = 0 if s["agent_pos"][1][0] == y + 1 else 2
    ev["actions"][1] = schema.a_grasp(cfg, k)
    ev["ok"][1] = 1
    assert not certainly_solid_at_move(cfg, mass, s, ev, 0, y, tx)


def test_policies_deterministic_and_learner_state_round_trips():
    cfg = W.CONFIGS["default"]
    w = W.generate("default", 9_990_002)
    p, s0 = w["params"], w["state0"]
    a = HashRandomPolicy(cfg, 3)(s0)
    assert np.array_equal(a, HashRandomPolicy(cfg, 3)(s0)) and a.min() >= 0 and a.max() < cfg.n_actions
    L1, L2 = OnlineLearner(cfg, p, 9), OnlineLearner(cfg, p, 9)
    s = s0
    for _ in range(30):
        a1 = L1.act(s)
        s, _ = ref.step(cfg, p, s, a1)
    L2.load(L1.save())
    assert L2.save() == L1.save()
    assert np.array_equal(L1.act(s), L2.act(s))
    assert len(ALL_CHECKS) == len(set(ALL_CHECKS))
