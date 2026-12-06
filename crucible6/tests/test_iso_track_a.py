"""Isolation does not change the experiment (E11.C12, small regression size): a Track A PPO learner trained through
the jailed learner/simulator topology equals, bit for bit, the same driver against an in-process VecEnv; a different
learner seed differs (the comparison is sensitive)."""
import os

import pytest

from crucible6.config import WorldConfig
from crucible6.iso import bundle, fs

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")

EXP = {"cfg": WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=24).to_json(), "backend": "ref",
       "n_worlds": 2, "mode": "viability", "horizon": 24, "order": "shuffle", "reset_seed": 7,
       "seeds": [101, 102, 103], "seed": 3, "n_updates": 2,
       "hp": {"hidden": 32, "conv_channels": 8, "vec_hidden": 16, "n_steps": 8, "n_minibatches": 2,
              "update_epochs": 2}}
CORES = sorted(os.sched_getaffinity(0))[:4]          # the run's own CPUs (roles may not leave them)


def test_isolated_training_equals_in_process_training_bit_for_bit():
    a = bundle.in_process(EXP, CORES)
    b = bundle.isolated(EXP, CORES)
    cmp = bundle.compare(a, b)
    assert cmp == {"steps": 16, "first_divergent_step": None, "trace_equal": True, "curve_equal": True,
                   "params_equal": True, "opt_equal": True}, cmp
    assert b["learner_uid"] != b["simulator_uid"] and 0 not in (b["learner_uid"], b["simulator_uid"])
    assert not a["x64"]
    ops = {f["op"] for f in b["audit"]}
    assert ops == {"hello", "reset", "step"}, ops
    c = bundle.in_process(dict(EXP, seed=4), CORES)
    assert not bundle.compare(a, c)["params_equal"]
