"""Replay recorder and world inspector: evaluator-side records stay out of the learner-visible stream; recorded
observations are exactly the learner's; packing is exact; the viewer page is self-contained."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.config import WorldConfig
from crucible6.env import cell_solid, observe, public_params
from crucible6.env.public import WITHHELD
from crucible6.visualization import trajectory_replay as TR

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=2)


@pytest.fixture(scope="module")
def world():
    params = gen.generate(CFG, 4242)
    return params, gen.initial_state(CFG, params, 4242)


def _replay(world, ticks=6, policy=None):
    params, s0 = world
    rec = TR.TrajectoryRecorder(CFG, params, replay_id="t", title="t", label="test", learner={"description": "x"},
                                world={"description": "test world"})
    return TR.rollout(CFG, params, s0, policy or TR.RandomActions(CFG, 1), ticks, rec)


FORBIDDEN = set(WITHHELD) | {k for k, _, _ in schema.state_fields(CFG)} | {"params", "seed", "world_seed", "laws"}


def test_learner_stream_has_only_learner_fields(world):
    r = _replay(world)
    lr = r["learner"]["index"]
    assert set(lr) <= set(TR.LEARNER_KEYS) | {f"out_{k}" for k in ("policy_probs", "value")}
    assert not (set(lr) & FORBIDDEN)
    ev = r["evaluator"]["index"]
    assert "cell_matter" in ev and "agent_energy" in ev                # privileged state lives evaluator-side only
    # the interface metadata a learner panel shows is configuration only
    meta = json.dumps(r["meta"]["interface"])
    for k in WITHHELD:
        assert f'"{k}"' not in meta


def test_learner_stream_independent_of_hidden_state(world):
    params, s0 = world
    obs = observe(np, CFG, public_params(params), s0, solid=cell_solid(np, CFG, params, s0))
    acts = np.arange(CFG.n_agents) % schema.n_actions(CFG)
    other = dict(params, species_mass=params["species_mass"] + 7, rx_delta_e=params["rx_delta_e"] * 0 + 3)
    parts = []
    for p in (params, other):
        rec = TR.TrajectoryRecorder(CFG, p, replay_id="t", title="t", label="l", learner={}, world={})
        rec.record(s0, obs, acts, reward=np.zeros(CFG.n_agents))
        parts.append(rec.finish(s0))
    assert parts[0]["learner"]["sha256"] == parts[1]["learner"]["sha256"]
    assert parts[0]["meta"]["privileged"] != parts[1]["meta"]["privileged"]


def test_recorded_observations_are_the_learners(world):
    params, _ = world
    r = _replay(world, ticks=5)
    ev, lr = TR.unpack(r["evaluator"]), TR.unpack(r["learner"])
    pub = public_params(params)
    for t in range(r["meta"]["n_ticks"]):
        st = {k: np.asarray(ev[k][t]).astype(np.asarray(world[1][k]).dtype) for k in TR.EVALUATOR_STATE_KEYS}
        full = {**st, **{k: v for k, v in world[1].items() if k not in st}}
        o = observe(np, CFG, pub, full, solid=cell_solid(np, CFG, params, full))
        np.testing.assert_array_equal(lr["obs_grid"][t], np.asarray(o["grid"], np.float32))
        np.testing.assert_array_equal(lr["obs_vec"][t], np.asarray(o["vec"], np.float32))
    assert lr["obs_grid"].shape[1:] == (CFG.n_agents,) + tuple(schema.obs_shapes(CFG)["grid"])
    assert lr["obs_vec"].shape[1:] == (CFG.n_agents,) + tuple(schema.obs_shapes(CFG)["vec"])


def test_actions_resolved_from_configuration():
    tab = TR.action_table(CFG)
    assert len(tab) == schema.n_actions(CFG)
    assert [a["id"] for a in tab] == list(range(schema.n_actions(CFG)))
    assert tab[0]["type"] == "WAIT"


def test_pack_round_trip_exact():
    rng = np.random.default_rng(0)
    arrs = {"f": rng.normal(size=(3, 4)).astype(np.float32), "i": rng.integers(-5, 70000, (5,)),
            "b": rng.integers(0, 2, (2, 2)).astype(bool)}
    back = TR.unpack(TR.pack(arrs))
    np.testing.assert_array_equal(back["f"], arrs["f"])
    np.testing.assert_array_equal(back["i"], arrs["i"])
    np.testing.assert_array_equal(back["b"], arrs["b"].astype(np.uint8))


def test_viewer_is_self_contained(world):
    page = TR.viewer_html([_replay(world, 3), _replay(world, 3, TR.WaitOnly(CFG))])
    assert "<script src" not in page
    assert not re.search(r"https?://", page)
    assert "PRIVILEGED" in page and "LEARNER-VISIBLE" in page
    with pytest.raises(ValueError):
        TR.viewer_html([{"schema": "other"}])


def test_learner_stream_within_v5_learner_keys(world):
    """When WS-LI's v5 env.experience is present, every learner-stream key maps to a LEARNER_BATCH_KEYS entry."""
    exp = pytest.importorskip("crucible6.env.experience")
    mapping = {"obs_grid": "grid", "obs_vec": "vec", "action": "action", "reward": "reward", "symbols": "utter",
               "out_value": "value", "out_policy_probs": "logp"}
    r = _replay(world, 2)
    assert {mapping[k] for k in r["learner"]["index"]} <= set(exp.LEARNER_BATCH_KEYS)
