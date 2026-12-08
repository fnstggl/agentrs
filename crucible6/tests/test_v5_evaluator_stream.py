"""Evaluator-side event stream (lead request for WS-DX / WS-FAM, 2026-12-08):

* names and shapes are those of the WS-DX rollout engine (discovery.rollout REC_KEYS / WORLD_KEYS, c6/dx-1);
* values agree with the world, the environment info and the learner's own observation of the same tick;
* learner inputs (observations, batch, parameters, recurrent state) are bit-identical with the stream on and off,
  on the fused training path, the fused rollout-only path and the object path; no stream key enters a learner batch;
* the stream files carry exact lifetime transition indices, are append-only with sha256 per chunk, mode 0700;
* the optional mechanism-detector hook (4 or 5 outputs) and its per-episode memory;
* off by default (nothing computed); v2 / v3 worlds refuse it; knowledge_state_sha256 for verifiers.
"""
import hashlib
import os
import stat

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6 import schema
from crucible6.benchmarks.runner import FusedRunner, ObjectRunner, RunConfig
from crucible6.config import M2Config, WorldConfig
from crucible6.env import VecEnv
from crucible6.env.experience import (EV_REC_KEYS, EV_SLOT_KEYS, EV_WORLD_KEYS, LEARNER_BATCH_KEYS, EvaluatorStream,
                                      EvaluatorStreamError, check_learner_batch)
from crucible6.env.pool import WorldPool
from crucible6.learn import PPOHParams
from crucible6.learners.baselines import RandomLearner
from crucible6.learners.interface import FrozenView
from crucible6.learners.ppo_adapter import RecurrentPPO

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
SMALL = PPOHParams(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4, vec_hidden=8, lr=3e-3)
# discovery.rollout on c6/dx-1 (b17c0a36e), verbatim
WS_DX_REC_KEYS = ("actions", "valid", "ok", "credited", "r_star", "react_tried", "denergy", "energy", "pos", "dir",
                  "carry_units", "obs_proj")
WS_DX_WORLD_KEYS = ("rx_cell", "rx_agent")


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [11, 12, 13], workers=1)


def _leaves_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def test_names_and_shapes_follow_ws_dx(pool):
    assert EV_REC_KEYS == tuple(k for k in WS_DX_REC_KEYS if k != "obs_proj")   # obs_proj: WS-DX's own leak test
    assert EV_WORLD_KEYS == WS_DX_WORLD_KEYS
    E = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, evaluator_events=True)
    assert E.evaluator_events and E.functional().evaluator_events and "ev" in E.functional().info_keys
    E.reset(jax.random.PRNGKey(0))
    _, _, _, info = E.step(np.zeros((2, 3), np.int32))
    ev = info["ev"]
    assert set(ev) == set(EV_REC_KEYS + EV_WORLD_KEYS + EV_SLOT_KEYS)
    R = pool.padded_params()["rx_reactants"].shape[1]
    for k in EV_REC_KEYS:
        assert ev[k].shape == ((2, 3, 2) if k == "pos" else (2, 3)), k
    assert ev["rx_cell"].shape == ev["rx_agent"].shape == (2, R) and ev["slot_world"].shape == ev["tick"].shape == (2,)
    assert "ev" not in LEARNER_BATCH_KEYS and not (set(ev) - {"valid"}) & LEARNER_BATCH_KEYS   # valid = active mask


def test_off_by_default_and_v1_only(pool):
    E = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)
    assert not E.evaluator_events and "ev" not in E.functional().info_keys
    E.reset(jax.random.PRNGKey(0))
    assert "ev" not in E.step(np.zeros((2, 3), np.int32))[3]
    cfg2 = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, m2=M2Config())
    from crucible6.env.vecenv import make_functional
    with pytest.raises(NotImplementedError):
        make_functional(cfg2, pool, 2, "viability", 10, evaluator_events=True)
    with pytest.raises(NotImplementedError):
        VecEnv(CFG, "ref", n_worlds=2, mode="viability", pool=pool, horizon=10, evaluator_events=True)


def test_values_agree_with_world_info_and_observation(pool):
    E = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, evaluator_events=True)
    obs = E.reset(jax.random.PRNGKey(0))
    vec = schema.obs_vec_fields(CFG)
    key = jax.random.PRNGKey(3)
    react = schema.a_react(CFG)
    t_world = np.zeros(2, np.int64)
    seen_world = set()
    for _ in range(40):
        key, k = jax.random.split(key)
        a = np.asarray(jax.random.randint(k, (2, 3), 0, schema.n_actions(CFG)), np.int32)
        obs2, r, done, info = E.step(a)
        ev = info["ev"]
        np.testing.assert_array_equal(ev["actions"], a)
        np.testing.assert_array_equal(ev["valid"], info["valid"])
        np.testing.assert_array_equal(ev["credited"], np.rint(info["chem_step"]).astype(np.int32))
        v = ev["valid"]
        # pre-tick body state as the learner observed it at this tick (internal vector of its observation)
        np.testing.assert_allclose((ev["energy"] / 1000.0)[v], obs["vec"][..., vec.index("energy")][v], atol=1e-6)
        np.testing.assert_allclose((ev["carry_units"] / CFG.carry_cap)[v],
                                   obs["vec"][..., vec.index("carry_total")][v], atol=1e-6)
        np.testing.assert_array_equal(ev["react_tried"], v & (a == react))
        assert np.all((ev["r_star"] < 0) | (ev["react_tried"] & (ev["ok"] == 1)))
        np.testing.assert_array_equal(ev["rx_agent"].sum(-1), (ev["r_star"] >= 0).sum(-1))
        np.testing.assert_array_equal(ev["tick"], t_world)
        assert (ev["rx_cell"] >= 0).all() and ((ev["pos"] >= 0) & (ev["pos"] < 12)).all()
        seen_world |= set(ev["slot_world"].tolist())
        t_world = np.where(info["world_done"], 0, t_world + 1)
        obs = obs2
    assert len(seen_world) == 3                                       # resets moved slots to other pool worlds


def _ppo_run(fe, tmp_path, name, stream=None):
    L = RecurrentPPO(CFG, 7, hp=SMALL)
    r = FusedRunner(L, fe, RunConfig(experiment_id="test/v5", run_id=name, out_dir=tmp_path / name, max_transitions=150, chunk=2, budgets=(),
                                     keep_checkpoints=False), evaluator_stream=stream)
    return L, r, r.run()


def test_learner_inputs_are_identical_with_the_stream_on_and_off(pool, tmp_path):
    off = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
    on = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, evaluator_events=True).functional()
    # fused training path (FusedTrainer with / without the info sink)
    La, ra, resa = _ppo_run(off, tmp_path, "off")
    st = EvaluatorStream(tmp_path / "ev-ppo", "on", CFG, pool)
    Lb, rb, resb = _ppo_run(on, tmp_path, "on", st)
    assert _leaves_equal(La.state, Lb.state)                          # params, optimiser, rng, recurrent state
    assert _leaves_equal(ra.carry[5], rb.carry[5]) and _leaves_equal(ra.carry[4]["state"], rb.carry[4]["state"])
    assert resa["experience"]["run"] == resb["experience"]["run"]
    assert st.n == resb["experience"]["run"]["learner_updates"]
    # fused rollout-only path
    out = []
    for fe, stream in ((off, None), (on, EvaluatorStream(tmp_path / "ev-rnd", "on", CFG))):
        L = RandomLearner(CFG, 0)
        r = FusedRunner(L, fe, RunConfig(experiment_id="test/v5", run_id=f"rnd{stream is None}", out_dir=tmp_path / f"r{stream is None}",
                                         max_transitions=200, rollout_steps=10, budgets=(), keep_checkpoints=False),
                        evaluator_stream=stream)
        r.run()
        out.append(r.carry)
    assert _leaves_equal(out[0], out[1])
    # object path
    acts = []
    for ev_on in (False, True):
        env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, evaluator_events=ev_on)
        L = RandomLearner(CFG, 0)
        seen = []
        orig = L.act

        def spy(o, orig=orig, seen=seen):
            a = orig(o)
            seen.append((L.layout.merge(o), np.asarray(a.physical_action_id)))
            return a
        L.act = spy
        ObjectRunner(L, env, RunConfig(experiment_id="test/v5", run_id=f"o{ev_on}", out_dir=tmp_path / f"o{ev_on}", max_transitions=100,
                                       rollout_steps=10, budgets=(), keep_checkpoints=False),
                     evaluator_stream=EvaluatorStream(tmp_path / "ev-obj", "o", CFG) if ev_on else None).run()
        acts.append(seen)
    assert len(acts[0]) == len(acts[1])
    for (o0, a0), (o1, a1) in zip(*acts):
        assert _leaves_equal(o0, o1) and np.array_equal(a0, a1)


def test_no_stream_key_reaches_a_learner_batch(pool):
    from crucible6.learn import PPORNN
    from crucible6.learn.train import FusedTrainer
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, evaluator_events=True).functional()
    seen = []

    class Spy(PPORNN):
        def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None):
            seen.append(sorted(batch))
            return super().update_ex(params, opt_state, extra, batch, rng, axis_name=axis_name)

    L = Spy(CFG, 0, hp=SMALL)
    tr = FusedTrainer(fe, L, chunk=1, info_sink_keys=("ev",))
    tr.run(L.init(), 1, jax.random.PRNGKey(0), jax.random.PRNGKey(1))
    assert seen and tr.last_side["ev"]["valid"].shape == (1, SMALL.n_steps, 2, 3)
    for keys in seen:
        check_learner_batch(dict.fromkeys(keys))
        assert "ev" not in keys and not set(keys) & set(EV_REC_KEYS + EV_WORLD_KEYS + EV_SLOT_KEYS) - {"valid"}


def test_stream_files_exact_transition_index_and_integrity(pool, tmp_path):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, evaluator_events=True).functional()
    d = tmp_path / "stream"
    st = EvaluatorStream(d, "run-s", CFG, pool)
    L = RandomLearner(CFG, 0)
    res = FusedRunner(L, fe, RunConfig(experiment_id="test/v5", run_id="s", out_dir=tmp_path / "s", max_transitions=300, rollout_steps=10,
                                       chunk=2, budgets=(), keep_checkpoints=False), evaluator_stream=st).run()
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    header, chunks = EvaluatorStream.read(d)
    assert header["run_id"] == "run-s" and header["pool"]["n_worlds"] == 3 and header["exact_transitions"]
    assert len(chunks) == 2 * res["chunks"]                            # one file per rollout of 10 steps
    total = 0
    for c in chunks:
        ti = c["transition_index"]
        assert ti.shape == (10, 2) and (ti[:, 0] == ti[:, 1]).all() and ti[0, 0] == total
        per = c["rec/valid"].reshape(10, -1).sum(1)
        np.testing.assert_array_equal(ti[1:, 0] - ti[:-1, 0], per[:-1])
        total += int(per.sum())
    assert total == res["experience"]["run"]["agent_environment_transitions"]
    z = np.load(d / "pool_params.npz")
    assert np.array_equal(z["params/1/rx_reactants"], pool.params[1]["rx_reactants"])
    with pytest.raises(EvaluatorStreamError):
        EvaluatorStream(d, "again", CFG)                               # append-only: never reopened
    f = d / "chunk-000000.npz"
    raw = bytearray(f.read_bytes())
    raw[len(raw) // 2] ^= 0xFF                                        # (a zip's last bytes are already zero)
    f.write_bytes(bytes(raw))
    with pytest.raises(EvaluatorStreamError):
        EvaluatorStream.read(d)


def _toy_detector(n_out):
    def det(p, s0, s1, ev, cum):
        tried = (s0["agent_alive"] > 0) & (s1["agent_last_action"] == schema.a_react(CFG))
        cum2 = cum + tried.astype(jnp.int64)
        trig = jnp.any(tried, axis=-1)
        out = (trig, trig, cum2, jnp.any(cum2 > 1, axis=-1))
        return out + (tried,) if n_out == 5 else out
    return det


@pytest.mark.parametrize("n_out", [4, 5])
def test_detector_hook_and_episode_memory(pool, n_out):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10,
                evaluator_events={"detector": _toy_detector(n_out)}).functional()
    es, _ = fe.reset(jax.random.PRNGKey(0))
    step = jax.jit(fe.step)
    react = schema.a_react(CFG)
    cum = np.zeros((2, 3), np.int64)
    for t in range(25):
        es, _, _, _, info = step(es, np.full((2, 3), react if t % 3 else 0, np.int32))
        ev = jax.device_get(info["ev"])
        tried = ev["react_tried"]
        np.testing.assert_array_equal(ev["disc_trigger"], tried.any(-1))
        cum = cum + tried
        np.testing.assert_array_equal(ev["disc_stage"], (cum > 1).any(-1))
        assert ("disc_agents" in ev) == (n_out == 5)
        if n_out == 5:
            np.testing.assert_array_equal(ev["disc_agents"], tried)
        cum = np.where(np.asarray(info["world_done"])[:, None], 0, cum)      # memory restarts with the episode
        np.testing.assert_array_equal(np.asarray(es["disc_cum"]), cum)


def test_knowledge_state_sha256_through_frozen_view():
    L = RecurrentPPO(CFG, 0, hp=SMALL)
    v = FrozenView(L)
    assert v.knowledge_state_sha256() == hashlib.sha256(L.knowledge_state()).hexdigest()
    v.close()
