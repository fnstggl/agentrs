"""v5 adapters of the WS-WM learners (learners.world_model_adapter, learners.curiosity_adapter): the object path
(act / observe / update over env.experience Transitions), UpdateReport accounting (imagined and replayed apart from
real experience), budgets never exceeded, byte-identical checkpoints mid-rollout, describe_architecture, optional
capabilities (ok / unavailable / failed), the fused core."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6.env.capabilities import Action
from crucible6.env.experience import split_step
from crucible6.env.functional import ObjectEnv
from crucible6.env.observation import ObservationLayout
from crucible6.learn import PPOHParams
from crucible6.learn.toy import bandit
from crucible6.learn.wm import DreamerHParams
from crucible6.learn.wm.icm import ICMHParams
from crucible6.learners.curiosity_adapter import CuriosityLearner
from crucible6.learners.interface import (FusedCore, UpdateBudget, call_capability,
                                          validate_architecture_description)
from crucible6.learners.world_model_adapter import WorldModelLearner, WorldModelMPCLearner

WM = DreamerHParams(n_steps=8, deter=32, groups=4, classes=4, hidden=32, embed=32, conv_channels=4, vec_hidden=16,
                    dec_hidden=32, replay_rollouts=2, seq_batch=4, train_steps=2, imag_starts=16, horizon=3,
                    plan_horizon=2, plan_candidates=4, plan_iters=1, plan_elites=2)
PPO = PPOHParams(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4, vec_hidden=8)
FE = bandit(n_worlds=4, n_agents=2, n_actions=4, ep_len=8)
N = 8


def _run(L, steps, key=0, E=None, obs=None):
    """Drive the adapter through the object path; returns (reports, env, last obs)."""
    if E is None:
        E = ObjectEnv(FE)
        obs = E.reset(jax.random.PRNGKey(key))
    reps = []
    for _ in range(steps):
        a = L.act(obs)
        assert isinstance(a, Action) and a.physical_action_id.shape == (4, 2) and a.communication_symbols is None
        obs2, r, done, info = E.step(np.asarray(a.physical_action_id))
        tr, ev = split_step(obs, a, obs2, r, done, info, horizon_hit=np.zeros(4, bool))
        assert "ep_return" not in tr._fields and "ep_return" in ev.info      # evaluator record stays apart
        L.observe(tr)
        reps.append(L.update(UpdateBudget()))
        obs = obs2
    return reps, E, obs


@pytest.mark.parametrize("make", [lambda: WorldModelLearner(WM), lambda: CuriosityLearner("icm", PPO, ICMHParams(
    feat=8, hidden=16)), lambda: CuriosityLearner("rnd", PPO)], ids=["wm", "icm", "rnd"])
def test_object_path_accounting_and_architecture(make):
    L = make()
    L.initialize(FE, 0)
    reps, _, _ = _run(L, 16)
    done = [r for r in reps if r.performed]
    assert len(done) == 2 and all(r.skipped_reason for r in reps if not r.performed)   # one update per 8 steps
    real = 8 * N                                                       # every bandit slot is active
    for r in done:
        assert r.gradient_updates > 0 and r.training_flops > 0 and r.consumed_transitions > 0
        if L.name == "wm_dreamer":
            assert r.imagined_transitions == WM.train_steps * WM.imag_starts * WM.horizon
            assert r.consumed_transitions == WM.train_steps * WM.seq_batch * WM.n_steps
            assert r.replayed_transitions < r.consumed_transitions
        else:
            assert r.imagined_transitions == 0
            assert r.consumed_transitions == real * PPO.update_epochs
            assert r.replayed_transitions == real * (PPO.update_epochs - 1)
            assert {"reward_ext_mean", "reward_int_raw"} <= set(r.metrics)
    d = L.describe_architecture()
    validate_architecture_description(d)
    cc = d["compute_counters"]
    assert cc["learner_counted_agent_environment_transitions"] == 2 * real
    assert cc["imagined_transitions"] == sum(r.imagined_transitions for r in done)
    assert cc["replayed_transitions"] == sum(r.replayed_transitions for r in done)
    assert d["parameter_count"] > 0 and d["external_memory"]["bytes"] > 0 and d["trains"]
    assert isinstance(L.fused_core(), FusedCore) and L.fused_core() is L.core


def test_budget_is_never_exceeded():
    L2 = WorldModelLearner(WM)
    L2.initialize(FE, 1)
    reps, E, obs = _run(L2, 7)
    assert not any(r.performed for r in reps)                 # waiting for a full rollout of n_steps
    act = L2.act(obs)
    obs2, r, done, info = E.step(np.asarray(act.physical_action_id))
    L2.observe(split_step(obs, act, obs2, r, done, info, np.zeros(4, bool))[0])
    rep = L2.update(UpdateBudget(gradient_steps=1))
    assert not rep.performed and "gradient_updates" in rep.skipped_reason
    rep = L2.update(UpdateBudget(imagined_transitions=10))
    assert not rep.performed and "imagined" in rep.skipped_reason
    rep = L2.update(UpdateBudget(gradient_steps=3 * WM.train_steps))
    assert rep.performed and rep.gradient_updates == 3 * WM.train_steps


def test_checkpoint_byte_identical_mid_rollout_and_continues_identically():
    L = WorldModelLearner(WM)
    L.initialize(FE, 2)
    _, E, obs = _run(L, 11)                                   # one update done, 3 steps pending
    blob = L.save_checkpoint()
    L2 = WorldModelLearner(WM)
    L2.initialize(FE, 2)
    L2.load_checkpoint(blob)
    assert L2.save_checkpoint() == blob
    env_state = E.env_state
    r1, _, _ = _run(L, 6, E=E, obs=obs)
    E.env_state = env_state
    r2, _, _ = _run(L2, 6, E=E, obs=obs)
    assert [r.performed for r in r1] == [r.performed for r in r2] and any(r.performed for r in r1)
    assert L.save_checkpoint() == L2.save_checkpoint()
    with pytest.raises(ValueError):
        C = CuriosityLearner("icm", PPO)
        C.initialize(FE, 2)
        C.load_checkpoint(blob)


def test_capabilities_ok_unavailable_failed():
    L = WorldModelLearner(WM)
    L.initialize(FE, 3)
    _run(L, 8)
    E = ObjectEnv(FE)
    o0 = E.reset(jax.random.PRNGKey(5))
    one = {k: v[0, 0] for k, v in o0.items()}                 # a single actor's observation
    assert L.capabilities() == frozenset({"predict_future", "predict_action_effect", "plan"})
    res = call_capability(L, "predict_future", [one, one], [1, 2, 3], 2, action_history=[0])
    assert res.status == "ok" and res.value["obs_mean"]["grid"].shape == (2, 1, 3, 3, 1)
    # toy layouts have no previous_action field: without an action history the call fails (declared, raised)
    res = call_capability(L, "predict_future", [one, one], [1, 2], 2)
    assert res.status == "failed" and "previous_action" in res.error
    res = call_capability(L, "predict_future", [one], [7], 1)        # invalid action id for this configuration
    assert res.status == "failed"
    res = call_capability(L, "predict_action_effect", one, Action(jnp.asarray(2), None))
    assert res.status == "ok" and np.isfinite(float(res.value["reward_mean"]))
    res = call_capability(L, "plan", one)
    assert res.status == "ok" and res.value["actions"].shape == (WM.plan_horizon,) and res.value["planning_flops"] > 0
    res = call_capability(L, "plan", one, UpdateBudget(planning_flops=1.0))
    assert res.status == "failed"                                     # would exceed the planning budget
    for c in ("propose_goal", "discover_skill", "consolidate"):
        assert call_capability(L, c, one).status == "unavailable"
    C = CuriosityLearner("icm", PPO)
    C.initialize(FE, 3)
    assert C.capabilities() == frozenset()
    assert call_capability(C, "predict_future", [one], [1], 1).status == "unavailable"


def test_v5_observation_form_equals_packed_form():
    layout = ObservationLayout(FE)
    obs = ObjectEnv(FE).reset(jax.random.PRNGKey(6))
    A, B = WorldModelLearner(WM), WorldModelLearner(WM)
    A.initialize(FE, 4)
    B.initialize(FE, 4)
    a1 = A.act(obs)
    a2 = B.act(layout.split({k: np.asarray(v) for k, v in obs.items()}))
    np.testing.assert_array_equal(np.asarray(a1.physical_action_id), np.asarray(a2.physical_action_id))
    # reset_episode_state zeroes the masked actors' recurrent state only
    h = np.asarray(A.state["hidden"]).copy()
    m = np.zeros(N, bool)
    m[:3] = True
    A.reset_episode_state(m)
    assert np.all(np.asarray(A.state["hidden"])[:3] == 0) and np.array_equal(np.asarray(A.state["hidden"])[3:], h[3:])


def test_mpc_adapter_counts_planning():
    L = WorldModelMPCLearner(WM)
    L.initialize(FE, 5)
    reps, _, _ = _run(L, 8)
    assert reps[-1].performed
    cc = L.describe_architecture()["compute_counters"]
    assert cc["planning_flops"] > 0 and cc["imagined_transitions"] > 0
