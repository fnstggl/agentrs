"""Phase-1 acceptance (directive Part III 22; WORKSTREAMS_D 3) of the WS-WM v5 adapters on a real (small) world:
wm_dreamer, wm_mpc (learners.world_model_adapter), ppo_icm and ppo_rnd (learners.curiosity_adapter).

* observation isolation: only LEARNER_BATCH_KEYS reach the core's update; the learner state does not depend on the
  evaluator side of the environment;
* action validity against the configuration's ids (env.capabilities.action_space);
* byte-identical checkpoint save -> restore -> save, and identical continuation;
* actual parameter updates, with a frozen control (the same architecture at its random initialisation) that never
  changes and buffers nothing;
* frozen evaluation invariance: FrozenView act / observe leave knowledge_state() (weights, optimisers, replay buffer,
  counters, pending transitions) byte-identical; the harness's FrozenEvaluator on both paths;
* exact real / replayed / imagined accounting through benchmarks.runner.FusedRunner (core.accounting deltas, the
  core's real-transition count cross-checked by the harness) and ObjectRunner (UpdateReports): the core's own
  counters equal the harness's ledger; imagined and replayed never enter real experience;
* the predict_action_effect capability as WS-DX's capability scorer calls it (fresh learner from a checkpoint,
  FrozenView, a batch of first observations): status ok, a scoreable `reward`, knowledge unchanged.
"""
import json

import jax
import numpy as np
import pytest

from crucible6.benchmarks.runner import FrozenEvaluator, FusedRunner, ObjectRunner, RunConfig
from crucible6.config import WorldConfig
from crucible6.env import VecEnv
from crucible6.env.capabilities import action_space
from crucible6.env.experience import LEARNER_BATCH_KEYS, EpisodeClock, split_step
from crucible6.env.observation import ObservationLayout
from crucible6.env.pool import WorldPool
from crucible6.learn import PPOHParams
from crucible6.learn.wm import DreamerHParams
from crucible6.learn.wm.icm import ICMHParams
from crucible6.learners.curiosity_adapter import CuriosityLearner
from crucible6.learners.interface import EvaluationViolation, FrozenView, UpdateBudget, call_capability
from crucible6.learners.world_model_adapter import WorldModelLearner, WorldModelMPCLearner

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
WM = DreamerHParams(n_steps=8, deter=32, groups=4, classes=4, hidden=32, embed=32, conv_channels=4, vec_hidden=16,
                    dec_hidden=32, replay_rollouts=2, seq_batch=4, train_steps=2, imag_starts=16, horizon=3,
                    plan_horizon=2, plan_candidates=4, plan_iters=1, plan_elites=2, wm_lr=3e-3, actor_lr=3e-3)
WMN = DreamerHParams(**dict(WM.to_dict(), head_input="next"))
PPO = PPOHParams(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4, vec_hidden=8, lr=3e-3)
MAKE = {"wm_dreamer": lambda s: WorldModelLearner(WM, config=CFG, seed=s),
        "wm_dreamer_next": lambda s: WorldModelLearner(WMN, config=CFG, seed=s),
        "wm_mpc": lambda s: WorldModelMPCLearner(WM, config=CFG, seed=s),
        "ppo_icm": lambda s: CuriosityLearner("icm", PPO, ICMHParams(feat=8, hidden=16), config=CFG, seed=s),
        "ppo_rnd": lambda s: CuriosityLearner("rnd", PPO, config=CFG, seed=s)}
KINDS = sorted(MAKE)


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [11, 12, 13], workers=1)


def _env(pool, n=2, order="shuffle"):
    return VecEnv(CFG, "jax", n_worlds=n, mode="viability", pool=pool, horizon=10, order=order)


def _leaves_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def _loop(L, env, steps, key=0, call_update=True, obs=None, clock=None):
    """Object-path loop (as benchmarks.runner.ObjectRunner): v5 observation, validated action, Transition."""
    layout, space = ObservationLayout(CFG), action_space(CFG)
    B, A = env.n_worlds, env.n_agents
    if obs is None:
        obs = env.reset(jax.random.PRNGKey(key))
        clock = EpisodeClock(B, env.horizon)
        L.reset_episode_state(np.ones(B * A, bool))
    reps = []
    for _ in range(steps):
        a = L.act(layout.split({k: np.asarray(v) for k, v in obs.items()}))
        phys = np.asarray(a.physical_action_id).reshape(B, A)
        space.validate(type(a)(phys, a.communication_symbols))              # action validity (raises otherwise)
        assert phys.min() >= 0 and phys.max() < space.n_physical
        obs2, r, done, info = env.step(phys)
        tr, _ = split_step(obs, a, obs2, r, done, info, clock.step(info["world_done"]))
        L.observe(tr)
        L.reset_episode_state(np.asarray(done, bool).reshape(-1))
        if call_update:
            reps.append(L.update(UpdateBudget()))
        obs = obs2
    return reps, obs, clock


# ------------------------------------------------------------------------------------------------ isolation, actions
@pytest.mark.parametrize("kind", KINDS)
def test_only_learner_batch_keys_reach_the_core_and_actions_are_valid(kind, pool):
    L = MAKE[kind](0)
    seen = []
    orig = L.core.update

    def spy(ls, batch):
        seen.append(set(batch))
        return orig(ls, batch)

    L.core.update = spy
    reps, _, _ = _loop(L, _env(pool), 16)
    assert sum(r.performed for r in reps) == 2 and seen
    assert all(keys <= LEARNER_BATCH_KEYS for keys in seen), seen


def test_learner_state_does_not_depend_on_the_evaluator_side(pool):
    """Two environments that differ only in evaluator-side info (returned to the harness, never to the learner): the
    trained learners are bit-identical."""
    blobs = []
    for salt in (0.0, 1e6):
        env = _env(pool)
        step = env.step

        def noisy(actions, _step=step, _salt=salt):
            obs, r, done, info = _step(actions)
            return obs, r, done, dict(info, ep_return=np.asarray(info["ep_return"]) + _salt,
                                      ep_secret=np.full(np.shape(r), _salt))

        env.step = noisy
        L = MAKE["wm_dreamer"](1)
        _loop(L, env, 16)
        blobs.append(L.save_checkpoint())
    assert blobs[0] == blobs[1]


# ------------------------------------------------------------------------------------------------ checkpoints
@pytest.mark.parametrize("kind", KINDS)
def test_checkpoint_byte_identical_and_continues_identically(kind, pool):
    env = _env(pool)
    L = MAKE[kind](2)
    _, obs, clock = _loop(L, env, 11)                     # one update done, 3 steps pending
    blob = L.save_checkpoint()
    L2 = MAKE[kind](99)                                   # a different init seed: everything comes from the bytes
    L2.load_checkpoint(blob)
    assert L2.save_checkpoint() == blob
    assert L2.knowledge_state() == L.knowledge_state()
    es = env._impl.env_state                              # jax backend: ObjectEnv over the functional env
    c0 = EpisodeClock(env.n_worlds, env.horizon)
    c0.t = clock.t.copy()
    r1, _, _ = _loop(L, env, 6, obs=obs, clock=clock)
    env._impl.env_state = es
    r2, _, _ = _loop(L2, env, 6, obs=obs, clock=c0)
    assert [r.performed for r in r1] == [r.performed for r in r2] and any(r.performed for r in r1)
    assert L.save_checkpoint() == L2.save_checkpoint()


def test_checkpoint_header_mismatch_is_refused(pool):
    L = MAKE["wm_dreamer"](3)
    _loop(L, _env(pool), 8)
    blob = L.save_checkpoint()
    for other in (MAKE["ppo_icm"](3), MAKE["wm_dreamer_next"](3), WorldModelLearner(WM, config=CFG, seed=3,
                                                                                     frozen=True)):
        with pytest.raises(ValueError):
            other.load_checkpoint(blob)


def test_replay_free_checkpoint_is_smaller_and_declared(pool):
    full, lean = MAKE["wm_dreamer"](4), WorldModelLearner(WM, config=CFG, seed=4, checkpoint_replay=False)
    for L in (full, lean):
        _loop(L, _env(pool), 16)
    assert _leaves_equal(full.state["params"], lean.state["params"])          # same training
    b_lean = lean.save_checkpoint()
    assert len(b_lean) < len(full.save_checkpoint())
    L2 = WorldModelLearner(WM, config=CFG, seed=0, checkpoint_replay=False)
    L2.load_checkpoint(b_lean)
    assert L2.save_checkpoint() == b_lean and int(L2.state["extra"]["rb"]["size"]) == 0
    L3 = MAKE["wm_dreamer"](0)                            # a replay-carrying learner may load it (evaluation):
    L3.load_checkpoint(b_lean)                            # same weights, empty replay, declared by the core header
    assert _leaves_equal(L3.state["params"], lean.state["params"]) and int(L3.state["extra"]["rb"]["size"]) == 0


# ------------------------------------------------------------------------------------------------ updates vs frozen
@pytest.mark.parametrize("kind", KINDS)
def test_parameters_change_under_update(kind, pool):
    L = MAKE[kind](5)
    p0 = jax.tree_util.tree_map(np.asarray, L.state["params"])
    reps, _, _ = _loop(L, _env(pool), 8)
    assert reps[-1].performed and reps[-1].gradient_updates > 0
    changed = [not np.array_equal(a, np.asarray(b)) for a, b in zip(jax.tree_util.tree_leaves(p0),
                                                                    jax.tree_util.tree_leaves(L.state["params"]))]
    assert np.mean(changed) > 0.5, np.mean(changed)
    if kind.startswith("wm_"):                                  # every component of the model-based learner moves
        for part in ("wm", "actor", "critic"):
            assert not _leaves_equal(p0[part], L.state["params"][part]), part


def test_frozen_control_never_changes_and_buffers_nothing(pool):
    F = WorldModelLearner(WM, config=CFG, seed=5, frozen=True)
    T = MAKE["wm_dreamer"](5)
    assert _leaves_equal(F.state["params"], T.state["params"])               # same random initialisation
    k0 = F.knowledge_state()
    p0 = jax.tree_util.tree_map(np.asarray, F.state["params"])
    reps, _, _ = _loop(F, _env(pool), 24)
    assert not any(r.performed for r in reps) and all("frozen" in r.skipped_reason for r in reps)
    assert F.buffered_steps() == 0 and F.knowledge_state() == k0 and _leaves_equal(p0, F.state["params"])
    d = F.describe_architecture()
    assert d["trains"] is False and d["compute_counters"]["gradient_updates"] == 0
    assert np.abs(np.asarray(F.state["hidden"])).sum() > 0                   # it does act with its recurrent state


# ------------------------------------------------------------------------------------------------ frozen evaluation
@pytest.mark.parametrize("kind", KINDS)
def test_frozen_view_changes_episode_state_only(kind, pool):
    L = MAKE[kind](6)
    _loop(L, _env(pool), 12)                                   # trained once, 4 steps pending
    k0, n0 = L.knowledge_state(), L.buffered_steps()
    p0 = jax.tree_util.tree_map(np.asarray, L.state["params"])
    o0 = jax.tree_util.tree_map(np.asarray, L.state["opt_state"])
    h0 = np.asarray(L.state["hidden"]).copy()
    view = FrozenView(L)
    _loop(view, _env(pool, order="sequential"), 20, call_update=False)
    assert L.knowledge_state() == k0 and L.buffered_steps() == n0
    assert _leaves_equal(p0, L.state["params"]) and _leaves_equal(o0, L.state["opt_state"])
    assert not np.array_equal(h0, np.asarray(L.state["hidden"]))           # episode state did move
    with pytest.raises(EvaluationViolation):
        view.update(UpdateBudget())
    view.close()
    assert not L.evaluation_mode


def test_knowledge_state_sees_learning_but_not_episode_state(pool):
    L = MAKE["wm_dreamer"](7)
    _loop(L, _env(pool), 7)
    k0 = L.knowledge_state()
    L.reset_episode_state(None)                                 # episode state only
    assert L.knowledge_state() == k0
    _loop(L, _env(pool), 1)                                     # 8th step: buffer grows, then the update learns
    assert L.knowledge_state() != k0


@pytest.mark.parametrize("path", ["fused", "object"])
def test_frozen_evaluator_both_paths(path, pool):
    L = MAKE["wm_dreamer"](8)
    _loop(L, _env(pool), 16)
    blob = L.save_checkpoint()
    fe_eval = _env(pool, n=3, order="sequential").functional()
    out = FrozenEvaluator(fe_eval, lambda: MAKE["wm_dreamer"](0), path=path)(blob)
    assert out["evaluation_path"] == path and out["knowledge_state_unchanged"] and out["frozen"]
    assert 0 < out["evaluation_transitions"] <= 10 * 9


# ------------------------------------------------------------------------------------------------ accounting
@pytest.mark.parametrize("kind", ["wm_dreamer", "wm_mpc", "ppo_icm"])
def test_fused_runner_accounts_exactly(kind, pool, tmp_path):
    L = MAKE[kind](9)
    fe = _env(pool).functional()
    fe_eval = _env(pool, n=3, order="sequential").functional()
    rc = RunConfig(run_id=kind, out_dir=tmp_path / kind, max_transitions=600, budgets=(100, 300), chunk=2,
                   keep_checkpoints=False, world_id="test/wm-pool", experiment_id="WS-WM/test")
    a0 = L.core.accounting(L.state)
    res = FusedRunner(L, fe, rc, evaluator=FrozenEvaluator(fe_eval, lambda: MAKE[kind](0))).run()
    a1 = L.core.accounting(L.state)
    run = res["experience"]["run"]
    assert run["agent_environment_transitions"] == a1["agent_environment_transitions"] - a0[
        "agent_environment_transitions"] > 0                                 # harness count == the core's own count
    assert run["agent_environment_transitions"] + run["inactive_slot_steps"] == res["chunks"] * 2 * 8 * 6
    for k_run, k_core in (("gradient_updates", "gradient_updates"), ("replayed_transitions", "replayed_transitions"),
                          ("imagined_model_transitions", "imagined_model_transitions")):
        assert run[k_run] == a1[k_core] - a0[k_core], k_run
    assert run["learner_updates"] == res["chunks"] * 2
    if kind.startswith("wm_"):
        assert run["imagined_model_transitions"] == run["learner_updates"] * WM.train_steps * WM.imag_starts \
            * WM.horizon > run["agent_environment_transitions"]
        assert 0 < run["replayed_transitions"] < a1["consumed_transitions"]
    else:
        assert run["imagined_model_transitions"] == 0
        assert run["replayed_transitions"] == run["agent_environment_transitions"] * (PPO.update_epochs - 1)
    comp = res["compute"]
    assert comp["training_flops"] > 0 and comp["inference_flops"] > 0
    assert (comp["planning_flops"] > 0) == (kind == "wm_mpc")
    assert res["evaluations"] and all(e["knowledge_state_unchanged"] for e in res["evaluations"])
    assert run["evaluation_transitions"] == sum(e["evaluation_transitions"] for e in res["evaluations"])
    # lifetime experience travels with the checkpoint (meta) into the next learner
    L2 = MAKE[kind](0)
    L2.load_checkpoint(L.save_checkpoint())
    assert L2.meta["experience"]["lifetime"]["agent_environment_transitions"] == run["agent_environment_transitions"]
    lines = (tmp_path / kind / "run_record.jsonl").read_text().splitlines()
    assert len(lines) >= 4 and all(json.loads(x)["run_id"] == kind for x in lines)


def test_fused_runner_frozen_control(pool, tmp_path):
    F = WorldModelLearner(WM, config=CFG, seed=10, frozen=True)
    p0 = jax.tree_util.tree_map(np.asarray, F.state["params"])
    rc = RunConfig(run_id="frozen", out_dir=tmp_path / "frozen", max_transitions=200, budgets=(100,), chunk=2,
                   keep_checkpoints=False, world_id="test/wm-pool", experiment_id="WS-WM/test")
    res = FusedRunner(F, _env(pool).functional(), rc).run()
    run = res["experience"]["run"]
    assert run["agent_environment_transitions"] > 0 and run["gradient_updates"] == 0
    assert run["imagined_model_transitions"] == 0 and _leaves_equal(p0, F.state["params"])


def test_object_runner_accounts_exactly(pool, tmp_path):
    L = MAKE["wm_dreamer"](11)
    rc = RunConfig(run_id="obj", out_dir=tmp_path / "obj", max_transitions=300, budgets=(100,), chunk=1,
                   rollout_steps=8, keep_checkpoints=False, world_id="test/wm-pool", experiment_id="WS-WM/test")
    res = ObjectRunner(L, _env(pool), rc).run()
    run = res["experience"]["run"]
    acc = L.core.accounting(L.state)
    assert run["imagined_model_transitions"] == acc["imagined_model_transitions"] > 0
    assert run["replayed_transitions"] == acc["replayed_transitions"]
    assert run["gradient_updates"] == acc["gradient_updates"]
    assert acc["agent_environment_transitions"] + sum(int(np.asarray(s["valid"]).sum()) for s in L._pending) == \
        run["agent_environment_transitions"]                    # the core counts what reached an update


# ------------------------------------------------------------------------------------------------ capabilities
@pytest.mark.parametrize("kind", ["wm_dreamer", "wm_dreamer_next"])
def test_predict_action_effect_as_the_capability_scorer_calls_it(kind, pool):
    L = MAKE[kind](12)
    _loop(L, _env(pool), 16)
    blob = L.save_checkpoint()
    env = _env(pool, n=3, order="sequential")
    o = env.reset(jax.random.PRNGKey(0))
    obs = {k: np.asarray(v).reshape((-1,) + np.asarray(v).shape[2:]) for k, v in o.items()}   # Q = 9 queries
    actions = np.arange(9, dtype=np.int32) % action_space(CFG).n_physical
    F = MAKE[kind](0)
    F.load_checkpoint(blob)
    k0 = F.knowledge_state()
    fv = FrozenView(F)
    fv.act(obs)
    fv.reset_episode_state(None)
    res = call_capability(fv, "predict_action_effect", obs, actions)
    assert res.status == "ok", res.error
    r = np.asarray(res.value["reward"])
    assert r.shape == (9,) and np.all(np.isfinite(r))
    assert np.asarray(res.value["next_observation"]["grid"]).shape == (9,) + tuple(obs["grid"].shape[1:])
    assert F.knowledge_state() == k0
    bad = call_capability(fv, "predict_action_effect", obs, np.full(9, 999, np.int32))
    assert bad.status == "failed"
    pf = call_capability(fv, "predict_future", [{k: v[0] for k, v in obs.items()}] * 2, [1, 2, 3], 3)
    assert pf.status == "ok" and np.asarray(pf.value["reward"]).shape == (3, 1)


def test_phase2_factories():
    from crucible6.learn.wm.dreamer import PHASE2_HP
    from crucible6.learners.curiosity_adapter import make_curiosity_learner
    from crucible6.learners.world_model_adapter import make_wm_learner
    L = make_wm_learner("wm_dreamer", CFG, 3, WM)
    F = make_wm_learner("wm_dreamer_frozen", CFG, 3, WM)
    assert L.trains and not F.trains and L.core.hp == WM and _leaves_equal(L.state["params"], F.state["params"])
    assert make_wm_learner("wm_mpc", CFG, 3, WM).name == "wm_mpc"
    assert make_wm_learner("wm_dreamer", CFG, 3).core.hp == PHASE2_HP
    C = make_curiosity_learner("ppo_icm", CFG, 3, PPO)
    assert C.name == "ppo_icm" and C.core.inner.hp == PPO and C.seed == 3
    with pytest.raises(ValueError):
        make_wm_learner("dreamer", CFG, 0)
