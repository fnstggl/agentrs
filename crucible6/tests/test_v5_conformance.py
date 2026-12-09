"""v5 conformance of every actual learner adapter in the harness (RECOVERY_DIRECTIVE section 4 WS-LI; contract v5
sections 4-6): random, frozen, constant (learners.baselines), recurrent PPO (learners.ppo_adapter), CAM-baseline
(learners.cam_adapter, tiny configuration), the WS-WM world-model learners (learners.world_model_adapter: Dreamer-style
and CEM-planning) and curiosity learners (learners.curiosity_adapter: PPO + ICM, PPO + RND).

One parametrised test per adapter checks, through benchmarks.runner:
* isolation: the learner's inputs (act observations, observe Transitions) and actions are bit-identical with the
  evaluator-side event stream on and off; act receives only v5 observation fields and observe only the 7 Transition
  fields; the adapter is a valid v5 Learner with a resolvable run identity (name, version, seed);
* action validity: every action is a valid physical id of the configuration (the harness also validates each step);
* checkpoints: save -> load -> save is byte-identical and the restored learner acts identically;
* learning: a training adapter's knowledge_state changes under the object-path harness (and the fused path where it
  has a fused core); a control's (random, frozen, constant) never does;
* frozen-checkpoint evaluation (object path, and fused where available): knowledge_state byte-identical, the training
  learner's checkpoint untouched, evaluation transitions counted apart from experience.
"""
import copy

import jax
import numpy as np
import pytest

from crucible6.benchmarks.evaluator_stream import EvaluatorStream, provenance_observer
from crucible6.benchmarks.runner import FrozenEvaluator, FusedRunner, ObjectRunner, RunConfig, learner_version
from crucible6.config import WorldConfig
from crucible6.env import VecEnv
from crucible6.env.capabilities import Action, action_space
from crucible6.env.experience import Transition
from crucible6.env.observation import Observation, ObservationLayout
from crucible6.env.pool import WorldPool
from crucible6.learn import PPOHParams
from crucible6.learners.interface import Learner, validate_architecture_description

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
PPO = PPOHParams(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4, vec_hidden=8, lr=3e-3)
CAM_TINY = {"model": {"d": 32, "dh": 48, "layers": 1, "heads": 2, "dk": 16, "dv": 16, "mem_slots": 16, "skills": 4,
                      "ds": 8, "da": 16, "ens": 2}, "seg_len": 4, "threads": 2}


def _wm_hp():
    from crucible6.learn.wm import DreamerHParams
    return DreamerHParams(n_steps=8, deter=32, groups=4, classes=4, hidden=32, embed=32, conv_channels=4,
                          vec_hidden=16, dec_hidden=32, replay_rollouts=2, seq_batch=4, train_steps=2, imag_starts=16,
                          horizon=3, plan_horizon=2, plan_candidates=4, plan_iters=1, plan_elites=2)


def _make(name: str, seed: int = 0):
    from crucible6.learners.baselines import ConstantLearner, FrozenLearner, RandomLearner
    from crucible6.learners.ppo_adapter import RecurrentPPO
    if name == "random":
        return RandomLearner(CFG, seed)
    if name == "frozen":
        return FrozenLearner(CFG, seed, hp=PPO)
    if name == "constant":
        return ConstantLearner(CFG, seed)
    if name == "recurrent_ppo":
        return RecurrentPPO(CFG, seed, hp=PPO)
    if name == "cam":
        from crucible6.learners.cam_adapter import CamAdapter
        L = CamAdapter("CAM-baseline", overrides=copy.deepcopy(CAM_TINY))
    elif name == "wm_dreamer":
        from crucible6.learners.world_model_adapter import WorldModelLearner
        L = WorldModelLearner(_wm_hp())
    elif name == "wm_mpc":
        from crucible6.learners.world_model_adapter import WorldModelMPCLearner
        L = WorldModelMPCLearner(_wm_hp())
    elif name == "ppo_icm":
        from crucible6.learn.wm.icm import ICMHParams
        from crucible6.learners.curiosity_adapter import CuriosityLearner
        L = CuriosityLearner("icm", PPO, ICMHParams(feat=8, hidden=16))
    elif name == "ppo_rnd":
        from crucible6.learners.curiosity_adapter import CuriosityLearner
        L = CuriosityLearner("rnd", PPO)
    else:
        raise KeyError(name)
    L.initialize(CFG, seed)
    return L


ADAPTERS = {  # name -> (trains, has fused core)
    "random": (False, True), "frozen": (False, True), "constant": (False, True), "recurrent_ppo": (True, True),
    "cam": (True, False), "wm_dreamer": (True, True), "wm_mpc": (True, True), "ppo_icm": (True, True),
    "ppo_rnd": (True, True)}


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [11, 12, 13], workers=1)


def _rc(tmp_path, name, **kw):
    kw.setdefault("keep_checkpoints", False)
    return RunConfig(experiment_id="test/v5/conformance", world_id="test/pool", run_id=name,
                     out_dir=tmp_path / name, **kw)


def _spied(L, log):
    """Record every learner input and action (by wrapping the bound methods; the learner itself is unchanged)."""
    layout = ObservationLayout(CFG)
    act, observe = L.act, L.observe

    def spy_act(o):
        assert isinstance(o, (Observation, dict)), type(o)
        if isinstance(o, dict):
            assert set(o) == {"grid", "vec"}
        a = act(o)
        assert isinstance(a, Action)
        log.append(("act", jax.tree_util.tree_map(np.asarray, layout.merge(o) if isinstance(o, Observation) else o),
                    np.asarray(a.physical_action_id).copy()))
        return a

    def spy_observe(tr):
        assert type(tr) is Transition and tr._fields == ("observation_t", "action_t", "observation_t_plus_1",
                                                         "declared_reward", "terminated", "truncated", "active")
        log.append(("observe", tuple(np.asarray(x) for x in (tr.declared_reward, tr.terminated, tr.truncated,
                                                              tr.active))))
        return observe(tr)
    L.act, L.observe = spy_act, spy_observe
    return L


def _same(a, b) -> bool:
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


@pytest.mark.parametrize("name", sorted(ADAPTERS))
def test_adapter_conformance(name, pool, tmp_path):
    trains, fused = ADAPTERS[name]
    L0 = _make(name)
    assert isinstance(L0, Learner)
    validate_architecture_description(L0.describe_architecture())
    assert L0.describe_architecture()["trains"] == trains and (L0.fused_core() is not None) == fused
    assert learner_version(L0) is not None and isinstance(L0.name, str) and L0.seed == 0
    k_init = L0.knowledge_state()
    space = action_space(CFG)

    # ---- object path: training run with the event stream on / off, frozen evaluation of every checkpoint
    fe_eval = VecEnv(CFG, "jax", n_worlds=3, mode="viability", pool=pool, horizon=10, order="sequential").functional()
    logs, results, learners = {}, {}, {}
    for ev_on in (True, False):
        env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10,
                     step_observer=provenance_observer(CFG) if ev_on else None)
        log = []
        L = _spied(_make(name), log)
        ev = FrozenEvaluator(fe_eval, lambda: _make(name, 1), n_steps=10, path="object")
        run_id = f"{name}-obj"
        stream = EvaluatorStream(tmp_path / f"stream-{ev_on}", run_id, CFG, pool) if ev_on else None
        results[ev_on] = ObjectRunner(L, env, _rc(tmp_path / str(ev_on), run_id, max_transitions=192, rollout_steps=8,
                                                  budgets=(96,)), evaluator=ev, evaluator_stream=stream).run()
        logs[ev_on], learners[ev_on] = log, L
    assert len(logs[True]) == len(logs[False]) > 0
    for x, y in zip(logs[True], logs[False]):                         # isolation: identical inputs and actions
        assert x[0] == y[0] and _same(x[1:], y[1:])
    acts = np.stack([x[2] for x in logs[True] if x[0] == "act"])
    assert np.all(space.is_valid_physical(acts))
    res, L = results[True], learners[True]
    run = res["experience"]["run"]
    assert run["agent_environment_transitions"] >= 192 and run["evaluation_transitions"] > 0
    assert res["evaluations"] and all(e["knowledge_state_unchanged"] and e["evaluation_mode"] == "frozen_weights"
                                      for e in res["evaluations"])
    if trains:
        assert run["learner_updates"] >= 1 and run["gradient_updates"] > 0
        assert L.knowledge_state() != k_init                          # parameters were updated
    else:
        assert run["learner_updates"] == 0 and L.knowledge_state() == k_init   # the control never changes
    assert learners[False].knowledge_state() == L.knowledge_state()   # the stream changed nothing in learning

    # ---- checkpoints: byte-identical round trip, identical acting after restore
    blob = L.save_checkpoint()
    L2, L3 = _make(name, 1), _make(name, 2)
    L2.load_checkpoint(blob)
    assert L2.save_checkpoint() == blob
    L3.load_checkpoint(blob)
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)
    obs = ObservationLayout(CFG).split({k: np.asarray(v) for k, v in env.reset(jax.random.PRNGKey(5)).items()})
    np.testing.assert_array_equal(np.asarray(L2.act(obs).physical_action_id), np.asarray(L3.act(obs).physical_action_id))

    # ---- frozen evaluation of the trained checkpoint (object path; fused where the adapter has a fused core)
    for path in ("object",) + (("fused",) if fused else ()):
        out = FrozenEvaluator(fe_eval, lambda: _make(name, 3), n_steps=10, path=path)(blob)
        assert out["knowledge_state_unchanged"] and out["evaluation_path"] == path and out["frozen"]
        assert out["evaluation_transitions"] > 0 and out["evaluation_environment_ticks"] == 30
    assert L.save_checkpoint() == blob                                # evaluation never touches the training learner

    # ---- fused path: learning happens / the control does not change
    if fused:
        Lf = _make(name)
        kf = Lf.knowledge_state()
        fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
        rf = FusedRunner(Lf, fe, _rc(tmp_path, f"{name}-fused", max_transitions=96, budgets=())).run()
        assert (Lf.knowledge_state() != kf) == trains
        rr = rf["experience"]["run"]
        assert rr["agent_environment_transitions"] + rr["inactive_slot_steps"] == rr["environment_ticks"] * 3
        assert rr["terminated"] + rr["truncated"] == rr["episodes_completed"]
        if trains:
            assert rr["gradient_updates"] > 0 and rr["learner_updates"] >= 1
