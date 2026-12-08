"""Phase-1 checks of the v5 harness (directive Part III sections 6, 12, 22; WORKSTREAMS_D section 3):

* the wrapped recurrent PPO is bit-identical to learn.train.FusedTrainer for the same seed and keys, with frozen
  evaluations interleaved (evaluation cannot perturb training);
* checkpoint save -> restore -> save is byte-identical for random, frozen and PPO, and the restored learner acts
  identically;
* parameters change under update (fused and object paths); the frozen control's never do;
* the frozen-checkpoint evaluation hook cannot update weights or memory (FrozenView, serialisation check, a cheating
  learner is caught) and its transitions are counted separately;
* log-spaced checkpoint targets, throughput cut, and lifetime experience carried by checkpoints.
"""
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6.benchmarks.runner import FrozenEvaluator, FusedRunner, ObjectRunner, RunConfig
from crucible6.benchmarks.step_accounting import read_run_record
from crucible6.config import WorldConfig
from crucible6.env import VecEnv
from crucible6.env.pool import WorldPool
from crucible6.learn import PPOHParams, PPORNN
from crucible6.learn.train import FusedTrainer
from crucible6.learners.baselines import ConstantLearner, FrozenLearner, RandomLearner
from crucible6.learners.interface import EvaluationViolation, FrozenView, UpdateBudget
from crucible6.learners.ppo_adapter import RecurrentPPO

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
SMALL = PPOHParams(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4, vec_hidden=8, lr=3e-3)


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [11, 12, 13], workers=1)


@pytest.fixture(scope="module")
def fe(pool):
    return VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, order="shuffle").functional()


@pytest.fixture(scope="module")
def fe_eval(pool):
    return VecEnv(CFG, "jax", n_worlds=3, mode="viability", pool=pool, horizon=10, order="sequential").functional()


def _leaves_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def _rc(tmp_path, name, **kw):
    kw.setdefault("keep_checkpoints", False)
    kw.setdefault("world_id", "test/pool")
    return RunConfig(experiment_id="test/v5", run_id=name, out_dir=tmp_path / name, **kw)


def test_wrapped_ppo_is_bit_identical_to_fused_trainer(fe, fe_eval, tmp_path):
    core = PPORNN(CFG, 7, hp=SMALL)
    ls_d, carry_d, curve_d = FusedTrainer(fe, core, chunk=2).run(core.init(), 6, jax.random.PRNGKey(3),
                                                                  jax.random.PRNGKey(4))
    N, T = fe.n_worlds * fe.n_agents, SMALL.n_steps
    total = sum(int(round(r["valid_frac"] * T * N)) for r in curve_d)
    L = RecurrentPPO(CFG, 7, hp=SMALL)
    ev = FrozenEvaluator(fe_eval, lambda: RecurrentPPO(CFG, 7, hp=SMALL), n_steps=10)
    runner = FusedRunner(L, fe, _rc(tmp_path, "bitwise", max_transitions=total, chunk=2, env_key=3, rollout_key=4,
                                    budgets=(10, 30, 100)), evaluator=ev)
    res = runner.run()
    assert len(runner.chunk_walls) == 3 and res["termination_reason"] == "budget_reached"
    for k in ("params", "opt_state", "rng", "hidden", "n_updates"):
        assert _leaves_equal(ls_d[k], L.state[k]), k
    assert _leaves_equal(carry_d, runner.carry)                       # env state, obs, recurrent state, keys
    assert res["experience"]["run"]["agent_environment_transitions"] == total
    assert len(res["evaluations"]) >= 3                               # evaluations interleaved with training


def test_chunking_does_not_change_ppo_numerics(fe, tmp_path):
    """FusedTrainer with chunk=1 and chunk=3 (and the runner calling it chunk by chunk) agree bit for bit."""
    outs = []
    for chunk in (1, 3):
        core = PPORNN(CFG, 5, hp=SMALL)
        ls, carry, _ = FusedTrainer(fe, core, chunk=chunk).run(core.init(), 3, jax.random.PRNGKey(0),
                                                               jax.random.PRNGKey(1))
        outs.append(ls)
    assert _leaves_equal(outs[0]["params"], outs[1]["params"])


@pytest.mark.parametrize("kind", ["random", "frozen", "ppo"])
def test_checkpoint_save_restore_is_byte_identical(kind, fe, tmp_path):
    make = {"random": lambda: RandomLearner(CFG, 1), "frozen": lambda: FrozenLearner(CFG, 1, hp=SMALL),
            "ppo": lambda: RecurrentPPO(CFG, 1, hp=SMALL)}[kind]
    L = make()
    FusedRunner(L, fe, _rc(tmp_path, f"ck-{kind}", max_transitions=100, chunk=1, budgets=())).run()
    obs = jax.device_get(fe.reset(jax.random.PRNGKey(9))[1])
    if not L.trains:                                                  # non-zero recurrent state, pending starts
        L.act(obs)
    L.reset_episode_state(np.array([True, False, False, True, False, False]))
    b1 = L.save_checkpoint()
    L2 = make()
    assert L2.save_checkpoint() != b1                                 # the comparison is sensitive
    L2.load_checkpoint(b1)
    assert L2.save_checkpoint() == b1
    a1, a2 = L.act(obs), L2.act(obs)
    np.testing.assert_array_equal(np.asarray(a1.physical_action_id), np.asarray(a2.physical_action_id))
    assert _leaves_equal(L.state, L2.state)
    other = FrozenLearner(CFG, 1, hp=SMALL) if kind != "frozen" else RecurrentPPO(CFG, 1, hp=SMALL)
    with pytest.raises(ValueError):
        other.load_checkpoint(b1)
    with pytest.raises(ValueError):
        type(L)(WorldConfig(height=12, width=12, n_agents=3, n_sources=2, horizon=10), 1,
                **({} if kind == "random" else {"hp": SMALL})).load_checkpoint(b1)


def test_parameters_change_under_update_and_frozen_control_does_not(fe, pool, tmp_path):
    P = RecurrentPPO(CFG, 2, hp=SMALL)
    F = FrozenLearner(CFG, 2, hp=SMALL)
    p0 = jax.tree_util.tree_map(np.asarray, P.state["params"])
    assert _leaves_equal(p0, F.state["params"])                       # matched control: identical initial weights
    rp = FusedRunner(P, fe, _rc(tmp_path, "upd-ppo", max_transitions=200, chunk=2, budgets=())).run()
    rf = FusedRunner(F, fe, _rc(tmp_path, "upd-frozen", max_transitions=200, chunk=2, budgets=())).run()
    changed = [not np.array_equal(a, np.asarray(b)) for a, b in zip(jax.tree_util.tree_leaves(p0),
                                                                     jax.tree_util.tree_leaves(P.state["params"]))]
    assert sum(changed) > len(changed) // 2                           # the parameter tensors moved
    assert _leaves_equal(p0, F.state["params"])
    assert rp["experience"]["run"]["gradient_updates"] == len(rp["curve"]) * 2 * SMALL.update_epochs * \
        SMALL.n_minibatches > 0
    assert rf["experience"]["run"]["gradient_updates"] == 0 and rf["compute"]["training_flops"] == 0.0
    assert F.update(UpdateBudget()).performed is False
    # object path: one PPO update per T steps changes the parameters; the frozen control reports no update
    Po = RecurrentPPO(CFG, 2, hp=SMALL)
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)
    ro = ObjectRunner(Po, env, _rc(tmp_path, "upd-obj", max_transitions=60, rollout_steps=SMALL.n_steps,
                                   chunk=1, budgets=())).run()
    assert ro["experience"]["run"]["learner_updates"] >= 1
    assert ro["experience"]["run"]["gradient_updates"] == ro["experience"]["run"]["learner_updates"] * \
        SMALL.update_epochs * SMALL.n_minibatches
    assert not _leaves_equal(p0, Po.state["params"])
    Fo = FrozenLearner(CFG, 2, hp=SMALL)
    ObjectRunner(Fo, env, _rc(tmp_path, "upd-obj-frozen", max_transitions=60, rollout_steps=8, budgets=())).run()
    assert _leaves_equal(p0, Fo.state["params"])


def test_object_path_update_respects_budget(pool, tmp_path):
    P = RecurrentPPO(CFG, 3, hp=SMALL)
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)
    r = ObjectRunner(P, env, _rc(tmp_path, "budget", max_transitions=60, rollout_steps=8, budgets=(),
                                 update_budget=UpdateBudget(gradient_steps=1))).run()
    assert r["experience"]["run"]["gradient_updates"] == 0          # one PPO update needs 4 > 1 gradient steps


def test_frozen_evaluation_cannot_update_weights_or_memory(fe, fe_eval, tmp_path):
    L = RecurrentPPO(CFG, 4, hp=SMALL)
    FusedRunner(L, fe, _rc(tmp_path, "ev-train", max_transitions=100, chunk=1, budgets=())).run()
    blob = L.save_checkpoint()
    ev = FrozenEvaluator(fe_eval, lambda: RecurrentPPO(CFG, 4, hp=SMALL), n_steps=10, n_episodes=2)
    out = ev(blob)
    assert out["checkpoint_sha256"] == hashlib.sha256(blob).hexdigest() and out["frozen"]
    assert out["evaluation_transitions"] > 0 and out["evaluation_environment_ticks"] == 2 * 10 * 3
    assert L.save_checkpoint() == blob                                # the training learner is untouched
    assert ev(blob)["metrics"] == out["metrics"]                      # deterministic, nothing carried over
    view = FrozenView(L)
    obs = jax.device_get(fe.reset(jax.random.PRNGKey(0))[1])
    for call in (lambda: view.update(UpdateBudget()), lambda: view.load_checkpoint(blob),
                 lambda: view.consolidate(), lambda: view.initialize(CFG, 0), lambda: view.set_evaluation_mode(False)):
        with pytest.raises(EvaluationViolation):
            call()
    with pytest.raises(EvaluationViolation):
        view.state = None
    assert view.describe_architecture()["learner"] == "recurrent_ppo"
    view.act(obs)                                                     # episode state only: nothing buffered
    assert L.buffered_steps() == 0 and L.save_checkpoint() != blob    # (recurrent state moved)
    view.close()

    class Cheater(RecurrentPPO):                                      # tries to learn during evaluation
        def fused_core(self):
            core = super().fused_core()
            self.state = dict(self.state, params=jax.tree_util.tree_map(lambda x: x + 1.0, self.state["params"]))
            return core

    with pytest.raises(EvaluationViolation):
        FrozenEvaluator(fe_eval, lambda: Cheater(CFG, 4, hp=SMALL), n_steps=10)(blob)
    del obs


def test_evaluation_transitions_are_separate_from_experience(fe, fe_eval, tmp_path):
    def run(with_eval, name):
        L = RandomLearner(CFG, 0)
        ev = FrozenEvaluator(fe_eval, lambda: RandomLearner(CFG, 0), n_steps=10) if with_eval else None
        return FusedRunner(L, fe, _rc(tmp_path, name, max_transitions=500, rollout_steps=10, budgets=(50, 150)),
                           evaluator=ev).run()
    a, b = run(False, "noeval"), run(True, "eval")
    ra, rb = a["experience"]["run"], b["experience"]["run"]
    assert ra["agent_environment_transitions"] == rb["agent_environment_transitions"]
    assert ra["evaluation_transitions"] == 0 and rb["evaluation_transitions"] == sum(
        e["evaluation_transitions"] for e in b["evaluations"]) > 0
    assert len(b["evaluations"]) == len(b["checkpoints"]) == 4        # 0, 50, 150, final


def test_log_spaced_checkpoints_and_record(fe, tmp_path):
    L = ConstantLearner(CFG, 0)
    rc = _rc(tmp_path, "sched", max_transitions=400, rollout_steps=10, budgets=(1, 3, 100, 300, 1000),
             keep_checkpoints=True)
    res = FusedRunner(L, fe, rc).run()
    cks = res["checkpoints"]
    assert cks[0]["targets"] == [0] and cks[0]["agent_environment_transitions"] == 0
    assert cks[1]["targets"] == [1, 3]                                 # both reached in the first chunk: one ckpt
    hit = {t: c["agent_environment_transitions"] for c in cks for t in c["targets"]}
    for t in (1, 3, 100, 300):
        assert hit[t] >= t
    # the checkpoint is the FIRST chunk boundary reaching its target: the boundary before is below it
    bounds = [0] + [r["agent_environment_transitions"] for r in res["curve"]]
    for t in (100, 300):
        i = bounds.index(hit[t])
        assert bounds[i - 1] < t
    assert 1000 not in hit and res["termination_reason"] == "budget_reached"
    recs = read_run_record(rc.out_dir / "run_record.jsonl")
    types = [r["record_type"] for r in recs]
    assert types[0] == "run_start" and types[-1] == "run_end" and types.count("checkpoint") == len(cks)
    start = recs[0]
    assert start["not_measured_status"] == "NOT_MEASURED" and start["not_measured"]["verified_discoveries"] is None
    assert start["architecture"]["contract_version"] == "crucible6.learner/v5" and start["source_commit"]
    for c in cks:
        assert hashlib.sha256(open(c["path"], "rb").read()).hexdigest() == c["checkpoint_sha256"]


def test_lifetime_experience_travels_with_the_checkpoint(fe, tmp_path):
    L = RandomLearner(CFG, 0)
    r1 = FusedRunner(L, fe, _rc(tmp_path, "life1", max_transitions=120, rollout_steps=10, budgets=(),
                                world_id="world-A")).run()
    n1 = r1["experience"]["run"]["agent_environment_transitions"]
    blob = L.save_checkpoint()
    L2 = RandomLearner(CFG, 0)
    L2.load_checkpoint(blob)
    r2 = FusedRunner(L2, fe, _rc(tmp_path, "life2", max_transitions=60, rollout_steps=10, budgets=(),
                                 world_id="world-B")).run()
    e = r2["experience"]
    assert e["prior_environmental"]["agent_environment_transitions"] == n1
    assert e["lifetime"]["agent_environment_transitions"] == n1 + e["run"]["agent_environment_transitions"]
    assert e["current_world"]["world_id"] == "world-B" and e["worlds"] == ["world-A", "world-B"]
    assert e["pretraining"] is None


def test_throughput_cut_records_censored_targets(fe, tmp_path):
    L = RandomLearner(CFG, 0)
    rc = _rc(tmp_path, "cut", max_transitions=10 ** 8, rollout_steps=10, chunk=4, wall_limit_s=4.0)
    res = FusedRunner(L, fe, rc).run()
    recs = read_run_record(rc.out_dir / "run_record.jsonl")
    sched = [r for r in recs if r["record_type"] == "schedule"]
    assert len(sched) == 1 and 10 ** 8 in sched[0]["censored_targets"]
    assert res["termination_reason"] in ("throughput_cut", "wall_limit") and res["censored_targets"]
