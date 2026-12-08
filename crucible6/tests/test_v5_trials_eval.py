"""Lead rulings of 2026-12-08 on the v5 harness:

1. Frozen evaluation forwards observe(): a learner taking the previous reward as an input receives it identically in
   training and in frozen evaluation; under FrozenView act / observe update episode state only (no weight or
   optimiser update, no buffer insertion), parameters and optimiser state are bit-identical before and after an
   evaluation, nothing persists across evaluation rollouts, and a learner that learns during evaluation is caught.
2. k-episode same-world trials (env.vecenv trial_episodes): k = 1 is the unchanged rule; k > 1 restarts the same
   world for k episodes, then the next pool world; the harness tells the learner when a trial ends
   (reset_trial_state), and evaluation metrics cover each slot's first trial per episode index.
"""
import copy

import jax
import numpy as np
import pytest

from crucible6.benchmarks.runner import FrozenEvaluator, FusedRunner, ObjectRunner, RunConfig
from crucible6.config import WorldConfig
from crucible6.env import VecEnv
from crucible6.env.experience import EpisodeClock, split_step
from crucible6.env.observation import ObservationLayout
from crucible6.env.pool import WorldPool
from crucible6.learn import PPOHParams
from crucible6.learners.baselines import ConstantLearner
from crucible6.learners.interface import EvaluationViolation, FrozenView, UpdateBudget, UpdateReport
from crucible6.learners.ppo_adapter import RecurrentPPO

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
SMALL = PPOHParams(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4, vec_hidden=8, lr=3e-3)


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [11, 12, 13], workers=1)


def _energies(pool, e):
    p = copy.deepcopy(pool)
    for s in p.states:
        s["agent_energy"][:] = e
    return p


def _leaves_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


# ------------------------------------------------------------------------------------------------ trials
def test_k1_is_the_unchanged_rule(pool):
    a = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
    b = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, trial_episodes=1).functional()
    assert a.info_keys == b.info_keys and "trial_done" not in a.info_keys and a.trial_episodes == 1
    sa, oa = a.reset(jax.random.PRNGKey(0))
    sb, ob = b.reset(jax.random.PRNGKey(0))
    assert "trial_ep" not in sa
    acts = jax.random.randint(jax.random.PRNGKey(1), (12, 2, 3), 0, 22)
    for t in range(12):
        sa, oa, ra, da, ia = a.step(sa, acts[t])
        sb, ob, rb, db, ib = b.step(sb, acts[t])
        assert _leaves_equal((sa, oa, ra, da, ia), (sb, ob, rb, db, ib))
    with pytest.raises(NotImplementedError):
        VecEnv(CFG, "ref", n_worlds=2, mode="viability", pool=pool, horizon=10, trial_episodes=2)
    with pytest.raises(ValueError):
        VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, trial_episodes=0)


def test_k_episode_trials_repeat_the_same_world(pool):
    """Energies 2: every agent dies on the 2nd tick, so each episode lasts 2 steps. K = 3, sequential order, 2 slots,
    3 pool worlds: slot 0 runs world 0 three times (steps 0-5) then world 2; slot 1 runs world 1 three times then
    world 0."""
    p = _energies(pool, 2)
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=p, horizon=10, order="sequential",
                trial_episodes=3).functional()
    assert fe.trial_episodes == 3 and set(("trial_done", "trial_episode")) <= set(fe.info_keys)
    es, obs0 = fe.reset(None)
    step = jax.jit(fe.step)
    worlds, tep, tdone, wdone, obs = [], [], [], [], []
    for t in range(12):
        es, o, r, d, info = step(es, np.zeros((2, 3), np.int32))
        worlds.append(np.asarray(es["slot_world"]).tolist())
        tep.append(np.asarray(info["trial_episode"]).tolist())
        tdone.append(np.asarray(info["trial_done"]).tolist())
        wdone.append(np.asarray(info["world_done"]).tolist())
        obs.append(o)
    assert [w[0] for w in wdone] == [False, True] * 6
    assert [x[0] for x in tdone] == [False] * 5 + [True] + [False] * 5 + [True]
    assert [x[0] for x in tep] == [0, 0, 1, 1, 2, 2] * 2
    assert [w[0] for w in worlds] == [0] * 5 + [2] * 6 + [1]           # world 2 after the first trial, then world 1
    assert [w[1] for w in worlds] == [1] * 5 + [0] * 6 + [2]
    for t in (1, 3):                                                   # a repeated episode restarts the world exactly
        assert _leaves_equal(jax.tree_util.tree_map(lambda x: x[0], obs[t]),
                             jax.tree_util.tree_map(lambda x: x[0], obs0))
    assert not _leaves_equal(jax.tree_util.tree_map(lambda x: x[0], obs[5]),
                             jax.tree_util.tree_map(lambda x: x[0], obs0))


class _TrialSpy(ConstantLearner):
    def initialize(self, config, seed):
        super().initialize(config, seed)
        self.trial_calls = []

    def reset_trial_state(self, mask=None):
        self.trial_calls.append(np.asarray(mask, bool).copy())


@pytest.mark.parametrize("K", [1, 3])
def test_object_runner_tells_the_learner_when_a_trial_ends(pool, tmp_path, K):
    p = _energies(pool, 2)
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=p, horizon=10, order="sequential", trial_episodes=K)
    L = _TrialSpy(CFG, 0)
    res = ObjectRunner(L, env, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id=f"trials{K}", out_dir=tmp_path / f"t{K}", max_transitions=1,
                                         rollout_steps=12, budgets=(), keep_checkpoints=False)).run()
    assert len(L.trial_calls) == (6 if K == 1 else 2)                  # every new world is a trial end
    assert all(m.tolist() == [True] * 6 for m in L.trial_calls)
    assert res["experience"]["run"]["episodes_completed"] == 6 * 6


# ------------------------------------------------------------------------------------------------ frozen evaluation
@pytest.fixture(scope="module")
def trained(pool):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
    L = RecurrentPPO(CFG, 4, hp=SMALL)
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        FusedRunner(L, fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="tr", out_dir=Path(d), max_transitions=100, budgets=(),
                                     keep_checkpoints=False)).run()
    return L.save_checkpoint()


def _loop(L, env, n_steps, call_update):
    """A training-style object loop (act, step, observe, reset_episode_state, update); returns the actions."""
    B, A = env.n_worlds, env.n_agents
    layout = ObservationLayout(CFG)
    obs = env.reset(jax.random.PRNGKey(0))
    clock = EpisodeClock(B, env.horizon)
    L.reset_episode_state(np.ones((B * A,), bool))
    acts = []
    for _ in range(n_steps):
        a = L.act(layout.split({k: np.asarray(v) for k, v in obs.items()}))
        obs2, r, done, info = env.step(np.asarray(a.physical_action_id).reshape(B, A))
        tr, _ = split_step(obs, a, obs2, r, done, info, clock.step(info["world_done"]))
        L.observe(tr)
        L.reset_episode_state(np.asarray(done, bool).reshape(-1))
        if call_update:
            L.update(UpdateBudget())
        acts.append(np.asarray(a.physical_action_id).copy())
        obs = obs2
    return np.stack(acts)


def test_frozen_view_forwards_observe_but_weights_and_optimiser_stay_bit_identical(pool, trained):
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)
    L = RecurrentPPO(CFG, 4, hp=SMALL)
    L.load_checkpoint(trained)
    p0 = jax.tree_util.tree_map(np.asarray, L.state["params"])
    o0 = jax.tree_util.tree_map(np.asarray, L.state["opt_state"])
    k0 = L.knowledge_state()
    view = FrozenView(L)
    assert L.evaluation_mode
    _loop(view, env, 20, call_update=False)                           # act + observe + episode resets, 20 steps
    assert _leaves_equal(p0, L.state["params"]) and _leaves_equal(o0, L.state["opt_state"])
    assert L.knowledge_state() == k0 and L.buffered_steps() == 0      # no buffer insertion
    assert np.abs(np.asarray(L.state["hidden"])).sum() > 0             # episode state did update
    for call in (lambda: view.update(UpdateBudget()), lambda: view.load_checkpoint(trained),
                 lambda: view.set_evaluation_mode(False), lambda: view.consolidate()):
        with pytest.raises(EvaluationViolation):
            call()
    view.close()
    assert not L.evaluation_mode


class RewardEcho(ConstantLearner):
    """Test learner whose action depends on the previous declared reward (episode state, as CAM's previous-reward
    input) and which 'learns' (appends to a persistent log) in observe() outside evaluation mode."""
    name = "reward_echo"

    def initialize(self, config, seed):
        super().initialize(config, seed)
        self.prev_reward = None
        self.log = []

    def act(self, observation):
        a = super().act(observation)
        n = np.asarray(a.physical_action_id).size
        r = np.zeros(n, np.float32) if self.prev_reward is None else self.prev_reward
        ids = (np.floor(np.abs(r) * 1000).astype(np.int64) % self.space.n_physical).astype(np.int32)
        return type(a)(ids, None)

    def observe(self, transition):
        self.prev_reward = np.asarray(transition.declared_reward, np.float32).reshape(-1).copy()
        if not self.evaluation_mode:
            self.log.append(float(self.prev_reward.sum()))

    def reset_episode_state(self, mask=None):
        super().reset_episode_state(mask)
        if mask is not None and self.prev_reward is not None:
            self.prev_reward = np.where(np.asarray(mask, bool).reshape(-1), 0.0, self.prev_reward).astype(np.float32)

    def knowledge_state(self):
        return repr(self.log).encode()


class Cheater(RewardEcho):
    def observe(self, transition):
        super().observe(transition)
        self.log.append(0.0)                                          # learns even in evaluation mode


def test_previous_reward_reaches_the_learner_identically_in_training_and_evaluation(pool):
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, order="sequential")
    T = RewardEcho(CFG, 0)
    acts_train = _loop(T, env, 25, call_update=True)
    assert len(T.log) == 25 and len(set(acts_train.ravel().tolist())) > 1  # the reward input drives the actions
    E = RewardEcho(CFG, 0)
    k0 = E.knowledge_state()
    view = FrozenView(E)
    acts_eval = _loop(view, env, 25, call_update=False)
    np.testing.assert_array_equal(acts_train, acts_eval)
    assert E.knowledge_state() == k0 and E.log == []


def test_frozen_evaluator_object_path_checks_knowledge_and_counts(pool, trained):
    fe = VecEnv(CFG, "jax", n_worlds=3, mode="viability", pool=pool, horizon=10, order="sequential").functional()
    made = []

    def make():
        L = RecurrentPPO(CFG, 4, hp=SMALL)
        made.append(L)
        return L

    out = FrozenEvaluator(fe, make, path="object")(trained)
    assert out["evaluation_path"] == "object" and out["knowledge_state_unchanged"] and out["frozen"]
    assert 0 < out["evaluation_transitions"] <= 10 * 9 and out["evaluation_environment_ticks"] == 30
    ref = RecurrentPPO(CFG, 4, hp=SMALL)
    ref.load_checkpoint(trained)
    assert _leaves_equal(ref.state["params"], made[0].state["params"])
    assert _leaves_equal(ref.state["opt_state"], made[0].state["opt_state"])
    assert not made[0].evaluation_mode                                # FrozenView closed
    fused = FrozenEvaluator(fe, make, path="fused", n_episodes=2)(trained)
    assert fused["evaluation_path"] == "fused" and len(made) == 3       # a fresh learner per rollout
    with pytest.raises(EvaluationViolation):
        FrozenEvaluator(fe, lambda: Cheater(CFG, 0), path="object")(Cheater(CFG, 0).save_checkpoint())
    with pytest.raises(ValueError):
        FrozenEvaluator(fe, make, path="object", n_episodes=2)(trained)


def test_frozen_evaluator_reports_first_trial_per_episode_index(pool):
    """WAIT-only (ConstantLearner) on energy-2 worlds: every episode lasts exactly 2 ticks, so the first trial of each
    of the 2 slots holds 3 episodes x 3 agents, all of length 2, on both evaluation paths."""
    p = _energies(pool, 2)
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=p, horizon=10, order="sequential",
                trial_episodes=3).functional()
    blob = ConstantLearner(CFG, 0).save_checkpoint()
    for path in ("fused", "object"):
        out = FrozenEvaluator(fe, lambda: ConstantLearner(CFG, 0), path=path)(blob)
        assert out["n_steps"] == 30 and out["trial_episodes"] == 3
        by = out["metrics"]["by_trial_episode"]
        assert len(by) == 3 and all(b["episodes"] == 6 for b in by)    # 2 slots x 3 agents, each trial episode
        assert out["metrics"]["first_episodes"] == 18
        assert all(b["ep_len"] == 2.0 for b in by)


# ------------------------------------------------------------------------------------------------ evaluation modes
class Episodic(ConstantLearner):
    """Toy learner (WAIT-only, so every episode on energy-2 worlds lasts exactly 2 ticks) with two kinds of state,
    logged at every act as w + mem: weights `w` (knowledge_state; +1 per update) and episodic memory `mem` (per
    actor: episodes ended since the last trial reset; cleared only by reset_trial_state)."""
    name = "episodic"

    def initialize(self, config, seed):
        super().initialize(config, seed)
        self.w, self.mem, self.acts = 0, None, []

    def act(self, observation):
        a = super().act(observation)
        n = np.asarray(a.physical_action_id).size
        if self.mem is None or self.mem.size != n:
            self.mem = np.zeros(n, np.int64)
        self.acts.append(self.w + self.mem)
        return a

    def observe(self, transition):
        pass

    def reset_episode_state(self, mask=None):
        super().reset_episode_state(mask)
        if mask is not None and self.mem is not None:
            self.mem = self.mem + np.asarray(mask, bool).reshape(-1)

    def reset_trial_state(self, mask=None):
        if self.mem is not None:
            self.mem = np.where(np.ones(self.mem.size, bool) if mask is None else np.asarray(mask, bool).reshape(-1),
                                0, self.mem)

    def update(self, budget=None):
        self.w += 1
        return UpdateReport(performed=True, gradient_updates=1, consumed_transitions=0)

    def knowledge_state(self):
        return repr(self.w).encode()

    def save_checkpoint(self):
        return repr(self.w).encode() + b"|" + super().save_checkpoint()

    def load_checkpoint(self, blob):
        w, rest = blob.split(b"|", 1)
        super().load_checkpoint(rest)
        self.w = int(w)


def _episodic_eval(pool, mode, made):
    p = _energies(pool, 2)                                             # every episode lasts exactly 2 ticks
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=p, horizon=10, order="sequential",
                trial_episodes=3).functional()

    def make():
        L = Episodic(CFG, 0)
        made.append(L)
        return L
    T = Episodic(CFG, 0)
    T.w = 5
    blob = T.save_checkpoint()
    out = FrozenEvaluator(fe, make, path="object", mode=mode, n_steps=12)(blob)
    return T, blob, out, np.stack(made[-1].acts)                       # acts [12, 6]


def test_three_evaluation_modes_frozen_memory_only_continual(pool):
    """(a) frozen weights: knowledge byte-identical and no information carries across episodes, even within a
    3-episode trial (every action = w); (b) memory-only adaptation: knowledge byte-identical, the episodic memory
    carries across the episodes of a trial (actions w, w+1, w+2 per trial episode) and is reset at the trial end;
    (c) continual learning: the disposable copy's weights change (one update per step), the training learner's
    checkpoint does not, and the adaptation spend is recorded."""
    made = []
    T, blob, fz, acts = _episodic_eval(pool, "frozen_weights", made)
    assert fz["evaluation_mode"] == "frozen_weights" and fz["frozen"] and fz["knowledge_state_unchanged"]
    assert not fz["cross_episode_memory"] and fz["knowledge_state_sha256_before"] == fz["knowledge_state_sha256_after"]
    assert (acts == 5).all()
    T2, _, mo, acts = _episodic_eval(pool, "memory_only_adaptation", made)
    assert mo["evaluation_mode"] == "memory_only_adaptation" and mo["frozen"] and mo["knowledge_state_unchanged"]
    assert mo["cross_episode_memory"]
    want = np.array([0, 0, 1, 1, 2, 2] * 2)                            # trial episode index of each step
    np.testing.assert_array_equal(acts, np.repeat((5 + want)[:, None], 6, axis=1))
    assert fz["metrics"]["first_episodes"] == mo["metrics"]["first_episodes"] == 18
    _, _, co, acts = _episodic_eval(pool, "continual_learning", made)
    assert co["evaluation_mode"] == "continual_learning" and not co["frozen"] and not co["knowledge_state_unchanged"]
    assert made[-1].w == 5 + 12 and co["adaptation"]["gradient_updates"] == 12 == co["adaptation"]["learner_updates"]
    assert co["adaptation"]["transitions_learned_from"] == co["evaluation_transitions"] > 0
    np.testing.assert_array_equal(acts, np.repeat((5 + np.arange(12) + want)[:, None], 6, axis=1))  # w and mem
    assert T.save_checkpoint() == blob and T.w == 5                     # the training learner is never touched
    assert len({id(m) for m in made}) == 3                              # a fresh learner per evaluation


class MemoryCheater(Episodic):
    def observe(self, transition):
        self.w += 0 if not self.evaluation_mode else 1                 # writes knowledge during evaluation


@pytest.mark.parametrize("mode", ["frozen_weights", "memory_only_adaptation"])
def test_frozen_modes_catch_a_knowledge_write(pool, mode):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
    with pytest.raises(EvaluationViolation):
        FrozenEvaluator(fe, lambda: MemoryCheater(CFG, 0), path="object", mode=mode)(
            MemoryCheater(CFG, 0).save_checkpoint())
    with pytest.raises(ValueError):
        FrozenEvaluator(fe, lambda: MemoryCheater(CFG, 0), mode="bogus")


def test_evaluation_mode_is_declared_in_the_run_record(pool, tmp_path):
    from crucible6.telemetry import load_run, read_run_record
    env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, order="sequential").functional()
    for mode in ("frozen_weights", "memory_only_adaptation", "continual_learning"):
        ev = FrozenEvaluator(fe, lambda: Episodic(CFG, 0), path="object", mode=mode, n_steps=6)
        rc = RunConfig(experiment_id="test/v5", world_id="test/pool", run_id=mode, out_dir=tmp_path / mode,
                       max_transitions=30, rollout_steps=6, budgets=(10,), keep_checkpoints=False)
        res = ObjectRunner(Episodic(CFG, 0), env, rc, evaluator=ev).run()
        recs = read_run_record(tmp_path / mode / "run_record.jsonl")
        assert recs[0]["evaluation_protocol"]["evaluation_mode"] == mode
        assert recs[0]["evaluation_protocol"]["weights_frozen"] == (mode != "continual_learning")
        evs = [r for r in recs if r["record_type"] == "evaluation"]
        assert len(evs) == len(res["evaluations"]) >= 2
        assert all(r["evaluation_mode"] == mode and r["evaluator"]["evaluation_mode"] == mode and
                   r["checkpoint_id"].startswith("ckpt-") and r["kind"] == "competence" for r in evs)
        assert all(r["knowledge_state_unchanged"] == (mode != "continual_learning") for r in evs)
        run = load_run(tmp_path / mode / "run_record.jsonl")
        assert not run.chain_errors and not run.invalid_lines
        # evaluation never changes the training learner's experience: only the separate evaluation counter
        assert res["experience"]["run"]["evaluation_transitions"] == sum(e["evaluation_transitions"]
                                                                         for e in res["evaluations"])


def test_fused_continual_learning_evaluation_changes_only_the_copy(pool, trained):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, order="sequential").functional()
    out = FrozenEvaluator(fe, lambda: RecurrentPPO(CFG, 4, hp=SMALL), path="fused", mode="continual_learning")(
        trained)
    assert out["evaluation_path"] == "fused" and not out["knowledge_state_unchanged"]
    a = out["adaptation"]
    assert a["learner_updates"] == 2 and a["gradient_updates"] == 2 * SMALL.update_epochs * SMALL.n_minibatches
    assert a["transitions_learned_from"] == out["evaluation_transitions"] and out["evaluation_environment_ticks"] == 32
    frozen = FrozenEvaluator(fe, lambda: RecurrentPPO(CFG, 4, hp=SMALL), path="fused")(trained)
    assert frozen["knowledge_state_unchanged"] and not frozen["cross_episode_memory"]
