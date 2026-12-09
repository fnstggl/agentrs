"""WS-SK: Phase-1 acceptance of the Option-PPO hierarchical comparison learner (learners/hierarchical_adapter.py;
docs/SKILLS.md section 9), in the style of WS-LI's v5 conformance tests: v5 protocol and architecture description,
observation isolation (act receives only the v5 observation, observe only the 7 Transition fields; nothing else is
ever passed), action validity, byte-identical checkpoints, parameter updates on both harness paths while the frozen
control never changes, frozen evaluation, exact accounting (an option that runs k steps is k transitions), the
evaluator-side option accessors and the discover_skill capability."""
import jax
import numpy as np
import pytest

from crucible6.benchmarks.runner import FrozenEvaluator, FusedRunner, ObjectRunner, RunConfig
from crucible6.config import WorldConfig
from crucible6.env import VecEnv
from crucible6.env.capabilities import Action, action_space
from crucible6.env.experience import Transition
from crucible6.env.observation import Observation, ObservationLayout
from crucible6.env.pool import WorldPool
from crucible6.learners.hierarchical_adapter import (FrozenOptionLearner, OptionHParams, OptionPPO, OptionPPOCore,
                                                     option_update)
from crucible6.learners.interface import FrozenView, Learner, call_capability, validate_architecture_description

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
HP = OptionHParams(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4, vec_hidden=8, lr=3e-3,
                   n_options=3)


def _make(kind="train", seed=0):
    return (OptionPPO if kind == "train" else FrozenOptionLearner)(CFG, seed, hp=HP)


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [11, 12, 13], workers=1)


def _rc(tmp_path, name, **kw):
    kw.setdefault("keep_checkpoints", False)
    return RunConfig(experiment_id="test/sk/option_ppo", world_id="test/pool", run_id=name, out_dir=tmp_path / name,
                     **kw)


def _obs(pool, key=5, n_worlds=2):
    env = VecEnv(CFG, "jax", n_worlds=n_worlds, mode="viability", pool=pool, horizon=10)
    return ObservationLayout(CFG).split({k: np.asarray(v) for k, v in env.reset(jax.random.PRNGKey(key)).items()})


def test_protocol_and_description():
    for kind in ("train", "frozen"):
        L = _make(kind)
        assert isinstance(L, Learner)
        d = L.describe_architecture()
        validate_architecture_description(d)
        assert d["trains"] == (kind == "train") and d["capabilities"] == ["discover_skill"]
        assert d["skill_interface"]["n_skills"] == 3 and d["parameter_count"] > 0
        pri = d["declared_priors"]
        assert pri["options"]["hand_coded_skill_content"] is None and pri["pretrained_weights"] is None
    # the control has exactly the trained learner's initial weights for the same seed
    a, b = _make("train", 4), _make("frozen", 4)
    for x, y in zip(jax.tree_util.tree_leaves(a.state["params"]), jax.tree_util.tree_leaves(b.state["params"])):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def _spied(L, log):
    act, observe = L.act, L.observe

    def spy_act(o):
        assert isinstance(o, (Observation, dict)), type(o)
        if isinstance(o, dict):
            assert set(o) == {"grid", "vec"}
        a = act(o)
        assert isinstance(a, Action)
        log.append(np.asarray(a.physical_action_id).copy())
        return a

    def spy_observe(tr):
        assert type(tr) is Transition and tr._fields == ("observation_t", "action_t", "observation_t_plus_1",
                                                         "declared_reward", "terminated", "truncated", "active")
        return observe(tr)
    L.act, L.observe = spy_act, spy_observe
    return L


def test_object_path_learns_isolated_valid_actions_and_exact_accounting(pool, tmp_path):
    from crucible6.benchmarks.evaluator_stream import EvaluatorStream, provenance_observer
    L0 = _make()
    k0 = L0.knowledge_state()
    fe_eval = VecEnv(CFG, "jax", n_worlds=3, mode="viability", pool=pool, horizon=10, order="sequential").functional()
    logs, out = {}, {}
    for ev_on in (True, False):                    # isolation: the evaluator stream changes nothing the learner sees
        log = []
        L = _spied(_make(), log)
        env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10,
                     step_observer=provenance_observer(CFG) if ev_on else None)
        ev = FrozenEvaluator(fe_eval, lambda: _make("train", 1), n_steps=10, path="object")
        stream = EvaluatorStream(tmp_path / f"stream-{ev_on}", "obj", CFG, pool) if ev_on else None
        res = ObjectRunner(L, env, _rc(tmp_path / str(ev_on), "obj", max_transitions=192, rollout_steps=8,
                                       budgets=(96,)), evaluator=ev, evaluator_stream=stream).run()
        logs[ev_on], out[ev_on] = log, (res, L)
    assert len(logs[True]) == len(logs[False]) > 0
    assert all(np.array_equal(x, y) for x, y in zip(logs[True], logs[False]))
    (res, L), (_, L_off) = out[True], out[False]
    assert L.knowledge_state() == L_off.knowledge_state()
    acts = np.stack(logs[True])
    assert np.all(action_space(CFG).is_valid_physical(acts))
    run = res["experience"]["run"]
    # exact accounting: every primitive action of every alive actor is one transition, options or not
    assert run["agent_environment_transitions"] + run["inactive_slot_steps"] == run["environment_ticks"] * 3
    assert run["agent_environment_transitions"] >= 192 and run["learner_updates"] >= 1 and run["gradient_updates"] > 0
    assert L.knowledge_state() != k0                                         # parameters were updated
    assert res["evaluations"] and all(e["knowledge_state_unchanged"] for e in res["evaluations"])
    assert run["evaluation_transitions"] > 0
    # the frozen control never changes under the same harness
    F = _make("frozen")
    kf = F.knowledge_state()
    rf = ObjectRunner(F, env, _rc(tmp_path, "objf", max_transitions=96, rollout_steps=8, budgets=())).run()
    assert rf["experience"]["run"]["learner_updates"] == 0 and F.knowledge_state() == kf


def test_fused_path_learns_and_control_does_not(pool, tmp_path):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
    for kind in ("train", "frozen"):
        L = _make(kind)
        k0 = L.knowledge_state()
        r = FusedRunner(L, fe, _rc(tmp_path, f"fused-{kind}", max_transitions=96, budgets=())).run()
        rr = r["experience"]["run"]
        assert rr["agent_environment_transitions"] + rr["inactive_slot_steps"] == rr["environment_ticks"] * 3
        assert (L.knowledge_state() != k0) == (kind == "train")
        if kind == "train":
            assert rr["gradient_updates"] > 0
    # frozen evaluation on the fused path through FrozenEvaluator
    blob = L.save_checkpoint()
    fe_eval = VecEnv(CFG, "jax", n_worlds=3, mode="viability", pool=pool, horizon=10, order="sequential").functional()
    out = FrozenEvaluator(fe_eval, lambda: _make("frozen", 3), n_steps=10, path="fused")(blob)
    assert out["knowledge_state_unchanged"] and out["evaluation_transitions"] > 0


def test_checkpoint_round_trip_is_byte_identical_and_acts_identically(pool):
    L = _make()
    obs = _obs(pool)
    L.act(obs)
    L.reset_episode_state(np.array([True, False, False, True, False, False]))
    blob = L.save_checkpoint()
    L2, L3 = _make("train", 1), _make("train", 2)
    assert L2.save_checkpoint() != blob
    L2.load_checkpoint(blob)
    assert L2.save_checkpoint() == blob
    L3.load_checkpoint(blob)
    np.testing.assert_array_equal(np.asarray(L2.act(obs).physical_action_id), np.asarray(L3.act(obs).physical_action_id))
    np.testing.assert_array_equal(L2.skill_index(), L3.skill_index())
    with pytest.raises(ValueError):                       # a different architecture refuses the checkpoint
        OptionPPO(CFG, 0, hp=OptionHParams(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4,
                                           vec_hidden=8, n_options=2)).load_checkpoint(blob)


def test_option_accessors_mask_and_discover_skill(pool):
    L = _make()
    obs = _obs(pool)
    assert L.skill_index() is None
    L.act(obs)
    k, b = L.skill_index(), L.skill_terminated()
    assert k.shape == (6,) and np.all((k >= 0) & (k < 3)) and b.dtype == bool and b.all()   # episode start: chosen
    ks = L.knowledge_state()
    L.set_skill_mask([False, True, False])
    for _ in range(4):
        L.reset_episode_state(None)                        # every actor re-chooses: only option 1 is allowed
        L.act(obs)
        assert np.all(L.skill_index() == 1)
    L.set_skill_mask(None)
    assert L.knowledge_state() == ks                       # the mask is not knowledge and is never saved
    with pytest.raises(ValueError):
        L.set_skill_mask([False, False, False])
    res = call_capability(L, "discover_skill", {"option": np.array([[0, 1], [0, 1], [2, 1]]),
                                                 "valid": np.ones((3, 2), bool)})
    assert res.status == "ok" and res.value["n_skills"] == 3
    hist = {s["index"]: s["execution_history"] for s in res.value["skills"]}
    assert hist[1]["segments"] == 1 and hist[1]["steps"] == 3 and hist[0]["mean_extent"] == 2.0
    assert all(s["predicted_consequences"].startswith("UNAVAILABLE") for s in res.value["skills"])
    assert call_capability(L, "discover_skill", {"bad": 1}).status == "failed"
    view = FrozenView(L)                                   # blocked during frozen evaluation (v5 FrozenView)
    with pytest.raises(Exception):
        view.discover_skill(None)
    view.close()


def test_update_uses_the_stored_decisions_and_the_deliberation_cost():
    """The update re-computes exactly the rollout's joint log-likelihood before the first gradient step (ratio 1),
    and the deliberation cost changes the update only through voluntary terminations."""
    core = OptionPPOCore(CFG, 0, hp=HP)
    ls = core.init()
    T, N = HP.n_steps, 4
    key = jax.random.PRNGKey(0)
    rng = np.random.default_rng(0)
    grid = rng.random((T, N) + tuple(core.obs_shapes["grid"])).astype(np.float32)
    vec = rng.random((T, N) + tuple(core.obs_shapes["vec"])).astype(np.float32)
    first = np.zeros((T, N), bool)
    first[0] = True
    first[5, 1] = True
    h = core.initial_hidden(N)
    h0 = h
    recs, acts, vals = [], [], []
    for t in range(T):
        key, k = jax.random.split(key)
        h, a, rec, v = core.policy_step(ls["params"], h, {"grid": grid[t], "vec": vec[t]}, first[t], k)
        recs.append(rec)
        acts.append(a)
        vals.append(v)
    batch = {"grid": grid, "vec": vec, "first": first, "action": np.stack(acts), "logp": np.stack(recs),
             "value": np.stack(vals), "reward": rng.random((T, N)).astype(np.float32),
             "done": np.zeros((T, N), bool), "valid": np.ones((T, N), bool), "init_hidden": h0,
             "last_value": np.zeros((N,), np.float32)}
    from crucible6.learners.hierarchical_adapter import _prev_options, option_loss
    from crucible6.learn.ppo_rnn import compute_gae
    rec = np.stack(recs)
    assert rec.shape == (T, N, 3) and np.all(rec[0, :, 2] == 1.0)          # episode start: an option is chosen
    prev = np.asarray(_prev_options(batch, core.H))
    assert np.all(prev[0] == -1) and prev[5, 1] == -1 and np.all(prev[1:5] == rec[:4, :, 1])
    mb = {k: batch[k] for k in ("grid", "vec", "first", "action", "value", "valid")}
    mb.update(logp=rec[..., 0], opt=rec[..., 1].astype(np.int32), term=rec[..., 2] > 0.5, prev=prev)
    adv, tgt = compute_gae(batch["reward"], batch["value"], batch["done"], batch["last_value"], HP.gamma,
                           HP.gae_lambda)
    _, aux = option_loss(ls["params"], core.net.apply, HP, core.H, h0, mb, adv, tgt)
    assert abs(float(aux["approx_kl"])) < 1e-6 and abs(float(aux["clip_frac"])) < 1e-9
    import dataclasses
    outs = []
    for xi in (0.0, 0.5):
        hp = dataclasses.replace(HP, deliberation_cost=xi)
        p, _, _, m = option_update(ls["params"], core.tx.init(ls["params"]), batch, jax.random.PRNGKey(1),
                                   apply_fn=core.net.apply, tx=core.tx, hp=hp, H=core.H)
        outs.append((p, float(m["voluntary_terminations_per_step"])))
    vol = outs[0][1]
    diff = any(not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in
               zip(jax.tree_util.tree_leaves(outs[0][0]), jax.tree_util.tree_leaves(outs[1][0])))
    assert diff == (vol > 0)
