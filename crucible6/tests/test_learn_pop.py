"""Population learners (contract v3 6): partitions, factorised heads, per-group training with train_mask, reinit for
newcomers, the evaluator-only policy_dist probe, save/load, and the evaluator-side message-intervention hook (never
reachable from the learner role)."""
import json
import os
import pathlib
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.config import M2Config, M3Config, WorldConfig
from crucible6.learn import PPOHParams, PopLearner, PopulationSpec
from crucible6.env.functional import ObjectEnv
from crucible6.learn import make_pop_train, train_python
from crucible6.learn.toy import UtterBandit, utter_bandit

SMALL = PPOHParams(lr=3e-3, n_steps=8, n_minibatches=2, update_epochs=4, hidden=32, conv_channels=4, vec_hidden=16,
                   ent_coef=0.003)
TOY = UtterBandit(n_worlds=4, n_agents=3, n_actions=4, n_symbols=4, bandwidth=2, ep_len=8)


def _leaves(x):
    return [np.asarray(v) for v in jax.tree_util.tree_leaves(x)]


def _same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(_leaves(a), _leaves(b)))


def test_partitions_and_validation():
    assert PopulationSpec("independent").partition(3) == ((0,), (1,), (2,))
    assert PopulationSpec("shared").partition(3) == ((0, 1, 2),)
    assert PopulationSpec("groups", groups=((0, 2), (1,))).partition(3) == ((0, 2), (1,))
    for bad in (PopulationSpec("groups", groups=((0,), (1,))), PopulationSpec("groups", groups=((0, 1), (1, 2))),
                PopulationSpec("independent", agent_id_input=True), PopulationSpec("swarm")):
        with pytest.raises(ValueError):
            bad.partition(3)
    with pytest.raises(ValueError):
        PopulationSpec(train_mask=(1, 0)).mask(3)


def test_act_shapes_independence_and_shared_label():
    PL = PopLearner(TOY, PopulationSpec("independent"), 0, hp=SMALL)
    ls = PL.init(n_worlds=4)
    obs = TOY.reset()
    (a, u), ls2 = PL.act(ls, obs, jax.random.PRNGKey(1))
    with pytest.raises(ValueError):
        PL.policy_dist(PL.init(n_worlds=1), obs, PL.init(n_worlds=1)["hidden"])
    assert a.shape == (4, 3) and u.shape == (4, 3, 2) and a.dtype == np.int32
    assert (u >= 0).all() and (u <= TOY.n_symbols).all()
    d0 = PL.policy_dist(ls, obs, ls["hidden"])
    # changing slot 1's parameters leaves slots 0 and 2 unchanged (separate parameter sets)
    other = PL.reinit(ls, [1], seed=99)
    d1 = PL.policy_dist(other, obs, other["hidden"])
    assert np.array_equal(d0["action_probs"][:, [0, 2]], d1["action_probs"][:, [0, 2]])
    assert not np.array_equal(d0["action_probs"][:, 1], d1["action_probs"][:, 1])
    np.testing.assert_allclose(d0["action_probs"].sum(-1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(d0["symbol_probs"].sum(-1), 1.0, rtol=1e-5)
    assert "SHARED-POLICY" in PopLearner(TOY, PopulationSpec("shared"), 0, hp=SMALL).declared_priors()["population"]
    assert PopLearner(TOY, PopulationSpec("independent"), 0, hp=SMALL).declared_priors()["track"] == "A"
    with pytest.raises(ValueError):
        PopLearner(TOY, PopulationSpec("shared"), 0, hp=SMALL).reinit(PL.init(), [1], 5)   # part of a shared group
    # heterogeneous architectures per group
    PH = PopLearner(TOY, PopulationSpec("groups", groups=((0, 1), (2,)), arch={1: {"hidden": 16}}), 0, hp=SMALL)
    lh = PH.init(n_worlds=4)
    assert [h.shape for h in lh["hidden"]] == [(8, 32), (4, 16)] and PH.hps[1].hidden == 16
    (a, u), lh2 = PH.act(lh, obs, jax.random.PRNGKey(2))
    assert a.shape == (4, 3) and u.shape == (4, 3, 2) and lh2["hidden"][1].shape == (4, 16)


def test_policy_dist_is_pure_and_matches_act_logp():
    PL = PopLearner(TOY, PopulationSpec("groups", groups=((0, 1), (2,)), agent_id_input=True), 3, hp=SMALL)
    ls = PL.init(n_worlds=4)
    obs = TOY.reset()
    snap = jax.tree_util.tree_map(lambda x: x, ls)
    d = PL.policy_dist(ls, obs, ls["hidden"], first=np.ones((4, 3), bool))
    assert _same(ls, snap)                                                     # nothing stored or updated
    (a, u), ls2 = PL.act(ls, obs, jax.random.PRNGKey(7), first=np.ones((4, 3), bool))
    lp = np.log(np.take_along_axis(d["action_probs"], a[..., None], -1)[..., 0])
    lp += np.log(np.take_along_axis(d["symbol_probs"], u[..., None], -1)[..., 0]).sum(-1)
    np.testing.assert_allclose(lp, ls2["last_logp"], rtol=1e-4, atol=1e-5)


def test_fused_trainer_equals_python_loop():
    """make_pop_train (one jitted scan) and train_python (contract-level loop) on the same functional toy and key:
    identical parameters after two updates (same key schedule, same update function)."""
    fe = utter_bandit()
    PL = PopLearner(fe, PopulationSpec("groups", groups=((0, 2), (1,)), agent_id_input=True, train_mask=(1, 1, 0)),
                    0, hp=SMALL)
    ls0 = PL.init()
    init, train = make_pop_train(fe, PL, n_steps=8)
    carry, m = train(init(ls0, jax.random.PRNGKey(0)), 2)
    lsp, curve = train_python(ObjectEnv(fe), PL, ls0, n_updates=2, key=jax.random.PRNGKey(0), n_steps=8)
    assert _same(carry["ls"]["groups"], lsp["groups"])
    np.testing.assert_allclose(np.asarray(m["reward_mean"]), [c["reward_mean"] for c in curve], rtol=1e-6)
    with pytest.raises(ValueError):
        make_pop_train(utter_bandit(bandwidth=1), PL)


def _independent_learning_check() -> dict:
    fe = utter_bandit()
    PL = PopLearner(fe, PopulationSpec("independent", train_mask=(1, 1, 0)), 0, hp=SMALL)
    ls0 = PL.init()
    init, train = make_pop_train(fe, PL, n_steps=8)
    carry, _ = train(init(ls0, jax.random.PRNGKey(0)), 100)
    ls = carry["ls"]
    cue = np.tile(np.arange(4)[:, None], (1, 3))                                  # world b shows cue b to all slots
    obs = {"grid": np.zeros((4, 3, 3, 3, 1), np.float32), "vec": np.eye(4, dtype=np.float32)[cue]}
    d = PL.policy_dist(ls, obs, [jnp.zeros((4, 32))] * 3, first=np.ones((4, 3), bool))
    p_act = np.take_along_axis(d["action_probs"], cue[..., None], -1)[..., 0].mean(0)        # per slot, all cues
    p_sym = np.take_along_axis(d["symbol_probs"][:, :, 0], (cue + 1)[..., None], -1)[..., 0].mean(0)
    return {"masked_same": bool(_same(ls["groups"][2]["params"], ls0["groups"][2]["params"])),
            "slot0_changed": not _same(ls["groups"][0]["params"], ls0["groups"][0]["params"]),
            "p_act": [float(x) for x in p_act], "p_sym": [float(x) for x in p_sym]}


def test_independent_learners_learn_factorised_task_and_train_mask_freezes():
    """C6-TEST-1: evaluated on EVERY cue for every slot (not on the shared TOY's random cue draws, whose state depends
    on which tests ran earlier in the same worker process), after 100 updates (per-slot probabilities >= 0.98 for
    XLA intra-op threads 1, 2 and 8 in the pilot check), with per-slot thresholds far below that.
    Root cause of the remaining full-suite failures: tests/test_contract_basics.py turns jax_enable_x64 on for its whole
    xdist worker, and the F32 trainer then reached 0.71 on slot 1. The check therefore runs in a fresh interpreter
    with the default JAX config (x32); flipping x64 back inside a shared worker broke other tests' caches. The toy has
    local optima: some seeds stall a head in x32 or in x64 (DEFECTS.md C6-TEST-1), so this pins x32 and seed 0."""
    code = ("import json, sys\nsys.path.insert(0, sys.argv[1])\nimport test_learn_pop as T\n"
            "print(json.dumps(T._independent_learning_check()))")
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONPATH=str(pathlib.Path(__file__).resolve().parents[1] / "src"))
    env.pop("XLA_FLAGS", None)
    r = subprocess.run([sys.executable, "-c", code, str(pathlib.Path(__file__).resolve().parent)], env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-4000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["masked_same"] and res["slot0_changed"]                            # masked slot: never updated
    p_act, p_sym = np.asarray(res["p_act"]), np.asarray(res["p_sym"])
    assert (p_act[:2] > 0.8).all() and (p_sym[:2] > 0.8).all(), res               # each trained slot, both heads
    assert p_act[2] < 0.4 and p_sym[2] < 0.4, res                                  # the frozen slot did not

def test_shared_update_ignores_masked_slots_data():
    PL = PopLearner(TOY, PopulationSpec("shared", train_mask=(1, 0, 1)), 1, hp=SMALL)
    ls = PL.init(n_worlds=4)
    g = np.random.default_rng(0)
    T, B, A = 4, 4, 3
    batch = {"grid": jnp.zeros((T, B, A, 3, 3, 1)), "vec": jnp.asarray(g.random((T, B, A, 4)), jnp.float32),
             "first": jnp.zeros((T, B, A), bool), "action": jnp.asarray(g.integers(0, 4, (T, B, A))),
             "utter": jnp.asarray(g.integers(0, 5, (T, B, A, 2))), "logp": jnp.full((T, B, A), -4.0),
             "value": jnp.zeros((T, B, A)), "reward": jnp.asarray(g.random((T, B, A)), jnp.float32),
             "done": jnp.zeros((T, B, A), bool), "valid": jnp.ones((T, B, A), bool),
             "init_hidden": [jnp.zeros((B * 3, 32))], "last_value": jnp.zeros((B, A))}
    b2 = dict(batch, reward=batch["reward"].at[:, :, 1].set(50.0), action=batch["action"].at[:, :, 1].set(3))
    l1, _ = PL.update(ls, batch)
    l2, _ = PL.update(ls, b2)
    for x, y in zip(_leaves(l1["groups"]), _leaves(l2["groups"])):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)


def test_vmapped_class_update_equals_each_group_alone():
    """Groups of one class (identical net, hyperparameters, size) are stacked and vmapped (contract v3 6); each
    group's result equals its own unvmapped update with its own optimiser state and RNG."""
    import functools
    from crucible6.learn.pop import fppo_update
    PL = PopLearner(TOY, PopulationSpec("independent"), 2, hp=SMALL)
    assert PL.classes == [(0, 1, 2)]
    assert PopLearner(TOY, PopulationSpec("groups", groups=((0, 1), (2,))), 0, hp=SMALL).classes == [(0,), (1,)]
    ls = PL.init(n_worlds=4)
    g = np.random.default_rng(1)
    T, B, A = 4, 4, 3
    batch = {"grid": jnp.zeros((T, B, A, 3, 3, 1)), "vec": jnp.asarray(g.random((T, B, A, 4)), jnp.float32),
             "first": jnp.zeros((T, B, A), bool), "action": jnp.asarray(g.integers(0, 4, (T, B, A))),
             "utter": jnp.asarray(g.integers(0, 5, (T, B, A, 2))), "logp": jnp.full((T, B, A), -4.0),
             "value": jnp.zeros((T, B, A)), "reward": jnp.asarray(g.random((T, B, A)), jnp.float32),
             "done": jnp.zeros((T, B, A), bool), "valid": jnp.ones((T, B, A), bool),
             "init_hidden": [jnp.zeros((B, 32))] * 3, "last_value": jnp.zeros((B, A))}
    l1, _ = PL.update(ls, batch)
    for k in range(3):
        st = ls["groups"][k]
        f = jax.jit(functools.partial(fppo_update, net=PL.nets[k], tx=PL.txs[k], hp=PL.hps[k]))
        p, _, r, _ = f(st["params"], st["opt_state"], PL._group_batch(batch, k), st["rng"])
        for x, y in zip(_leaves(p), _leaves(l1["groups"][k]["params"])):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)
        assert np.array_equal(np.asarray(r), np.asarray(l1["groups"][k]["rng"]))


def test_save_load_and_reinit_newcomer():
    PL = PopLearner(TOY, PopulationSpec("independent"), 4, hp=SMALL)
    ls, _ = train_python(TOY, PL, PL.init(), n_updates=2, key=jax.random.PRNGKey(2), n_steps=8)
    ls2 = PL.load(PL.save(ls))
    assert _same(ls["groups"], ls2["groups"])
    fresh = PL.reinit(ls, [2], seed=123)
    assert _same(fresh["groups"][2]["params"], PL._group_init(2, 123)["params"])
    assert _same(fresh["groups"][0], ls["groups"][0]) and not _same(fresh["groups"][2], ls["groups"][2])
    assert not np.asarray(fresh["hidden"][2]).any()


def test_population_acts_in_a_v3_world_and_message_intervention_hook():
    from crucible6.env import VecEnv
    from crucible6.env.intervention import counterfactual_obs, intervene
    from crucible6.env.pool import WorldPool
    from crucible6.env.public import public_params, sensing_v3
    from crucible6.env.observe import observe
    cfg = WorldConfig(height=10, width=10, n_agents=4, m3=M3Config(bandwidth=2, comm_range=-1, line_of_sight=False))
    p = gen.generate(cfg, 5)
    s = gen.initial_state(cfg, p, 5)
    pool = WorldPool(cfg, [5], [p], [s], [{"seed_requested": 5, "seed_used": 5, "tries": 1, "rejections": []}])
    E = VecEnv(cfg, "ref", n_worlds=1, mode="team_intake", pool=pool, horizon=6)
    PL = PopLearner(cfg, PopulationSpec("independent"), 0, hp=SMALL)
    ls, curve = train_python(E, PL, PL.init(), n_updates=1, key=jax.random.PRNGKey(0), n_steps=4)
    st = dict(s, agent_utter=np.full_like(s["agent_utter"], 3))                 # everyone just said (3, 3)
    cf = counterfactual_obs(cfg, p, st, [0], lambda sent: sent * 0 + 1)
    fact = observe(np, cfg, public_params(p), st, sensing=sensing_v3(cfg, p, st))
    assert not np.array_equal(cf["grid"][0], fact["grid"][0]) or not np.array_equal(cf["vec"][0], fact["vec"][0])
    for j in (1, 2, 3):                                                          # other receivers: factual frames
        assert np.array_equal(cf["grid"][j], fact["grid"][j]) and np.array_equal(cf["vec"][j], fact["vec"][j])
    out = intervene(PL.policy_dist, ls, cfg, p, st, None, [0], lambda sent: sent * 0)
    assert out["obs_changed"] and out["factual"]["action_probs"].shape == (1, schema.n_actions(cfg))
    # the fused trainer runs on the jax backend's functional v3 env (jaxb: v3 on a v2 base)
    cfg2 = WorldConfig(height=10, width=10, n_agents=4, m2=M2Config(), m3=M3Config(bandwidth=2, respawn=True))
    p2 = gen.generate(cfg2, 6)
    pool2 = WorldPool(cfg2, [6], [p2], [gen.initial_state(cfg2, p2, 6)],
                      [{"seed_requested": 6, "seed_used": 6, "tries": 1, "rejections": []}])
    fe = VecEnv(cfg2, "jax", n_worlds=2, mode="team_intake", pool=pool2, horizon=5).functional()
    PL2 = PopLearner(cfg2, PopulationSpec("groups", groups=((0, 1), (2, 3))), 0, hp=SMALL)
    init, train = make_pop_train(fe, PL2, n_steps=3)
    carry, m = train(init(PL2.init(), jax.random.PRNGKey(1)), 1)
    assert np.isfinite(np.asarray(m["g0/loss"])).all() and int(carry["ls"]["groups"][1]["n_updates"]) == 1
    # the hook is never reachable from the learner role
    import re
    root = pathlib.Path(__file__).resolve().parents[1] / "src"
    imp = re.compile(r"^\s*(from|import)\s+[\w. ,]*intervention", re.M)
    for f in list((root / "crucible6" / "learn").glob("*.py")) + list((root / "crucible6_client").glob("*.py")):
        assert not imp.search(f.read_text()), f
    assert not any("intervention" in k or callable(v) for k, v in ls.items() if k not in ("groups", "hidden"))
