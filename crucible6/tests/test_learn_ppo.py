"""Learner tests (INTERFACE_CONTRACTS 6): PPO-GRU learns toy tasks, update mechanics, masking, controls, save/load."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6.config import WorldConfig
from crucible6.env.functional import ObjectEnv
from crucible6.learn import Frozen, PPOHParams, PPORNN, RandomPolicy, frozen, ppo_rnn, random_policy
from crucible6.learn.ppo_rnn import compute_gae, ppo_loss
from crucible6.learn.toy import bandit
from crucible6.learn.train import FusedTrainer, rollout_metrics, train_python

import os

SMALL = PPOHParams(lr=3e-3, n_steps=16, n_minibatches=2, update_epochs=4, hidden=32, conv_channels=4, vec_hidden=16,
                   ent_coef=0.003)
FE = bandit(n_worlds=8, n_agents=2, n_actions=4, ep_len=8)     # one shape for most tests: compiled functions are shared


def _rollout_batch(fe, L, ls, key, n_steps=16):
    from crucible6.learn.train import make_rollout
    N = fe.n_worlds * fe.n_agents
    env_state, obs = fe.reset(key)
    carry = (env_state, obs, jnp.ones((N,), bool), L.initial_hidden(N), key)
    (env_state, obs, first, hidden, _), tr = jax.jit(make_rollout(fe, L, n_steps))(ls["params"], carry)
    fo = {k: v.reshape((N,) + v.shape[2:]) for k, v in obs.items()}
    batch = {k: tr[k] for k in ("grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid")}
    batch["init_hidden"] = L.initial_hidden(N)
    batch["last_value"] = L.policy_value(ls["params"], hidden, fo, first)
    return batch


def _loss_fn(L):
    def f(params, b):
        adv, tg = compute_gae(b["reward"], b["value"], b["done"], b["last_value"], .99, .95)
        return ppo_loss(params, L.net.apply, L.hp, b["init_hidden"], b, adv, tg)
    return f


def test_ppo_learns_contextual_bandit():
    L = PPORNN(FE, seed=0, hp=SMALL)
    ls, _, curve = FusedTrainer(FE, L, chunk=40).run(L.init(), 80, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    first, last = curve[0]["reward_mean"], np.mean([c["reward_mean"] for c in curve[-5:]])
    assert first < 0.45 and last > 0.85, (first, last)


@pytest.mark.skipif(not os.environ.get("CRUCIBLE6_SLOW"), reason="slow (~15 s); set CRUCIBLE6_SLOW=1")
def test_ppo_gru_learns_memory_cue():
    fe = bandit(n_worlds=32, n_agents=2, n_actions=2, ep_len=3, memory=True)
    L = PPORNN(fe, seed=0, hp=SMALL)
    ls, _, curve = FusedTrainer(fe, L, chunk=50).run(L.init(), 150, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    ret = [c["ep_return"] for c in curve]
    assert np.mean(ret[:5]) < 0.7 and np.mean(ret[-10:]) > 0.9, (np.mean(ret[:5]), np.mean(ret[-10:]))


def test_first_epoch_ratio_is_one_and_update_improves_fixed_batch():
    L = PPORNN(FE, seed=3, hp=SMALL)
    ls = L.init()
    batch = _rollout_batch(FE, L, ls, jax.random.PRNGKey(0))
    adv, targets = compute_gae(batch["reward"], batch["value"], batch["done"], batch["last_value"], .99, .95)
    _, aux = jax.jit(_loss_fn(L))(ls["params"], batch)
    assert abs(float(aux["approx_kl"])) < 1e-6 and float(aux["clip_frac"]) == 0.0   # recurrent re-run is exact

    @jax.jit
    def fwd(params):
        _, logits, v = L.net.apply(params, batch["init_hidden"], batch["grid"], batch["vec"], batch["first"])
        return jax.nn.log_softmax(logits), v

    v0 = float(jnp.mean(jnp.square(fwd(ls["params"])[1] - targets)))
    for _ in range(5):
        ls, m = L.update(ls, batch)
    lp, v = fwd(ls["params"])
    # unclipped critic error against the fixed targets falls (value clipping bounds the move per update)
    assert float(jnp.mean(jnp.square(v - targets))) < 0.85 * v0
    # probability moved toward actions with positive normalised advantage (what the surrogate maximises)
    advn = adv - jnp.mean(adv)
    new_logp = jnp.take_along_axis(lp, batch["action"][..., None], -1)[..., 0]
    assert float(jnp.mean((new_logp - batch["logp"]) * jnp.sign(advn))) > 0


def test_invalid_steps_do_not_affect_the_loss():
    L = PPORNN(FE, seed=1, hp=SMALL)
    ls = L.init()
    b = _rollout_batch(FE, L, ls, jax.random.PRNGKey(5))
    # actor 0 died on step 3 (done) and is invalid afterwards
    valid = np.ones(b["valid"].shape, bool)
    valid[4:, 0] = False
    done = np.asarray(b["done"]).copy()
    done[3, 0] = True
    b = dict(b, valid=jnp.asarray(valid), done=jnp.asarray(done))
    b2 = dict(b, reward=b["reward"].at[4:, 0].set(123.0), action=b["action"].at[4:, 0].set(3),
              value=b["value"].at[4:, 0].set(-50.0), logp=b["logp"].at[4:, 0].set(-9.0))
    vg = jax.jit(jax.value_and_grad(lambda p, bb: _loss_fn(L)(p, bb)[0]))
    (l1, g1), (l2, g2) = vg(ls["params"], b), vg(ls["params"], b2)
    assert float(l1) == pytest.approx(float(l2), rel=1e-6)
    for x, y in zip(jax.tree_util.tree_leaves(g1), jax.tree_util.tree_leaves(g2)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-5, atol=1e-7)


def test_controls_and_declarations():
    cfg = WorldConfig()
    p, f, r = ppo_rnn(cfg, 7), frozen(cfg, 7), random_policy(cfg, 7)
    for a, b in zip(jax.tree_util.tree_leaves(p.init()["params"]), jax.tree_util.tree_leaves(f.init()["params"])):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))      # matched frozen control
    assert p.param_count() == f.param_count() > 10_000 and r.param_count() == 0
    for L in (p, f, r):
        d = L.declared_priors()
        assert d["track"] == "A" and d["pretrained_weights"] is None and d["demonstrations"] is None
        assert d["language"] is None
    assert p.declared_priors()["updates_weights"] and not f.declared_priors()["updates_weights"]
    fls = f.init()
    fls2, m = f.update(fls, None)
    assert m == {} and fls2 is fls


def test_act_shapes_independent_actors_and_random_uniformity():
    fe = FE
    obs = fe.reset(jax.random.PRNGKey(0))[1]
    for L in (PPORNN(fe, 0, hp=SMALL), Frozen(fe, 0, hp=SMALL), RandomPolicy(fe, 0)):
        ls = L.init()
        a, ls = L.act(ls, obs, jax.random.PRNGKey(1))
        assert a.shape == (8, 2) and a.dtype == jnp.int32 and ls["hidden"].shape[0] == 16
    # one actor's action distribution does not depend on another actor's observation
    L = PPORNN(fe, 0, hp=SMALL)
    ls = L.init()
    flat = {k: v.reshape((16,) + v.shape[2:]) for k, v in obs.items()}
    ap = jax.jit(L.apply)
    _, lg, _ = ap(ls["params"], L.initial_hidden(16), flat, jnp.ones((16,), bool))
    flat2 = dict(flat, vec=flat["vec"].at[1:].set(7.0))
    _, lg2, _ = ap(ls["params"], L.initial_hidden(16), flat2, jnp.ones((16,), bool))
    np.testing.assert_allclose(np.asarray(lg[0]), np.asarray(lg2[0]), rtol=1e-6)
    R = RandomPolicy(fe, 0)
    big = {k: jnp.zeros((4000,) + tuple(fe.obs_shapes[k])) for k in ("grid", "vec")}
    acts, _ = R.act(R.init(), big, jax.random.PRNGKey(3))
    counts = np.bincount(np.asarray(acts), minlength=4)
    assert counts.min() > 850 and counts.max() < 1150


def test_save_load_round_trip():
    fe = FE
    L = PPORNN(fe, seed=11, hp=SMALL)
    ls = L.init()
    ls, _ = L.update(ls, _rollout_batch(fe, L, ls, jax.random.PRNGKey(0)))   # non-trivial optimizer state
    obs = fe.reset(jax.random.PRNGKey(4))[1]
    _, ls = L.act(ls, obs, jax.random.PRNGKey(2))                            # non-zero recurrent state
    blob = L.save(ls)
    assert isinstance(blob, bytes)
    ls2 = L.load(blob)
    for k in PPORNN.STATE_KEYS:
        for a, b in zip(jax.tree_util.tree_leaves(ls[k]), jax.tree_util.tree_leaves(ls2[k])):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    a1, _ = L.act(ls, obs, jax.random.PRNGKey(9))
    a2, _ = L.act(ls2, obs, jax.random.PRNGKey(9))
    np.testing.assert_array_equal(np.asarray(a1), np.asarray(a2))
    with pytest.raises(ValueError):
        PPORNN(fe, seed=11, hp=PPOHParams(hidden=64)).load(blob)
    for C in (Frozen(fe, 1, hp=SMALL), RandomPolicy(fe, 1)):
        s = C.init()
        assert jax.tree_util.tree_structure(C.load(C.save(s))) == jax.tree_util.tree_structure(s)


def test_contract_python_loop_and_control_rollouts():
    fe = FE
    L = PPORNN(fe, seed=0, hp=SMALL)
    ls, curve = train_python(ObjectEnv(fe), L, L.init(), n_updates=2, key=jax.random.PRNGKey(0), n_steps=16)
    assert len(curve) == 2 and curve[-1]["episodes"] > 0 and np.isfinite(curve[-1]["loss"])
    R = RandomPolicy(fe, 0)
    ms = rollout_metrics(fe, R, R.init(), 4, 16, jax.random.PRNGKey(0), jax.random.PRNGKey(1))
    assert abs(np.mean([m["reward_mean"] for m in ms]) - 0.25) < 0.08


def test_patch_conv_equals_standard_conv():
    import flax.linen as nn
    from crucible6.learn.nets import PatchConv3x3
    x = jax.random.normal(jax.random.PRNGKey(0), (3, 5, 5, 4))
    pc = PatchConv3x3(6)
    p = pc.init(jax.random.PRNGKey(1), x)
    conv = nn.Conv(6, (3, 3), padding="SAME")
    k = p["params"]["Dense_0"]["kernel"].reshape(3, 3, 4, 6)          # (dy, dx, c) order of the patch concat
    cp = {"params": {"kernel": k, "bias": p["params"]["Dense_0"]["bias"]}}
    np.testing.assert_allclose(np.asarray(pc.apply(p, x)), np.asarray(conv.apply(cp, x)), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not os.environ.get("CRUCIBLE6_SLOW"), reason="slow subprocess (~25 s); set CRUCIBLE6_SLOW=1")
def test_data_parallel_host_devices_keep_replicas_identical_and_learn():
    """FusedTrainer over 2 XLA host devices (subprocess: the device count is fixed at jax import)."""
    import subprocess
    import sys
    import textwrap
    code = textwrap.dedent("""
        import jax, numpy as np
        from crucible6.learn import PPORNN, PPOHParams
        from crucible6.learn.toy import bandit
        from crucible6.learn.train import FusedTrainer
        assert len(jax.devices()) == 2
        fe = bandit(n_worlds=4, n_agents=2, n_actions=4, ep_len=8)        # per device
        hp = PPOHParams(lr=3e-3, n_steps=16, n_minibatches=2, hidden=32, conv_channels=4, vec_hidden=16, ent_coef=0.003)
        L = PPORNN(fe, 0, hp=hp)
        tr = FusedTrainer(fe, L, chunk=40, n_devices=2)
        ls, carry, curve = tr.run(L.init(), 80, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
        for x in jax.tree_util.tree_leaves(carry[0]):
            x = np.asarray(x)
            assert np.array_equal(x[0], x[1])
        assert curve[-1]["agent_steps"] == 80 * 16 * 16
        print("RESULT", curve[0]["reward_mean"], np.mean([c["reward_mean"] for c in curve[-5:]]))
    """)
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=2", JAX_PLATFORMS="cpu",
               PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "src"))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-3000:]
    first, last = map(float, out.stdout.split("RESULT")[1].split())
    assert first < 0.45 and last > 0.85, (first, last)
