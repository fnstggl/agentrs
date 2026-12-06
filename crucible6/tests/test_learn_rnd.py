"""PPO + RND (intrinsic bonus computed by the learner): novelty decays with repetition, env and intrinsic signals stay
separate, matched frozen control, save/load."""
import jax
import jax.numpy as jnp
import numpy as np

from crucible6.learn import PPOHParams, PPORND, PPORNN, RNDHParams, frozen
from crucible6.learn.toy import bandit
from crucible6.learn.train import FusedTrainer, make_rollout

SMALL = PPOHParams(lr=3e-3, n_steps=16, n_minibatches=2, update_epochs=4, hidden=32, conv_channels=4, vec_hidden=16,
                   ent_coef=0.003)
RND = RNDHParams(feat=32, hidden=64)
FE = bandit(n_worlds=8, n_agents=2, n_actions=4, ep_len=8)


def _batch(L, ls, key):
    N = FE.n_worlds * FE.n_agents
    env_state, obs = FE.reset(key)
    carry = (env_state, obs, jnp.ones((N,), bool), L.initial_hidden(N), key)
    (env_state, obs, first, hidden, _), tr = jax.jit(make_rollout(FE, L, 16))(ls["params"], carry)
    fo = {k: v.reshape((N,) + v.shape[2:]) for k, v in obs.items()}
    b = {k: tr[k] for k in ("grid", "vec", "first", "action", "logp", "value", "reward", "done", "valid")}
    b.update(init_hidden=L.initial_hidden(N), last_value=L.policy_value(ls["params"], hidden, fo, first),
             last_grid=fo["grid"], last_vec=fo["vec"])
    return b


def test_intrinsic_bonus_decreases_on_repeated_observations():
    L = PPORND(FE, 0, hp=SMALL, rnd=RND)
    ls = L.init()
    b = _batch(L, ls, jax.random.PRNGKey(0))
    raw0 = L.intrinsic_jit(ls["params"], ls["extra"], b)[0]
    m0 = float(raw0.sum() / jnp.maximum((raw0 > 0).sum(), 1))
    for _ in range(8):                                   # the same observations, seen again and again
        ls, metrics = L.update(ls, b)
    raw, _, xn, mask, _ = L.intrinsic_jit(ls["params"], ls["extra"], b)
    m1 = float(raw.sum() / jnp.maximum(mask.sum(), 1))
    assert m1 < 0.3 * m0, (m0, m1)
    # a never-seen observation is more novel than the repeated ones
    novel = {"grid": b["grid"][:1] + 1.0, "vec": b["vec"][:1] * 0 + 3.0}
    nb = dict(b, grid=jnp.concatenate([novel["grid"]] * 16), vec=jnp.concatenate([novel["vec"]] * 16),
              last_grid=novel["grid"][0], last_vec=novel["vec"][0])
    raw_novel = L.intrinsic_jit(ls["params"], ls["extra"], nb)[0]
    assert float(raw_novel.sum() / jnp.maximum((raw_novel > 0).sum(), 1)) > 5 * m1


def test_env_and_intrinsic_signals_stay_separate():
    L = PPORND(FE, 0, hp=SMALL, rnd=RND)
    ls, _, curve = FusedTrainer(FE, L, chunk=20).run(L.init(), 20, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    for row in curve:
        assert 0.0 <= row["reward_mean"] <= 1.0                     # environment signal only (bandit reward in {0,1})
        assert row["ep_return"] is None or row["ep_return"] <= 8.0   # env episode return: 8 steps x reward <= 1
        assert {"reward_int", "reward_int_raw", "rnd_loss", "adv_int_std", "adv_ext_std"} <= set(row)
    assert curve[-1]["reward_int_raw"] < curve[0]["reward_int_raw"]                  # novelty decays
    assert np.mean([c["reward_mean"] for c in curve[-5:]]) > curve[0]["reward_mean"]  # the env task is still learned
    # update_ex is pure: the environment reward in the batch is never modified by the learner
    b = _batch(L, ls, jax.random.PRNGKey(3))
    r_before = np.asarray(b["reward"]).copy()
    L.update(ls, b)
    np.testing.assert_array_equal(np.asarray(b["reward"]), r_before)
    assert "intrinsic" in L.declared_priors()["rewards"] and L.declared_priors()["track"] == "A"


def test_matched_frozen_control_and_save_load():
    # flax initialises every submodule from its own path, so the RND learner's policy at init equals PPORNN(seed) and
    # Frozen(seed): the L1-A frozen control is also the matched control of the RND learner
    R, P, F = PPORND(FE, 3, hp=SMALL, rnd=RND), PPORNN(FE, 3, hp=SMALL), frozen(FE, 3, hp=SMALL)
    obs = {"grid": jax.random.uniform(jax.random.PRNGKey(0), (16,) + FE.obs_shapes["grid"]),
           "vec": jax.random.uniform(jax.random.PRNGKey(1), (16,) + FE.obs_shapes["vec"])}
    first = jnp.ones((16,), bool)
    k = jax.random.PRNGKey(5)
    a_r = R.policy_step(R.init_params(), R.initial_hidden(16), obs, first, k)
    a_f = F.policy_step(F.init()["params"], F.initial_hidden(16), obs, first, k)
    np.testing.assert_array_equal(np.asarray(a_r[1]), np.asarray(a_f[1]))          # same sampled actions
    np.testing.assert_allclose(np.asarray(a_r[2]), np.asarray(a_f[2]), rtol=1e-6)  # same log-probabilities
    assert P.param_count() < R.param_count()
    L = PPORND(FE, 4, hp=SMALL, rnd=RND)
    ls = L.init()
    ls, _ = L.update(ls, _batch(L, ls, jax.random.PRNGKey(0)))
    ls2 = L.load(L.save(ls))
    for a, b in zip(jax.tree_util.tree_leaves({k: ls[k] for k in L.STATE_KEYS}),
                    jax.tree_util.tree_leaves({k: ls2[k] for k in L.STATE_KEYS})):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
