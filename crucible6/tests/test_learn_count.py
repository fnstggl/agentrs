"""PPO + episodic count bonus (computed by the learner): decays with repeated visits within an episode, restarts at
every episode (does not decay across training), stays separate from the environment signal; save/load."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6.learn import CountHParams, PPOCount, PPOHParams
from crucible6.learn.toy import bandit
from crucible6.learn.train import FusedTrainer

SMALL = PPOHParams(lr=3e-3, n_steps=16, n_minibatches=2, update_epochs=4, hidden=32, conv_channels=4, vec_hidden=16,
                   ent_coef=0.003)
FE = bandit(n_worlds=8, n_agents=2, n_actions=4, ep_len=8)


def test_bonus_decays_within_an_episode_and_restarts_at_the_next():
    L = PPOCount(FE, 0, hp=SMALL, count=CountHParams(beta=1.0, n_bits=8))
    T, N = 8, 2
    obs = {"grid": jnp.zeros((T, N, 3, 3, 1)), "vec": jnp.ones((T, N, 5))}     # the same observation every step
    done = np.zeros((T, N), bool)
    done[3] = True                                                             # the episode ends at t=3
    batch = {"grid": obs["grid"], "vec": obs["vec"], "last_grid": obs["grid"][0], "last_vec": obs["vec"][0],
             "first": jnp.zeros((T, N), bool), "valid": jnp.ones((T, N), bool), "done": jnp.asarray(done)}
    bonus, extra = L.bonus(L.init_extra(None, N), batch)
    b = np.asarray(bonus[:, 0])
    np.testing.assert_allclose(b[:3], [1.0, 1 / np.sqrt(2), 1 / np.sqrt(3)], rtol=1e-6)
    assert b[3] == 0.0                                                         # o_{t+1} belongs to a new episode
    np.testing.assert_allclose(b[4:], [1.0, 1 / np.sqrt(2), 1 / np.sqrt(3), 0.5], rtol=1e-6)
    assert int(np.asarray(extra["counts"]).sum()) == 2 * 4                     # 4 visits since the reset, 2 actors


def test_bonus_separate_from_env_signal_and_save_load():
    L = PPOCount(FE, 0, hp=SMALL, count=CountHParams(beta=0.05))
    ls, _, curve = FusedTrainer(FE, L, chunk=20).run(L.init(), 20, jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    for row in curve:
        assert 0.0 <= row["reward_mean"] <= 1.0 and row["bonus_mean"] > 0.0
    assert np.mean([c["reward_mean"] for c in curve[-5:]]) > curve[0]["reward_mean"]
    ls2 = L.load(L.save(ls))
    for a, b in zip(jax.tree_util.tree_leaves({k: ls[k] for k in L.STATE_KEYS}),
                    jax.tree_util.tree_leaves({k: ls2[k] for k in L.STATE_KEYS})):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    d = L.declared_priors()
    assert d["track"] == "A" and "count bonus" in d["rewards"]
