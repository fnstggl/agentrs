"""Data-parallel population training over XLA host devices (crucible6.learn.pop.make_pop_train(n_devices > 1)).

Each check runs in a subprocess (the device count is fixed when jax is imported):
* the data-parallel factorised-PPO update on a batch split across 2 devices equals the one-device update on the
  concatenated batch (one minibatch per epoch, so both see the same minibatch; float summation order differs:
  |diff| <= 1e-5), for parameters, optimiser state and metrics;
* the data-parallel trainer keeps every replica identical, reduces the episode statistics across devices, and learns
  the factorised toy task (each trained slot's probability of the rewarded action and symbol > 0.5, chance 0.25 / 0.2,
  mean > 0.8; the masked slot never changes).
With n_devices == 1 the trainer is the unchanged single-device code (test_learn_pop.py checks it equals train_python).
"""
import os
import subprocess
import sys
import textwrap

SRC = os.path.join(os.path.dirname(__file__), "..", "src")


def _run(code: str, timeout: int = 600) -> str:
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=2", JAX_PLATFORMS="cpu",
               PYTHONPATH=SRC)
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True,
                         timeout=timeout)
    assert out.returncode == 0, out.stderr[-4000:]
    return out.stdout


def test_dp_update_equals_single_device_update_on_the_union():
    out = _run("""
        import functools, jax, jax.numpy as jnp, numpy as np
        from crucible6.learn import PPOHParams
        from crucible6.learn import nets
        from crucible6.learn.pop import fppo_update
        from crucible6.learn.ppo_rnn import make_optimizer
        assert len(jax.devices()) == 2
        hp = PPOHParams(lr=3e-3, n_steps=6, n_minibatches=1, update_epochs=3, hidden=16, conv_channels=4,
                        vec_hidden=8, ent_coef=0.01)
        net = nets.FactorisedActorCriticGRU(n_actions=5, n_sym_heads=2, n_sym=4, hidden=16, conv_channels=4,
                                            vec_hidden=8)
        T, N = 6, 8
        g = np.random.default_rng(0)
        params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, 16)), jnp.zeros((1, 1, 3, 3, 2)), jnp.zeros((1, 1, 7)),
                          jnp.zeros((1, 1), bool))
        tx = make_optimizer(hp)
        opt = tx.init(params)
        batch = {"grid": jnp.asarray(g.random((T, N, 3, 3, 2)), jnp.float32),
                 "vec": jnp.asarray(g.random((T, N, 7)), jnp.float32),
                 "first": jnp.asarray(g.random((T, N)) < 0.1), "action": jnp.asarray(g.integers(0, 5, (T, N))),
                 "utter": jnp.asarray(g.integers(0, 4, (T, N, 2))), "logp": jnp.asarray(-g.random((T, N)) * 3, jnp.float32),
                 "value": jnp.asarray(g.random((T, N)), jnp.float32), "reward": jnp.asarray(g.random((T, N)), jnp.float32),
                 "done": jnp.asarray(g.random((T, N)) < 0.1), "valid": jnp.asarray(g.random((T, N)) < 0.8),
                 "init_hidden": jnp.asarray(g.random((N, 16)), jnp.float32),
                 "last_value": jnp.asarray(g.random(N), jnp.float32)}
        rng = jax.random.PRNGKey(5)
        one = jax.jit(functools.partial(fppo_update, net=net, tx=tx, hp=hp, sym_ent_coef=0.002))
        p1, o1, r1, m1 = one(params, opt, batch, rng)
        def shard(x, ax):
            x = np.asarray(x)
            return np.stack(np.split(x, 2, axis=ax))
        sb = {k: shard(v, 0 if k in ("init_hidden", "last_value") else 1) for k, v in batch.items()}
        rep = lambda t: jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (2,) + jnp.shape(x)), t)
        dp = jax.pmap(functools.partial(fppo_update, net=net, tx=tx, hp=hp, sym_ent_coef=0.002, axis_name="dev"),
                      axis_name="dev")
        p2, o2, r2, m2 = dp(rep(params), rep(opt), sb, rep(rng))
        worst = 0.0
        for a, b in zip(jax.tree_util.tree_leaves((p1, o1)), jax.tree_util.tree_leaves((p2, o2))):
            a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
            assert np.array_equal(b[0], b[1])                  # replicas identical
            worst = max(worst, float(np.max(np.abs(a - b[0]))) if a.size else 0.0)
        for k in m1:
            worst = max(worst, abs(float(m1[k]) - float(np.asarray(m2[k])[0])))
        moved = max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in
                    zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(p1)))
        print("RESULT", worst, moved)
    """)
    worst, moved = map(float, out.split("RESULT")[1].split())
    assert moved > 1e-4 and worst <= 1e-5, (worst, moved)


def test_dp_trainer_keeps_replicas_identical_and_learns():
    out = _run("""
        import jax, jax.numpy as jnp, numpy as np
        from crucible6.learn import PPOHParams, PopLearner, PopulationSpec, make_pop_train, unreplicate
        from crucible6.learn.toy import utter_bandit
        assert len(jax.devices()) == 2
        SMALL = PPOHParams(lr=3e-3, n_steps=8, n_minibatches=2, update_epochs=4, hidden=32, conv_channels=4,
                           vec_hidden=16, ent_coef=0.003)
        fe = utter_bandit(n_worlds=2)                                  # per device: 2 x 2 = 4 worlds in all
        PL = PopLearner(fe, PopulationSpec("independent", train_mask=(1, 1, 0)), 0, hp=SMALL)
        ls0 = PL.init()
        init, train = make_pop_train(fe, PL, n_steps=8, n_devices=2)
        carry = init(ls0, jax.random.PRNGKey(0))
        for _ in range(3):
            carry, m = train(carry, 60)
        m2 = m
        ls = unreplicate(carry)                                        # raises if replicas diverged
        n_ep = np.asarray(m2["stats/n_world_ep"])
        assert np.array_equal(n_ep[0], n_ep[1]) and n_ep[0].sum() == 60 * 8 * 4 // 8   # summed over both devices
        same = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in
                   zip(jax.tree_util.tree_leaves(ls["groups"][2]["params"]),
                       jax.tree_util.tree_leaves(ls0["groups"][2]["params"])))
        cue = np.tile(np.arange(4)[:, None], (1, 3))
        obs = {"grid": np.zeros((4, 3, 3, 3, 1), np.float32), "vec": np.eye(4, dtype=np.float32)[cue]}
        d = PL.policy_dist(ls, obs, [jnp.zeros((4, 32))] * 3, first=np.ones((4, 3), bool))
        pa = np.take_along_axis(d["action_probs"], cue[..., None], -1)[..., 0].mean(0)
        ps = np.take_along_axis(d["symbol_probs"][:, :, 0], (cue + 1)[..., None], -1)[..., 0].mean(0)
        print("RESULT", int(same), pa[0], pa[1], ps[0], ps[1], pa[2])
    """)
    same, a0, a1, s0, s1, a2 = map(float, out.split("RESULT")[1].split())
    assert same == 1.0
    assert min(a0, a1, s0, s1) > 0.5 and (a0 + a1 + s0 + s1) / 4 > 0.8 and a2 < 0.4, (a0, a1, s0, s1, a2)
