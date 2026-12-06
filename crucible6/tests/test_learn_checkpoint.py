"""Kill-and-resume equality of the fused trainer's checkpoints (review R-K-4)."""
import jax
import numpy as np
import pytest

from crucible6.learn import PPOHParams, PPORNN
from crucible6.learn import checkpoint
from crucible6.learn.toy import bandit
from crucible6.learn.train import FusedTrainer

SMALL = PPOHParams(lr=3e-3, n_steps=16, n_minibatches=2, update_epochs=4, hidden=32, conv_channels=4, vec_hidden=16,
                   ent_coef=0.003, anneal_lr=True, anneal_updates=40)
FE = bandit(n_worlds=8, n_agents=2, n_actions=4, ep_len=8)


def _strip(curve):
    return [{k: v for k, v in r.items() if k != "wall_s"} for r in curve]


def test_kill_and_resume_is_bit_identical(tmp_path):
    keys = (jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    L = PPORNN(FE, 0, hp=SMALL)
    ls_a, carry_a, curve_a = FusedTrainer(FE, L, chunk=10).run(L.init(), 40, *keys)
    # "killed" after 20 updates: the process state is gone, only the checkpoint directory survives
    d = tmp_path / "ckpt"
    L1 = PPORNN(FE, 0, hp=SMALL)
    FusedTrainer(FE, L1, chunk=10).run(L1.init(), 20, *keys, ckpt_dir=d)
    assert checkpoint.latest(d).name == "ckpt-00000020.msgpack"
    (d / ".ckpt-00000030.msgpack.999.tmp").write_bytes(b"torn write")      # an interrupted save is ignored
    L2 = PPORNN(FE, 0, hp=SMALL)                                           # fresh learner and trainer objects
    ls_b, carry_b, curve_b = FusedTrainer(FE, L2, chunk=10).run(L2.init(), 40, *keys, ckpt_dir=d)
    for x, y in zip(jax.tree_util.tree_leaves(carry_a), jax.tree_util.tree_leaves(carry_b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))      # params, optimiser, env, RNG, hidden
    assert _strip(curve_a) == _strip(curve_b) and len(curve_b) == 40
    assert checkpoint.latest(d).name == "ckpt-00000040.msgpack"


def test_corrupt_checkpoint_falls_back_and_pool_mismatch_is_refused(tmp_path):
    d = tmp_path / "c"
    L = PPORNN(FE, 1, hp=SMALL)
    tr = FusedTrainer(FE, L, chunk=10)
    tr.run(L.init(), 20, jax.random.PRNGKey(1), jax.random.PRNGKey(2), ckpt_dir=d)
    newest = checkpoint.latest(d)
    newest.write_bytes(newest.read_bytes()[:-7] + b"garbage")             # checksum no longer verifies
    assert checkpoint.latest(d).name == "ckpt-00000010.msgpack"
    template = tr.init_carry(L.init(), jax.random.PRNGKey(1), jax.random.PRNGKey(2))
    bad = list(template)
    bad[4] = dict(template[4], pool_p={"x": np.ones(3)}, pool_s={})       # a different world pool
    with pytest.raises(ValueError):
        checkpoint.load(d, tuple(bad))


def test_kill_and_resume_on_real_worlds_with_pool(tmp_path):
    from crucible6.config import WorldConfig
    from crucible6.env import VecEnv
    from crucible6.env.pool import WorldPool
    cfg = WorldConfig(height=12, width=12, n_agents=2, n_sources=3, horizon=24)
    pool = WorldPool.build(cfg, [31, 32], workers=2)
    fe = VecEnv(cfg, "jax", n_worlds=2, mode="intake", pool=pool, horizon=24).functional()
    keys = (jax.random.PRNGKey(4), jax.random.PRNGKey(5))
    hp = PPOHParams(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4, vec_hidden=8)
    L = PPORNN(cfg, 0, hp=hp)
    tr = FusedTrainer(fe, L, chunk=2)          # one compiled trainer (fresh-object resume is covered above)
    _, carry_a, curve_a = tr.run(L.init(), 6, *keys)
    d = tmp_path / "ck"
    tr.run(L.init(), 2, *keys, ckpt_dir=d)
    _, carry_b, curve_b = tr.run(L.init(), 6, *keys, ckpt_dir=d)
    for x, y in zip(jax.tree_util.tree_leaves(carry_a), jax.tree_util.tree_leaves(carry_b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert _strip(curve_a) == _strip(curve_b)
    assert checkpoint.latest(d).stat().st_size < 2_000_000          # the world pool is not stored
