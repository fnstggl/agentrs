"""The L1-V observation-only forager (scripts/l1v_forager.py, D6-68 positive control) receives nothing but the agent's
own observation and its own memory, and it runs through the learner's evaluator path.

* It is constructed from the declared configuration only. Its module imports nothing that holds world params, pool
  records or simulator state.
* policy_step takes (params, hidden, obs, first, key) like PPORNN. obs must hold exactly "grid" and "vec" with the
  declared shapes, and the call is traced under jit, so it cannot reach anything else.
* make_evaluator(fe, Forager(cfg)) runs and records every agent-episode.
* Identical observations and memory give identical actions whatever the world behind them.
"""
import ast
import inspect
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import l1v_forager as LF  # noqa: E402

from crucible6 import gen, schema  # noqa: E402
from crucible6.config import WorldConfig  # noqa: E402
from crucible6.env import VecEnv  # noqa: E402
from crucible6.env.pool import WorldPool  # noqa: E402
from crucible6.learn.train import make_evaluator  # noqa: E402

CFG = WorldConfig(height=12, width=12, n_agents=4, deposit_fraction=0.35, deposit_max=24)


def test_constructed_from_the_declared_configuration_only():
    assert list(inspect.signature(LF.Forager.__init__).parameters) == ["self", "cfg"]
    tree = ast.parse(Path(LF.__file__).read_text())
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
        {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert mods <= {"__future__", "jax", "jax.numpy", "crucible6", "crucible6.config"}, mods
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "crucible6"
             for a in n.names}
    assert names == {"schema"}                                   # action ids / observation layout only
    assert list(inspect.signature(LF.Forager.policy_step).parameters) == ["self", "params", "hidden", "obs", "first",
                                                                          "key"]


def test_policy_sees_only_grid_and_vec_and_is_deterministic_in_them():
    F = LF.Forager(CFG)
    sh = schema.obs_shapes(CFG)
    N = 8
    rng = np.random.default_rng(0)
    obs = {"grid": jnp.asarray((rng.random((N,) + tuple(sh["grid"])) < 0.1).astype(np.float32)),
           "vec": jnp.asarray(rng.random((N,) + tuple(sh["vec"])).astype(np.float32))}
    h0 = F.initial_hidden(N)
    first = jnp.zeros((N,), bool)
    step = jax.jit(F.policy_step)
    h1, a1, lp, v = step(None, h0, obs, first, jax.random.PRNGKey(0))
    h2, a2, _, _ = step(None, h0, obs, first, jax.random.PRNGKey(99))       # the key is unused: deterministic
    assert np.array_equal(np.asarray(a1), np.asarray(a2)) and np.array_equal(np.asarray(h1), np.asarray(h2))
    assert a1.shape == (N,) and ((np.asarray(a1) >= 0) & (np.asarray(a1) < schema.n_actions(CFG))).all()
    assert h1.shape == h0.shape


def test_runs_through_the_learner_evaluator_path():
    seeds = [21, 22]
    ps = [gen.generate(CFG, s) for s in seeds]
    pool = WorldPool(CFG, seeds, ps, [gen.initial_state(CFG, p, s) for p, s in zip(ps, seeds)],
                     [{"seed_requested": s, "seed_used": s, "tries": 1, "rejections": []} for s in seeds])
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="intake", pool=pool, horizon=CFG.horizon, order="sequential").functional()
    ev = make_evaluator(fe, LF.Forager(CFG))
    r = jax.device_get(ev(None, jax.random.PRNGKey(0), jax.random.PRNGKey(1)))
    assert np.asarray(r["recorded"]).all()
    assert (np.asarray(r["ep_len"]) > 0).all()
