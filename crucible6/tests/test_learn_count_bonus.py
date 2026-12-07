"""Episodic SimHash count bonus (learn.count_bonus; D6-53 Step 1, frozen definition): the four required tests.

1. The bonus never appears in Y, evaluation outputs or any evaluator metric: the trainer's declared-signal reward,
   episode statistics and the environment's info are identical with and without the bonus (same key, first update),
   the bonus is reported only as bonus_mean, and no evaluation / evaluator code refers to it.
2. Perturbing only the message fields (grid msg_*, signal_*; vec heard_*, own_utter_*) leaves the hash code unchanged.
3. Counts reset at episode boundaries.
4. No hidden-state field enters the hash input: the input is the observation (schema.obs_grid_channels /
   obs_vec_fields) minus the message fields, nothing else.
"""
import inspect
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from crucible6 import gen, schema
from crucible6.config import M2Config, M3Config, WorldConfig
from crucible6.env import VecEnv
from crucible6.env.pool import WorldPool
from crucible6.learn import PPOHParams, PopLearner, PopulationSpec, make_pop_train
from crucible6.learn.pop import make_pop_act
from crucible6.learn.count_bonus import BETA, EXCLUDED_PREFIXES, N_BITS, SimHashCounter

CFG = WorldConfig(height=10, width=10, n_agents=2, m2=M2Config(), m3=M3Config(bandwidth=2, comm_range=-1))
ROOT = Path(__file__).resolve().parents[1]


def _counter():
    return SimHashCounter(schema.obs_shapes(CFG), schema.obs_grid_channels(CFG), schema.obs_vec_fields(CFG), seed=3)


def test_frozen_definition_and_hash_input_is_the_observation_minus_message_fields():
    c = _counter()
    assert (c.beta, c.n_bits) == (BETA, N_BITS) == (0.05, 12)
    gn, vn = schema.obs_grid_channels(CFG), schema.obs_vec_fields(CFG)
    kept_g = [gn[i] for i in c.gk]
    kept_v = [vn[i] for i in c.vk]
    assert kept_g == [n for n in gn if not n.startswith(EXCLUDED_PREFIXES)]
    assert kept_v == [n for n in vn if not n.startswith(EXCLUDED_PREFIXES)]
    assert any(n.startswith("msg_") for n in gn) and any(n.startswith("own_utter_") for n in vn)
    hidden = set(schema.HIDDEN_PARAMS)
    assert not hidden & (set(kept_g) | set(kept_v))                  # nothing but observation fields
    V = CFG.view
    assert c.d_in == V * V * len(kept_g) + len(kept_v)
    sig = inspect.signature(SimHashCounter.step)                      # the bonus sees the observation only
    assert list(sig.parameters) == ["self", "counts", "grid", "vec", "first"]


def test_message_fields_do_not_change_the_code():
    c = _counter()
    g = np.random.default_rng(0)
    sh = schema.obs_shapes(CFG)
    gn, vn = schema.obs_grid_channels(CFG), schema.obs_vec_fields(CFG)
    gm = [i for i, n in enumerate(gn) if n.startswith(EXCLUDED_PREFIXES)]
    vm = [i for i, n in enumerate(vn) if n.startswith(EXCLUDED_PREFIXES)]
    grid = g.random((16,) + tuple(sh["grid"])).astype(np.float32)
    vec = g.random((16,) + tuple(sh["vec"])).astype(np.float32)
    base = np.asarray(c.codes(grid, vec))
    g2, v2 = grid.copy(), vec.copy()
    g2[..., gm] = g.random(g2[..., gm].shape)
    v2[..., vm] = g.random(v2[..., vm].shape)
    assert np.array_equal(np.asarray(c.codes(g2, v2)), base)
    g3 = grid.copy()
    keep = [i for i in range(len(gn)) if i not in gm]
    g3[..., keep] = g.random(g3[..., keep].shape)
    assert (np.asarray(c.codes(g3, vec)) != base).mean() > 0.5        # non-message content does change it


def test_counts_reset_at_episode_boundaries():
    c = _counter()
    sh = schema.obs_shapes(CFG)
    grid = jnp.zeros((1, 1) + tuple(sh["grid"]))
    vec = jnp.ones((1, 1) + tuple(sh["vec"]))
    counts = c.init_counts((1, 1))
    bonus = []
    for first in (True, False, False, True, False):
        counts, b = c.step(counts, grid, vec, jnp.asarray([[first]]))
        bonus.append(float(b[0, 0]))
    want = [BETA / np.sqrt(n) for n in (1, 2, 3, 1, 2)]
    np.testing.assert_allclose(bonus, want, rtol=1e-6)


def test_bonus_never_enters_the_declared_signal_or_evaluation():
    seeds = list(range(300, 304))
    ps = [gen.generate(CFG, s) for s in seeds]
    pool = WorldPool(CFG, seeds, ps, [gen.initial_state(CFG, p, s) for p, s in zip(ps, seeds)],
                     [{"seed_requested": s, "seed_used": s, "tries": 1, "rejections": []} for s in seeds])
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="team_intake", pool=pool, order="sequential", horizon=8).functional()
    hp = PPOHParams(n_steps=6, n_minibatches=1, update_epochs=1, hidden=16, conv_channels=4, vec_hidden=8)
    out = {}
    for cb in (False, True):
        PL = PopLearner(CFG, PopulationSpec("independent"), 0, hp=hp, count_bonus=cb)
        init, train = make_pop_train(fe, PL, n_steps=6, debug=True)
        _, m = train(init(PL.init(), jax.random.PRNGKey(1)), 1)
        out[cb] = {k: np.asarray(v) for k, v in m.items()}
    a, b = out[False], out[True]
    for k in ("reward_mean", "stats/ep_chem_net_sum", "stats/n_world_ep", "stats/n_agent_ep", "_dbg/action"):
        assert np.array_equal(a[k], b[k]), k                          # same rollout; the signal excludes the bonus
    assert "bonus_mean" not in a and float(b["bonus_mean"][0]) > 0
    d = np.asarray(b["_dbg/reward"]) - np.asarray(a["_dbg/reward"])     # the learner's reward = signal + bonus
    assert (d > 0).all() and (d <= BETA + 1e-6).all()


def _evaluator_sources():
    yield (ROOT / "scripts" / "m3_pilot.py").read_text().split("def evaluate_run")[1].split("\ndef ")[0]
    yield (ROOT / "scripts" / "m3_pilot.py").read_text().split("def make_eval")[1].split("\ndef ")[0]
    for f in (ROOT / "src" / "crucible6" / "evalx").rglob("*.py"):
        if f.name == "proc_e12v2.py":
            # E12/v2 (resume acceptance) launches training runs with and without --count-bonus and compares their
            # files byte for byte. It computes no metric of any run's behaviour, so it is not evaluation code; scope
            # change stated to the lead with the E12/v2 commit.
            continue
        yield f.read_text()
    for f in (ROOT / "src" / "crucible6" / "env").glob("*.py"):
        yield f.read_text()


def test_no_evaluation_code_refers_to_the_bonus():
    for src in _evaluator_sources():
        assert "count_bonus" not in src and "SimHashCounter" not in src and "bonus_mean" not in src


def test_acting_does_not_depend_on_the_bonus():
    """Evaluation rebuilds a run's learner with its declared options (scripts/m3_pilot.learner_from_meta) so that the
    checkpoint header matches. With the bonus declared or not, the same parameters give the same actions, log-probs
    and values: acting never reads the counter."""
    hp = PPOHParams(n_steps=6, n_minibatches=1, update_epochs=1, hidden=16, conv_channels=4, vec_hidden=8)
    PLs = {cb: PopLearner(CFG, PopulationSpec("independent"), 0, hp=hp, count_bonus=cb) for cb in (False, True)}
    B, A = 3, CFG.n_agents
    ls = PLs[False].init(B)
    assert all(jax.tree_util.tree_all(jax.tree_util.tree_map(lambda x, y: bool(jnp.array_equal(x, y)),
                                                             ga["params"], gb["params"]))
               for ga, gb in zip(ls["groups"], PLs[True].init(B)["groups"]))
    rng = np.random.default_rng(0)
    sh = schema.obs_shapes(CFG)
    obs = {"grid": jnp.asarray(rng.random((B, A) + tuple(sh["grid"])), jnp.float32),
           "vec": jnp.asarray(rng.random((B, A) + tuple(sh["vec"])), jnp.float32)}
    first = jnp.ones((B, A), bool)
    outs = {}
    for cb, PL in PLs.items():
        act, values = make_pop_act(PL, B)
        a, u, lp, v, _ = jax.jit(act)(ls["groups"], ls["hidden"], obs, first, jax.random.PRNGKey(5))
        outs[cb] = [np.asarray(x) for x in (a, u, lp, v, values(ls["groups"], ls["hidden"], obs, first))]
    for x, y in zip(outs[False], outs[True]):
        assert np.array_equal(x, y)
