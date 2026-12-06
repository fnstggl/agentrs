"""VecEnv tests (INTERFACE_CONTRACTS 5 episode API): shapes, termination at death/horizon, resets from the pool,
jax backend == reference backend (obs, rewards, done, info) through deaths and world resets."""
import copy

import jax
import numpy as np
import pytest

from crucible6 import schema
from crucible6.config import WorldConfig
from crucible6.env import VecEnv, cell_solid, observe, public_params
from crucible6.env.pool import WorldPool, assert_disjoint

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [11, 12, 13], workers=3)


def _with_energies(pool, energies):
    """Hand-modified copy of a pool: initial agent energies set per world (to force deaths at known ticks)."""
    p = copy.deepcopy(pool)
    for s, e in zip(p.states, energies):
        s["agent_energy"][:] = e
    return p


def test_pool_is_admitted_deterministic_and_disjoint(pool):
    assert pool.seeds == [11, 12, 13] and len(pool.seeds_used) == 3
    assert all(set(p) >= {n for n, _, _ in schema.param_fields(CFG, p["rx_reactants"].shape[0], 3)} for p in pool.params)
    pp = pool.padded_params()
    assert pp["rx_reactants"].shape == (3, CFG.chemistry.n_reactions, CFG.chemistry.n_species)
    assert_disjoint(pool, [14, 15])
    with pytest.raises(ValueError):
        assert_disjoint(pool, [13, 99])


def test_reset_step_shapes(pool):
    E = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=8)
    obs = E.reset(jax.random.PRNGKey(0))
    shp = schema.obs_shapes(CFG)
    assert obs["grid"].shape == (2, 3) + shp["grid"] and obs["vec"].shape == (2, 3) + shp["vec"]
    obs, r, done, info = E.step(np.zeros((2, 3), np.int32))
    assert obs["grid"].dtype == np.float32 and r.shape == (2, 3) and r.dtype == np.float32
    assert done.shape == (2, 3) and done.dtype == bool
    assert set(info) >= {"valid", "ep_done", "world_done", "ep_return", "ep_len", "ep_energy_net", "ep_energy_in",
                         "ep_react_ok"}
    assert info["world_done"].shape == (2,)
    np.testing.assert_allclose(r, -CFG.basal_cost / 16)          # WAIT: only upkeep, viability = denergy / 16


def test_sequential_slots_start_from_pool_worlds(pool):
    E = VecEnv(CFG, "jax", n_worlds=3, mode="survival", pool=pool, order="sequential")
    obs = E.reset(None)
    for b in range(3):
        p, s = pool.params[b], pool.states[b]
        ref = observe(np, CFG, public_params(p), s, solid=cell_solid(np, CFG, p, s))
        np.testing.assert_allclose(obs["grid"][b], ref["grid"], atol=1e-6)


@pytest.mark.parametrize("backend", ["jax", "ref"])
def test_episode_termination_death_and_horizon(pool, backend):
    p = _with_energies(pool, [[4, 8, 300], [2, 2, 2], [300, 300, 300]])
    E = VecEnv(CFG, backend, n_worlds=2, mode="viability", pool=p, order="sequential", horizon=10)
    E.reset(None)
    wait = np.zeros((2, 3), np.int32)
    hist = [E.step(wait) for _ in range(10)]
    done = np.stack([h[2] for h in hist])
    valid = np.stack([h[3]["valid"] for h in hist])
    wd = np.stack([h[3]["world_done"] for h in hist])
    # world 0: agent 0 dies on step 3 (energy 4, upkeep 1), agent 1 on step 7, agent 2 lives to the horizon (step 9)
    assert list(np.flatnonzero(done[:, 0, 0])) == [3, 9] and list(np.flatnonzero(done[:, 0, 1])) == [7, 9]
    assert list(np.flatnonzero(done[:, 0, 2])) == [9] and list(np.flatnonzero(wd[:, 0])) == [9]
    assert valid[:4, 0, 0].all() and not valid[4:, 0, 0].any()
    info3 = hist[3][3]
    assert info3["ep_done"][0, 0] and info3["ep_len"][0, 0] == 4 and info3["ep_energy_net"][0, 0] == -4
    # contract v1.1 (D6-11 C4): the death tick's energy loss is in agent_last_denergy, so the viability return over
    # the episode equals the net energy change / 16 (the signal sees death)
    assert info3["ep_return"][0, 0] == pytest.approx(-4 / 16)
    assert hist[3][1][0, 0] == pytest.approx(-1 / 16) and hist[4][1][0, 0] == 0      # dead agents get 0 afterwards
    info9 = hist[9][3]
    assert info9["ep_done"][0].tolist() == [False, False, True] and info9["ep_len"][0, 2] == 10
    assert info9["ep_energy_net"][0, 2] == -10
    # world 1: everyone dies on step 1 -> world resets early, then holds pool world 2 (sequential order)
    assert wd[1, 1] and done[1, 1].all() and hist[1][3]["ep_done"][1].all()
    assert list(np.flatnonzero(wd[:, 1])) == [1]                        # world 2 has energy 300: no reset before 10
    obs_after = hist[1][0]
    ps, ss = p.params[2], p.states[2]
    ref = observe(np, CFG, public_params(ps), ss, solid=cell_solid(np, CFG, ps, ss))
    np.testing.assert_allclose(obs_after["grid"][1], ref["grid"], atol=1e-6)
    assert hist[2][3]["valid"][1].all()                                 # fresh episode, accumulators reset


def test_jax_backend_matches_reference_backend(pool):
    p = _with_energies(pool, [[20, 300, 9], [300, 15, 300], [6, 300, 300]])
    kw = dict(n_worlds=2, mode="viability", pool=p, horizon=10, order="shuffle")
    Ej, Er = VecEnv(CFG, "jax", **kw), VecEnv(CFG, "ref", **kw)
    key = jax.random.PRNGKey(3)
    oj, orf = Ej.reset(key), Er.reset(key)
    g = np.random.default_rng(0)
    for t in range(25):
        for k in oj:
            np.testing.assert_allclose(oj[k], orf[k], atol=1e-6, err_msg=f"obs {k} at step {t}")
        a = g.integers(0, CFG.n_actions, (2, 3)).astype(np.int32)
        oj, rj, dj, ij = Ej.step(a)
        orf, rr, dr, ir = Er.step(a)
        np.testing.assert_array_equal(rj, rr)
        np.testing.assert_array_equal(dj, dr)
        for k in ir:
            np.testing.assert_array_equal(np.asarray(ij[k]), np.asarray(ir[k]), err_msg=f"info {k} at step {t}")
