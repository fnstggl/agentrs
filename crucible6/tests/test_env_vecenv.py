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


def _cycle_pool():
    """Hand-built world: r0 A -> B releases 20, r1 B -> A absorbs 20 (its reverse); agent 0 carries one A."""
    from crucible6.env.handbuilt import blank_params, blank_state
    p = blank_params(CFG, n_reactions=2, n_sources=0)
    p["species_comp"][:, 0] = 1
    p["species_mu"][:] = 10
    p["species_mu"][0], p["species_mu"][1] = 50, 30
    p["rx_reactants"][0, 0] = p["rx_products"][0, 1] = 1
    p["rx_reactants"][1, 1] = p["rx_products"][1, 0] = 1
    p["rx_delta_e"][:] = (20, -20)
    p["rx_activation"][:] = 10**6
    p["seed"] = np.uint32(5)
    s = blank_state(CFG)
    s["agent_pos"][:] = [(2, 2), (5, 5), (8, 8)]
    s["agent_carry"][0, 0] = 1
    return WorldPool(CFG, [1], [p], [s], [{"seed_requested": 1, "seed_used": 1, "tries": 1, "rejections": []}])


@pytest.mark.parametrize("backend", ["jax", "ref"])
def test_net_chemical_energy_is_not_gameable_by_reaction_cycles(backend):
    """Review R-L1-1: REACT alternates A->B (+20) and B->A (-20); the gross positive-energy flow grows by 18 every
    second tick while the net chemical energy of the cycle is 0."""
    E = VecEnv(CFG, backend, n_worlds=1, mode="viability", pool=_cycle_pool(), order="sequential", horizon=10)
    E.reset(None)
    react = schema.a_react(CFG)
    for t in range(10):
        _, _, _, info = E.step(np.array([[react, 0, 0]], np.int32))
    assert info["ep_done"][0, 0] and info["ep_react_ok"][0, 0] == 10
    assert info["ep_chem_net"][0, 0] == 0.0                    # 5 x (+20) + 5 x (-20)
    assert info["ep_energy_in"][0, 0] == 5 * (20 - 2)          # the gross metric counts only the forward halves
    assert info["ep_energy_net"][0, 0] == -20                  # upkeep + REACT costs: 10 x (1 + 1)
    assert info["ep_chem_net"][0, 1] == 0.0 and info["ep_react_ok"][0, 1] == 0


@pytest.mark.parametrize("backend", ["jax", "ref"])
def test_observation_shows_carried_species_and_reaction_consequence(backend):
    """The learner can perceive what it grasped (carry_k) and, one step after REACT, the energy change (denergy),
    the success flag and the new carry composition."""
    pool = _cycle_pool()
    pool.states[0]["agent_carry"][:] = 0
    pool.states[0]["agent_dir"][0] = 1                              # facing east, towards (2, 3)
    pool.states[0]["cell_matter"][2, 3, 0] = 5                      # species A in the front cell
    E = VecEnv(CFG, backend, n_worlds=1, mode="viability", pool=pool, order="sequential", horizon=10)
    VEC = {n: i for i, n in enumerate(schema.obs_vec_fields(CFG))}
    GRID = {n: i for i, n in enumerate(schema.obs_grid_channels(CFG))}
    obs = E.reset(None)
    c = CFG.view // 2
    assert obs["grid"][0, 0, c - 1, c, GRID["matter_0"]] > 0          # the deposit is visible ahead
    obs, r, _, _ = E.step(np.array([[schema.a_grasp(CFG, 0), 0, 0]], np.int32))
    v = obs["vec"][0, 0]
    assert v[VEC["carry_0"]] == pytest.approx(1 / CFG.carry_cap) and v[VEC["last_ok"]] == 1
    assert v[VEC[f"last_action_{schema.a_grasp(CFG, 0)}"]] == 1
    assert obs["grid"][0, 0, c - 1, c, GRID["matter_0"]] == pytest.approx(np.log2(1 + 4) / 8)
    obs, r, _, _ = E.step(np.array([[schema.a_react(CFG), 0, 0]], np.int32))
    v = obs["vec"][0, 0]
    assert v[VEC["denergy"]] == pytest.approx((20 - 2) / 32)          # +20 from A -> B, minus upkeep and REACT cost
    assert v[VEC["carry_0"]] == 0 and v[VEC["carry_1"]] == pytest.approx(1 / CFG.carry_cap)
    assert v[VEC["last_ok"]] == 1 and r[0, 0] == pytest.approx(18 / 16)


def test_intake_signal_nets_zero_on_reaction_cycles():
    E = VecEnv(CFG, "jax", n_worlds=1, mode="intake", pool=_cycle_pool(), order="sequential", horizon=10)
    E.reset(None)
    react = schema.a_react(CFG)
    rs = []
    for t in range(10):
        _, r, _, info = E.step(np.array([[react, 0, 0]], np.int32))
        rs.append(float(r[0, 0]))
    assert rs[0] == pytest.approx(20 / 16) and rs[1] == pytest.approx(-20 / 16)
    assert sum(rs) == 0.0 and info["ep_return"][0, 0] == 0.0 and info["ep_chem_net"][0, 0] == 0.0


@pytest.mark.parametrize("backend", ["ref", "jax"])
def test_intake_equals_l1a2_attribution_bit_for_bit(backend):
    """The training signal `intake` and the L1-A2 metric's per-tick term agree exactly on adversarial transitions
    (energies near the cap -> spill, endothermic and catalysed reactions, carried reactants, deaths)."""
    from crucible6 import ref
    from crucible6.env.signals import intake_energy
    from crucible6.evalx import l1a2
    from crucible6.jaxb.worlds import stress_actions, stress_world
    cfg = WorldConfig(height=12, width=12, n_agents=6, n_sources=3)
    if backend == "jax":
        import jax.numpy as jnp
        from crucible6 import jaxb
    react = schema.a_react(cfg)
    n_ok = n_spill = 0
    for seed in range(6):
        params, st = stress_world(cfg, seed)
        g = np.random.default_rng(seed)
        acts = stress_actions(cfg, g, 30)
        acts[g.random(acts.shape) < 0.5] = react                     # many REACTs
        pb = {k: np.asarray(v)[None] for k, v in params.items()}
        if backend == "jax":
            pj = jaxb.to_jax(cfg, params)
        for t in range(30):
            a = acts[t]
            att = l1a2.react_attribution(np, cfg, pb, {k: np.asarray(v)[None] for k, v in st.items()}, a[None])
            if backend == "ref":
                st1, _ = ref.step(cfg, params, st, a)
                got = intake_energy(np, cfg, st, st1)
            else:
                st1 = {k: np.asarray(v) for k, v in jaxb.step(cfg, pj, jaxb.to_jax(cfg, st), jnp.asarray(a))[0].items()}
                got = np.asarray(intake_energy(jnp, cfg, {k: jnp.asarray(v) for k, v in st.items()},
                                               {k: jnp.asarray(v) for k, v in st1.items()}))
            np.testing.assert_array_equal(got, att["credited"][0].astype(np.int32), err_msg=f"seed {seed} t {t}")
            n_ok += int(att["ok"].sum())
            n_spill += int((att["spill"] > 0).sum())
            st = st1
    assert n_ok > 50 and n_spill > 0                                 # the fuzz exercised reactions and cap spills
