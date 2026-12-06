"""VecEnv v3 on the reference backend (contract v3 6): shapes and the factorised action/utterance input, respawn
episodes, team_intake, and the intake signal's v3 exactness (utterance cost and received gifts are not chemistry)."""
import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.config import M2Config, M3Config, SensorProfile, WorldConfig
from crucible6.env import VecEnv
from crucible6.env.handbuilt import blank_params, blank_state
from crucible6.env.observe import shapes
from crucible6.env.pool import WorldPool
from crucible6.env.signals import intake_energy, signal
from crucible6.ref import step3


def _pool(cfg, seeds):
    ps, ss = [], []
    for sd in seeds:
        p = gen.generate(cfg, sd)
        ps.append(p)
        ss.append(gen.initial_state(cfg, p, sd))
    return WorldPool(cfg, list(seeds), ps, ss, [{"seed_requested": s, "seed_used": s, "tries": 1, "rejections": []}
                                               for s in seeds])


def _react_world(cfg, energies, carry_a, teams=None):
    """A -> B releases 20 (r0); agents on a row, carrying `carry_a` units of A each."""
    p = blank_params(cfg, n_reactions=1, n_sources=0)
    p["profile_species_mask"][:] = 1
    p["agent_profile"][:] = 0
    p["species_comp"][:, 0] = 1
    p["species_mu"][:] = 10
    p["species_mu"][0], p["species_mu"][1] = 50, 30
    p["rx_reactants"][0, 0] = p["rx_products"][0, 1] = 1
    p["rx_delta_e"][0] = 20
    p["rx_activation"][0] = 10 ** 6
    p["seed"] = np.uint32(9)
    s = blank_state(cfg)
    s["agent_pos"][:] = [(5, 2 + 2 * i) for i in range(cfg.n_agents)]
    s["agent_dir"][:] = 1                                   # facing east: agent i faces cell (5, 3 + 2 i)
    s["agent_energy"][:] = energies
    s["agent_carry"][:, 0] = carry_a
    return WorldPool(cfg, [1], [p], [s], [{"seed_requested": 1, "seed_used": 1, "tries": 1, "rejections": []}])


def test_shapes_and_factorised_inputs():
    cfg = WorldConfig(height=12, width=12, n_agents=4, m3=M3Config(bandwidth=3))
    E = VecEnv(cfg, "ref", n_worlds=2, mode="intake", pool=_pool(cfg, [3, 4]), horizon=8)
    assert E.utter_bandwidth == 3 and E.n_symbols == cfg.n_symbols and E.n_actions == schema.n_actions(cfg)
    obs = E.reset(None)
    sh = shapes(cfg)
    assert obs["grid"].shape == (2, 4) + sh["grid"] and obs["vec"].shape == (2, 4) + sh["vec"]
    g = np.random.default_rng(0)
    obs, r, done, info = E.step(g.integers(0, E.n_actions, (2, 4)), g.integers(0, 5, (2, 4, 3)))
    assert r.shape == (2, 4) and done.shape == (2, 4) and info["born"].shape == (2, 4)
    assert info["heard_count"].shape == (2, 4)
    with pytest.raises(ValueError):
        E.step(np.zeros((2, 4), np.int32), np.zeros((2, 4, 2), np.int32))          # wrong bandwidth
    cfg_e = WorldConfig(height=12, width=12, n_agents=4, m3=M3Config.emit_control())
    Ee = VecEnv(cfg_e, "ref", n_worlds=1, mode="intake", pool=_pool(cfg_e, [5]), horizon=8)
    assert Ee.utter_bandwidth == 0
    Ee.reset(None)
    obs, r, done, info = Ee.step(np.zeros((1, 4), np.int32))                         # emit mode: no utterance
    assert obs["vec"].shape == (1, 4) + shapes(cfg_e)["vec"]
    with pytest.raises(ValueError):                                                  # controls: ref backend only
        VecEnv(cfg, "jax", n_worlds=1, mode="intake", pool=_pool(cfg, [3]), deliver_filter=lambda b, s: s)
    with pytest.raises(NotImplementedError):                                         # jaxb: v3 on a v2 base only
        VecEnv(cfg, "jax", n_worlds=1, mode="intake", pool=_pool(cfg, [3]))
    with pytest.raises(ValueError):
        Ee.step(np.zeros((1, 4), np.int32), np.ones((1, 4, 1), np.int32))           # emit mode: no utterance input
    with pytest.raises(ValueError):
        E.step(np.zeros((2, 4), np.int32), np.full((2, 4, 3), cfg.n_symbols + 1))      # symbol out of range


def test_respawn_episodes_and_world_continuation():
    cfg = WorldConfig(height=12, width=12, n_agents=3, m3=M3Config(respawn=True, respawn_delay=2, respawn_energy=50))
    pool = _react_world(cfg, [3, 300, 300], 0)
    E = VecEnv(cfg, "ref", n_worlds=1, mode="survival", pool=pool, order="sequential", horizon=12)
    E.reset(None)
    hist = [E.step(np.zeros((1, 3), np.int32), np.zeros((1, 3, 2), np.int32)) for _ in range(12)]
    done = np.stack([h[2][0] for h in hist])
    valid = np.stack([h[3]["valid"][0] for h in hist])
    born = np.stack([h[3]["born"][0] for h in hist])
    ep_done = np.stack([h[3]["ep_done"][0] for h in hist])
    t_death = int(np.flatnonzero(ep_done[:, 0])[0])
    assert t_death == 2                                   # energy 3, upkeep 1 per tick
    t_born = int(np.flatnonzero(born[:, 0])[0])
    assert t_born > t_death and done[t_born, 0] and not valid[t_born, 0]
    assert valid[t_born + 1, 0]                           # the newborn acts from the next step, with first = True
    assert hist[t_death][3]["ep_len"][0, 0] == 3 and hist[t_death][3]["ep_energy_net"][0, 0] == -3
    later = [t for t in range(t_born + 1, 12) if ep_done[t, 0]]
    assert later == [11]                                  # the newborn's episode ends at the horizon
    assert hist[11][3]["ep_len"][0, 0] == 11 - t_born     # fresh accumulators from the birth tick
    assert hist[11][3]["ep_energy_net"][0, 0] == -(11 - t_born)       # start energy = respawn energy
    assert not any(h[3]["world_done"][0] for h in hist[:11]) and hist[11][3]["world_done"][0]
    # every agent dies: with respawn the world does NOT reset (the slots are born again), without respawn it does
    for respawn, expect_reset in ((True, False), (False, True)):
        c2 = WorldConfig(height=12, width=12, n_agents=3, m3=M3Config(respawn=respawn, respawn_delay=2))
        E2 = VecEnv(c2, "ref", n_worlds=1, mode="survival", pool=_react_world(c2, [3, 3, 3], 0), order="sequential",
                    horizon=12)
        E2.reset(None)
        h2 = [E2.step(np.zeros((1, 3), np.int32), np.zeros((1, 3, 2), np.int32)) for _ in range(6)]
        assert bool(h2[2][3]["world_done"][0]) == expect_reset
        assert any(h[3]["born"][0].any() for h in h2) == respawn


def test_team_intake_and_intake_exactness_in_v3():
    cfg = WorldConfig(height=12, width=12, n_agents=3,
                      m3=M3Config(bandwidth=2, utter_cost=2, teams=(0, 0, 1), comm_range=-1))
    pool = _react_world(cfg, [300, 300, 300], 2)
    react = schema.a_react(cfg)
    for mode, expect in (("intake", [20 / 16, 0.0, 0.0]), ("team_intake", [10 / 16, 10 / 16, 0.0])):
        E = VecEnv(cfg, "ref", n_worlds=1, mode=mode, pool=pool, order="sequential", horizon=5)
        E.reset(None)
        # agent 0 reacts AND utters two symbols (cost 4) in the same tick; agent 1 waits
        _, r, _, info = E.step(np.array([[react, 0, 0]]), np.array([[[1, 2], [0, 0], [0, 0]]]))
        np.testing.assert_allclose(r[0], expect)
        assert info["chem_step"][0, 0] == 20.0
    # a REACT in the same tick as a received gift: agent 1 faces agent 2's cell? place 1 directly west of 2
    p, s = pool.params[0], {k: np.array(v, copy=True) for k, v in pool.states[0].items()}
    s["agent_pos"][1] = (5, 5)
    s["agent_pos"][2] = (5, 6)                             # agent 1 (facing east) faces agent 2
    acts = np.array([0, schema.a_transfer_e(cfg), react], np.int32)
    s1, _ = step3.step_v3(cfg, p, s, acts, np.zeros((3, 2), np.int32))
    assert s1["agent_recv_energy"][2] == cfg.m3.transfer_energy and s1["agent_last_ok"][2] == 1
    assert intake_energy(np, cfg, s, s1)[2] == 20          # the gift is not chemistry
    assert signal(np, cfg, "intake", s, s1)[2] == pytest.approx(20 / 16)


def test_intake_world_identity_on_played_v3_states():
    """Per tick and world, sum over agents of intake == sum over reactions of rx_agent_count * rx_delta_e (no agent
    near the energy cap, so no spill), with random REACTs, gifts and utterances."""
    cfg = WorldConfig(height=10, width=10, n_agents=8, deposit_fraction=0.4, m3=M3Config(bandwidth=2))
    g = np.random.default_rng(2)
    n_react = 0
    for seed in (31, 32, 33):
        p = gen.generate(cfg, seed)
        s = gen.initial_state(cfg, p, seed)
        s["agent_carry"][:] = 2
        for t in range(60):
            acts = g.integers(0, schema.n_actions(cfg), cfg.n_agents).astype(np.int32)
            pick = g.random(cfg.n_agents)
            acts[pick < 0.3] = schema.a_react(cfg)
            acts[(pick >= 0.3) & (pick < 0.45)] = schema.a_transfer_e(cfg)
            utter = (g.integers(1, cfg.n_symbols + 1, (cfg.n_agents, 2)) * (g.random((cfg.n_agents, 2)) < .5)).astype(np.int32)
            s1, ev = step3.step_v3(cfg, p, s, acts, utter)
            if (s1["agent_energy"] < cfg.agent_energy_cap - 200).all():
                assert intake_energy(np, cfg, s, s1).sum() == int(ev["rx_agent_count"] @ p["rx_delta_e"])
                n_react += int(ev["rx_agent_count"].sum())
            s = s1
    assert n_react > 20


# ------------------------------------------------------------------ jax backend == reference backend
_SP = SensorProfile
JAX_CASES = {
    "parallel_profiles_respawn": (WorldConfig(height=12, width=12, n_agents=6, m2=M2Config(), m3=M3Config(
        bandwidth=2, comm_range=4, respawn=True, respawn_delay=2, respawn_energy=40,
        profiles=(_SP(), _SP(radius=1, assay=True, compass=True), _SP(species_visible="draw")),
        agent_profile=(0, 1, 2, 0, 1, 2), profile_species_frac=0.5)), "intake"),
    "parallel_team_unlimited": (WorldConfig(height=12, width=12, n_agents=6, m2=M2Config(), m3=M3Config(
        bandwidth=3, comm_range=-1, teams=(0, 0, 0, 1, 1, 1))), "team_intake"),
    "emit_control": (WorldConfig(height=12, width=12, n_agents=6, m2=M2Config(),
                                 m3=M3Config.emit_control(comm_range=4)),
                     "survival"),
}


def _actions(cfg, g, B):
    A = cfg.n_agents
    acts = g.integers(0, schema.n_actions(cfg), (B, A)).astype(np.int32)
    u = g.random((B, A))
    acts[u < 0.25] = schema.a_react(cfg)
    acts[(u >= 0.25) & (u < 0.35)] = schema.a_transfer_e(cfg)
    acts[(u >= 0.35) & (u < 0.6)] = schema.A_MOVE
    Bw = schema.utter_bandwidth(cfg)
    if Bw == 0:
        acts[(u >= 0.6) & (u < 0.8)] = schema.a_emit(cfg, 0) + g.integers(0, cfg.n_symbols, ((u >= 0.6) & (u < 0.8)).sum())
        return acts, None
    utter = (g.integers(1, cfg.n_symbols + 1, (B, A, Bw)) * (g.random((B, A, Bw)) < .5)).astype(np.int32)
    return acts, utter


@pytest.mark.parametrize("name", list(JAX_CASES))
def test_jax_backend_equals_reference_backend(name):
    """Same pool, order and actions: observations (same support, |diff| <= 1e-6), rewards, done and every info
    field agree on both backends, through deaths, births and world resets."""
    cfg, mode = JAX_CASES[name]
    pool = _pool(cfg, [41, 42, 43])
    for s in pool.states:                                   # some agents start weak: deaths (and births) happen
        s["agent_energy"][::2] = np.minimum(s["agent_energy"][::2], 6)
        s["agent_carry"][:] = np.minimum(s["agent_carry"] + 1, cfg.carry_cap)
    Er = VecEnv(cfg, "ref", n_worlds=2, mode=mode, pool=pool, order="sequential", horizon=9)
    Ej = VecEnv(cfg, "jax", n_worlds=2, mode=mode, pool=pool, order="sequential", horizon=9)
    assert Ej.functional().utter_bandwidth == schema.utter_bandwidth(cfg)

    def same_obs(a, b):
        for k in ("grid", "vec"):
            assert a[k].shape == b[k].shape
            assert np.array_equal(a[k] != 0, b[k] != 0) and np.abs(a[k] - b[k]).max() <= 1e-6, k

    same_obs(Er.reset(None), Ej.reset(None))
    g = np.random.default_rng(3)
    n = {"born": 0, "world_done": 0, "heard": 0}
    for t in range(24):
        acts, utter = _actions(cfg, g, 2)
        orr, rr, dr, ir = Er.step(acts, utter)
        oj, rj, dj, ij = Ej.step(acts, utter)
        same_obs(orr, oj)
        np.testing.assert_allclose(rj, rr, rtol=0, atol=1e-6)
        assert np.array_equal(dj, dr), t
        assert set(ij) == set(ir)
        for k in ir:
            np.testing.assert_allclose(np.asarray(ij[k], np.float64), np.asarray(ir[k], np.float64), rtol=0,
                                       atol=1e-5, err_msg=f"{k} at step {t}")
        n["born"] += int(ir["born"].sum())
        n["world_done"] += int(ir["world_done"].sum())
        n["heard"] += int(ir["heard_count"].sum())
    assert n["world_done"] >= 2 and n["heard"] > 0
    if cfg.m3.respawn:
        assert n["born"] > 0
