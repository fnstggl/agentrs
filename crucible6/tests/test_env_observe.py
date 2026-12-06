"""Observation tests (INTERFACE_CONTRACTS 5): shapes, values on hand-built states, rotation, privacy, backends."""
import numpy as np
import pytest

from crucible6 import schema
from crucible6.config import WorldConfig
from crucible6.env import cell_solid, observe, public_params
from crucible6.env.handbuilt import blank_params, blank_state

CFG = WorldConfig(height=12, width=12, n_agents=3, view=5)
C = CFG.view // 2
GRID = {n: i for i, n in enumerate(schema.obs_grid_channels(CFG))}
VEC = {n: i for i, n in enumerate(schema.obs_vec_fields(CFG))}


def _random_state(cfg, seed, square=False):
    r = np.random.default_rng(seed)
    st = blank_state(cfg)
    st["cell_terrain"][:] = r.integers(0, schema.N_TERRAIN, size=st["cell_terrain"].shape)
    st["cell_matter"][:] = r.integers(0, 30, size=st["cell_matter"].shape) * (r.random(st["cell_matter"].shape) < .3)
    st["cell_heat"][:] = r.integers(0, 5000, size=st["cell_heat"].shape)
    cells = r.choice(cfg.height * cfg.width, size=cfg.n_agents, replace=False)
    st["agent_pos"][:] = np.stack([cells // cfg.width, cells % cfg.width], -1)
    st["agent_dir"][:] = r.integers(0, 4, cfg.n_agents)
    st["agent_alive"][:] = r.random(cfg.n_agents) < .8
    st["agent_energy"][:] = r.integers(0, 2000, cfg.n_agents)
    st["agent_carry"][:] = r.integers(0, 4, st["agent_carry"].shape)
    st["agent_signal"][:] = r.integers(0, cfg.n_symbols + 1, cfg.n_agents)
    st["agent_last_action"][:] = r.integers(0, cfg.n_actions, cfg.n_agents)
    st["agent_last_ok"][:] = r.integers(0, 2, cfg.n_agents)
    st["agent_last_denergy"][:] = r.integers(-60, 60, cfg.n_agents)
    return st


def _random_params(cfg, seed):
    r = np.random.default_rng(seed)
    p = blank_params(cfg)
    for k, v in p.items():
        if k == "seed":
            p[k] = np.uint32(r.integers(0, 2**32))
        elif k == "species_mass":
            p[k][:] = r.integers(1, 40, v.shape)
        else:
            p[k] = r.integers(-5, 50, v.shape).astype(v.dtype)
    return p


def test_shapes_and_dtypes():
    obs = observe(np, CFG, {}, blank_state(CFG))
    shp = schema.obs_shapes(CFG)
    assert obs["grid"].shape == (CFG.n_agents,) + shp["grid"] and obs["grid"].dtype == np.float32
    assert obs["vec"].shape == (CFG.n_agents,) + shp["vec"] and obs["vec"].dtype == np.float32


def test_values_on_hand_built_state():
    st = blank_state(CFG)
    st["agent_pos"][:] = [(5, 5), (4, 5), (9, 9)]       # agent 1 directly ahead of agent 0
    st["agent_dir"][:] = [0, 2, 0]                     # agent 0 faces north
    st["cell_matter"][3, 5, 2] = 3                     # two cells ahead of agent 0
    st["cell_terrain"][5, 4] = schema.TERRAIN_ROCK     # left of agent 0
    st["cell_terrain"][5, 6] = schema.TERRAIN_SOIL     # right of agent 0
    st["cell_heat"][5, 5] = 15
    st["agent_signal"][:] = [1, 3, 2]                  # agent 0 emitted symbol 0, agent 1 symbol 2
    st["agent_energy"][0] = 500
    st["agent_last_denergy"][0] = -100                 # clipped to -1
    st["agent_carry"][0, 1] = 6
    st["agent_last_action"][0] = schema.a_react(CFG)
    st["agent_last_ok"][0] = 0
    g, v = (a[0] for a in observe(np, CFG, {}, st).values())
    assert g[C - 2, C, GRID["matter_2"]] == pytest.approx(np.log2(4) / 8)
    assert g[C - 2, C, GRID["matter_1"]] == 0
    assert g[C, C - 1, GRID["terrain_1"]] == 1 and g[C, C - 1, GRID["blocked"]] == 1
    assert g[C, C + 1, GRID["terrain_2"]] == 1 and g[C, C + 1, GRID["blocked"]] == 0
    assert g[C, C, GRID["terrain_0"]] == 1
    assert g[C, C, GRID["heat"]] == pytest.approx(0.25)
    assert g[C - 1, C, GRID["agent"]] == 1 and g[C, C, GRID["agent"]] == 0 and g[..., GRID["agent"]].sum() == 1
    assert g[C - 1, C, GRID["signal_2"]] == 1 and g[C, C, GRID["signal_0"]] == 1
    assert g[..., GRID["signal_0"]:].sum() == 2
    assert g[..., GRID["out_of_bounds"]].sum() == 0
    # one-hot terrain sums to 1 in bounds
    assert np.all(g[..., :schema.N_TERRAIN].sum(-1) == 1)
    assert v[VEC["energy"]] == pytest.approx(0.5) and v[VEC["denergy"]] == -1
    assert v[VEC["last_ok"]] == 0 and v[VEC["heat_here"]] == pytest.approx(0.25)
    assert v[VEC["carry_total"]] == pytest.approx(6 / CFG.carry_cap) and v[VEC["carry_1"]] == pytest.approx(.25)
    la = v[VEC["last_action_0"]:]
    assert la.sum() == 1 and la[schema.a_react(CFG)] == 1


def test_dead_agents_invisible_and_out_of_bounds():
    st = blank_state(CFG)
    st["agent_pos"][:] = [(0, 0), (1, 0), (0, 1)]
    st["agent_dir"][:] = [0, 0, 0]
    st["agent_alive"][:] = [1, 0, 1]                   # agent 1 (behind agent 0) is dead
    st["agent_signal"][1] = 1
    g = observe(np, CFG, {}, st)["grid"][0]
    oob = g[..., GRID["out_of_bounds"]]
    assert np.all(oob[:C] == 1) and np.all(oob[:, :C] == 1)       # ahead (north) and left (west) are outside
    assert np.all(g[oob == 1][:, :GRID["out_of_bounds"]] == 0)    # nothing else is reported out of bounds
    assert np.all(g[oob == 1][:, GRID["out_of_bounds"] + 1:] == 0)
    assert g[C + 1, C, GRID["agent"]] == 0 and g[C + 1, C, GRID["signal_0"]] == 0  # dead agent: no agent, no signal
    assert g[C, C + 1, GRID["agent"]] == 1                                           # alive agent 2 to the right


@pytest.mark.parametrize("d", range(4))
def test_rotation_ahead_is_up_right_is_right(d):
    st = blank_state(CFG)
    st["agent_pos"][:] = [(6, 6), (0, 0), (0, 11)]
    st["agent_dir"][0] = d
    dy, dx = schema.DIRS[d]
    ry, rx = schema.DIRS[(d + 1) % 4]
    st["cell_matter"][6 + 2 * dy, 6 + 2 * dx, 0] = 1     # two ahead
    st["cell_matter"][6 + ry, 6 + rx, 1] = 1             # one to the right
    st["cell_matter"][6 - dy, 6 - dx, 2] = 1             # one behind
    g = observe(np, CFG, {}, st)["grid"][0]
    for k, (i, j) in enumerate([(C - 2, C), (C, C + 1), (C + 1, C)]):
        ch = g[..., GRID[f"matter_{k}"]]
        assert ch[i, j] > 0 and np.count_nonzero(ch) == 1


def test_observation_is_equivariant_to_world_rotation():
    cfg = WorldConfig(height=11, width=11, n_agents=4, view=7)
    n = cfg.height
    for seed in range(5):
        st = _random_state(cfg, seed)
        rot = dict(st)
        for k in ("cell_terrain", "cell_matter", "cell_heat"):
            rot[k] = np.ascontiguousarray(np.rot90(st[k], 1, axes=(0, 1)))   # counter-clockwise
        y, x = st["agent_pos"][:, 0], st["agent_pos"][:, 1]
        rot["agent_pos"] = np.stack([n - 1 - x, y], -1).astype(np.int32)
        rot["agent_dir"] = ((st["agent_dir"] + 3) % 4).astype(np.int32)    # north becomes west
        a, b = observe(np, cfg, {}, st), observe(np, cfg, {}, rot)
        np.testing.assert_array_equal(a["grid"], b["grid"])
        np.testing.assert_array_equal(a["vec"], b["vec"])


def test_hidden_params_never_needed_and_never_read():
    params = _random_params(CFG, 0)
    pub = public_params(params)
    assert not set(schema.HIDDEN_PARAMS) & set(pub)
    with pytest.raises(ValueError):
        observe(np, CFG, params, blank_state(CFG))
    for seed in range(3):
        st = _random_state(CFG, seed)
        solid = cell_solid(np, CFG, params, st)      # world side, full params
        ref = observe(np, CFG, pub, st, solid=solid)
        # change every hidden param, and the maps observe must not read (sun, sources): output is unchanged
        other = _random_params(CFG, 100 + seed)
        pub2 = public_params(other)
        assert any(not np.array_equal(pub[k], pub2[k]) for k in ("sun", "src_species", "src_y", "src_x"))
        out = observe(np, CFG, pub2, st, solid=solid)
        for k in ref:
            np.testing.assert_array_equal(ref[k], out[k])
        np.testing.assert_array_equal(ref["grid"], observe(np, CFG, {}, st, solid=solid)["grid"])


def test_blocked_uses_world_side_solidity():
    params = blank_params(CFG)
    params["species_mass"][:] = 10
    st = blank_state(CFG)
    st["agent_pos"][:] = [(6, 6), (0, 0), (0, 11)]
    st["agent_dir"][0] = 0
    st["cell_matter"][5, 6, 0] = CFG.solid_mass // 10          # mass exactly solid_mass -> solid
    st["cell_matter"][6, 7, 0] = CFG.solid_mass // 10 - 1      # just below -> not solid
    solid = cell_solid(np, CFG, params, st)
    assert solid[5, 6] and not solid[6, 7]
    g = observe(np, CFG, public_params(params), st, solid=solid)["grid"][0]
    assert g[C - 1, C, GRID["blocked"]] == 1 and g[C, C + 1, GRID["blocked"]] == 0


def test_numpy_and_jax_agree_and_vmap():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    cfg = WorldConfig(height=10, width=14, n_agents=4, view=7)
    params = _random_params(cfg, 1)
    states = [_random_state(cfg, s) for s in range(4)]
    solids = [cell_solid(np, cfg, params, s) for s in states]
    batched = {k: jnp.stack([jnp.asarray(s[k]) for s in states]) for k in states[0]}
    sol_b = jnp.stack([jnp.asarray(s) for s in solids])
    fn = jax.jit(jax.vmap(lambda st, so: observe(jnp, cfg, {}, st, solid=so)))
    out = fn(batched, sol_b)
    for i, st in enumerate(states):
        ref = observe(np, cfg, {}, st, solid=solids[i])
        for k in ref:
            np.testing.assert_allclose(np.asarray(out[k][i]), ref[k], rtol=1e-6, atol=1e-6)
    js = jax.vmap(lambda st: cell_solid(jnp, cfg, {k: jnp.asarray(v) for k, v in params.items()}, st))(batched)
    np.testing.assert_array_equal(np.asarray(js), np.stack(solids))
