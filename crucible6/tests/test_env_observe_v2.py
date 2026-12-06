"""v2 observation channels (INTERFACE_CONTRACTS_v2 section 5): bonds in the agent's frame, excited / refractory flags,
marks; v1 channels unchanged; hidden v1 and v2 params never needed nor read; numpy == jax."""
import dataclasses

import numpy as np
import pytest

from crucible6 import gen, ref, schema
from crucible6.config import M2Config, WorldConfig
from crucible6.env import cell_solid, observe, public_params
from crucible6.env.handbuilt import blank_params, blank_state

CFG = WorldConfig(height=12, width=12, n_agents=3, view=5, m2=M2Config())
C = CFG.view // 2
GRID = {n: i for i, n in enumerate(schema.obs_grid_channels(CFG))}
V1 = dataclasses.replace(CFG, m2=None)
N_V1 = len(schema.obs_grid_channels(V1))


def _set_bond(st, a, b, s):
    (ay, ax), (by, bx) = sorted([a, b])
    st["cell_bond"][ay, ax, 0 if ay == by else 1] = s


def _random_state(cfg, seed):
    r = np.random.default_rng(seed)
    st = blank_state(cfg)
    st["cell_terrain"][:] = r.integers(0, schema.N_TERRAIN, size=st["cell_terrain"].shape)
    st["cell_matter"][:] = r.integers(0, 9, size=st["cell_matter"].shape) * (r.random(st["cell_matter"].shape) < .4)
    st["cell_heat"][:] = r.integers(0, 3000, size=st["cell_heat"].shape)
    cells = r.choice(cfg.height * cfg.width, size=cfg.n_agents, replace=False)
    st["agent_pos"][:] = np.stack([cells // cfg.width, cells % cfg.width], -1)
    st["agent_dir"][:] = r.integers(0, 4, cfg.n_agents)
    st["agent_signal"][:] = r.integers(0, cfg.n_symbols + 1, cfg.n_agents)
    st["agent_last_action"][:] = r.integers(0, schema.n_actions(cfg), cfg.n_agents)
    bond = r.integers(0, cfg.m2.bond_max + 1, size=st["cell_bond"].shape) * (r.random(st["cell_bond"].shape) < .3)
    bond[:, -1, 0] = 0
    bond[-1, :, 1] = 0
    st["cell_bond"][:] = bond
    st["cell_excite"][:] = r.integers(-2, 2, size=st["cell_excite"].shape)
    st["cell_mark"][:] = r.integers(0, cfg.m2.n_marks + 1, size=st["cell_mark"].shape) * (r.random((cfg.height, cfg.width)) < .3)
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
            p[k] = np.asarray(r.integers(-5, 50, v.shape)).astype(v.dtype)
    return p


def test_channels_appended_after_v1():
    names = schema.obs_grid_channels(CFG)
    assert names[:N_V1] == schema.obs_grid_channels(V1)
    assert names[N_V1:] == ["bond_fwd", "bond_right", "excited", "refractory"] + [f"mark_{v}" for v in range(1, 5)]
    obs = observe(np, CFG, {}, blank_state(CFG))
    shp = schema.obs_shapes(CFG)
    assert obs["grid"].shape == (CFG.n_agents,) + shp["grid"] and obs["vec"].shape == (CFG.n_agents,) + shp["vec"]
    assert shp["vec"][0] == schema.obs_shapes(V1)["vec"][0] + 10 + CFG.m2.n_marks       # last_action one-hot grows


def test_v1_channels_of_a_v2_world_equal_the_v1_observation():
    for seed in range(4):
        st = _random_state(CFG, seed)
        st1 = {k: st[k] for k, _, _ in schema.state_fields(V1)}
        st1["agent_last_action"] = np.minimum(st1["agent_last_action"], schema.n_actions(V1) - 1).astype(np.int32)
        st = dict(st, agent_last_action=st1["agent_last_action"])
        a, b = observe(np, CFG, {}, st), observe(np, V1, {}, st1)
        np.testing.assert_array_equal(a["grid"][..., :N_V1], b["grid"])


@pytest.mark.parametrize("d", range(4))
def test_bond_channels_follow_the_agent_frame(d):
    st = blank_state(CFG)
    st["agent_pos"][:] = [(6, 6), (0, 0), (0, 11)]
    st["agent_dir"][0] = d
    dy, dx = schema.DIRS[d]
    ry, rx = schema.DIRS[(d + 1) % 4]
    f = (6 + dy, 6 + dx)                                         # window cell (C-1, C)
    _set_bond(st, f, (f[0] + dy, f[1] + dx), 4)                  # f -- the cell ahead of f
    _set_bond(st, f, (f[0] + ry, f[1] + rx), 2)                  # f -- the cell right of f
    _set_bond(st, (6, 6), (6 - ry, 6 - rx), 1)                   # own cell -- cell to its left
    g = observe(np, CFG, {}, st)["grid"][0]
    assert g[C - 1, C, GRID["bond_fwd"]] == 1.0 and g[C - 1, C, GRID["bond_right"]] == 0.5
    assert g[C - 2, C, GRID["bond_fwd"]] == 0.0                  # the bond belongs to the edge, seen from f
    assert g[C, C - 1, GRID["bond_right"]] == 0.25               # left cell's right-hand bond is to the agent cell
    assert np.count_nonzero(g[..., GRID["bond_fwd"]]) == 1 and np.count_nonzero(g[..., GRID["bond_right"]]) == 2


def test_excitation_and_mark_channels_and_out_of_bounds():
    st = blank_state(CFG)
    st["agent_pos"][:] = [(0, 6), (6, 0), (11, 11)]
    st["agent_dir"][:] = [2, 0, 0]                               # agent 0 faces south from the top row
    st["cell_excite"][1, 6] = 1
    st["cell_excite"][2, 6] = -2
    st["cell_mark"][1, 6] = 3
    g = observe(np, CFG, {}, st)["grid"][0]
    assert g[C - 1, C, GRID["excited"]] == 1 and g[C - 1, C, GRID["refractory"]] == 0
    assert g[C - 2, C, GRID["refractory"]] == 1
    assert list(g[C - 1, C, GRID["mark_1"]:GRID["mark_4"] + 1]) == [0, 0, 1, 0]
    behind = g[C + 1:, :, N_V1:]                                 # out of bounds (behind the top row)
    assert not behind.any() and (g[C + 1:, :, GRID["out_of_bounds"]] == 1).all()


def test_observation_is_equivariant_to_world_rotation_with_bonds():
    cfg = WorldConfig(height=11, width=11, n_agents=4, view=7, m2=M2Config())
    n = cfg.height
    for seed in range(4):
        st = _random_state(cfg, seed)
        rot = dict(st)
        for k in ("cell_terrain", "cell_matter", "cell_heat", "cell_excite", "cell_mark"):
            rot[k] = np.ascontiguousarray(np.rot90(st[k], 1, axes=(0, 1)))          # counter-clockwise
        # bonds: rotate the 4-direction field; after a CCW rotation, what pointed east points north, etc.
        b = st["cell_bond"]
        b4 = np.zeros((n, n, 4), np.int32)
        b4[1:, :, 0] = b[:-1, :, 1]
        b4[:, :, 1] = b[:, :, 0]
        b4[:, :, 2] = b[:, :, 1]
        b4[:, 1:, 3] = b[:, :-1, 0]
        r4 = np.rot90(b4, 1, axes=(0, 1))[:, :, [1, 2, 3, 0]]   # new N = old E, new E = old S, ...
        rot["cell_bond"] = np.ascontiguousarray(np.stack([r4[:, :, 1], r4[:, :, 2]], -1)).astype(np.int32)
        y, x = st["agent_pos"][:, 0], st["agent_pos"][:, 1]
        rot["agent_pos"] = np.stack([n - 1 - x, y], -1).astype(np.int32)
        rot["agent_dir"] = ((st["agent_dir"] + 3) % 4).astype(np.int32)
        a, c = observe(np, cfg, {}, st), observe(np, cfg, {}, rot)
        np.testing.assert_array_equal(a["grid"], c["grid"])


def test_hidden_v1_and_v2_params_never_needed_and_never_read():
    params = _random_params(CFG, 0)
    params["rx_valid"] = np.ones(CFG.chemistry.n_reactions, np.int32)
    params["src_valid"] = np.ones(CFG.n_sources, np.int32)
    pub = public_params(params)
    assert not set(schema.HIDDEN_PARAMS) & set(pub) and set(schema.V2_PARAMS) <= set(params)
    for k in schema.V2_PARAMS + schema.LAYOUT_PARAMS:
        with pytest.raises(ValueError):
            observe(np, CFG, dict(pub, **{k: params[k]}), blank_state(CFG))
    for seed in range(3):
        st = _random_state(CFG, seed)
        solid = cell_solid(np, CFG, params, st)
        base = observe(np, CFG, pub, st, solid=solid)
        other = _random_params(CFG, 100 + seed)                   # every hidden v1 and v2 law changed
        assert any(not np.array_equal(params[k], other[k]) for k in schema.V2_PARAMS)
        out = observe(np, CFG, public_params(other), st, solid=solid)
        for k in base:
            np.testing.assert_array_equal(base[k], out[k])


def test_generated_v2_world_observations_after_construction():
    cfg = WorldConfig(height=12, width=12, n_agents=4, view=5, m2=M2Config())
    p = gen.generate(cfg, 4)
    s = gen.initial_state(cfg, p, 4)
    s = dict(s, agent_carry=np.full_like(s["agent_carry"], 3))
    r = np.random.default_rng(0)
    acts = [schema.a_release(cfg, k) for k in range(6)] + [schema.a_attach(cfg, k) for k in range(3)] * 3 + \
        [schema.a_activate(cfg), schema.a_mark(cfg, 2), 1, 2, 3]
    seen = np.zeros(len(schema.obs_grid_channels(cfg)), bool)
    for _ in range(120):
        s, _ = ref.step(cfg, p, s, r.choice(acts, cfg.n_agents).astype(np.int32))
        o = observe(np, cfg, gen.public_params(p), s, solid=cell_solid(np, cfg, p, s))
        assert (o["grid"] >= 0).all() and (o["grid"] <= 1).all()
        seen |= (o["grid"] > 0).any(axis=(0, 1, 2))
    assert seen[GRID["bond_fwd"]] or seen[GRID["bond_right"]]
    assert seen[GRID["mark_2"]]


def test_v2_numpy_and_jax_agree_and_vmap():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    cfg = WorldConfig(height=10, width=14, n_agents=4, view=7, m2=M2Config())
    states = [_random_state(cfg, s) for s in range(4)]
    batched = {k: jnp.stack([jnp.asarray(s[k]) for s in states]) for k in states[0]}
    out = jax.jit(jax.vmap(lambda st: observe(jnp, cfg, {}, st)))(batched)
    for i, st in enumerate(states):
        ref_obs = observe(np, cfg, {}, st)
        for k in ref_obs:
            np.testing.assert_allclose(np.asarray(out[k][i]), ref_obs[k], rtol=1e-6, atol=1e-6)
