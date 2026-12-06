"""Reference env.observe v3 (INTERFACE_CONTRACTS_v3 3.6, 4.1-4.4, rulings M12-M14; readings R1-R13 in
docs/status/EL.json "obs_v3_readings"): v1/v2 bit-identical to the frozen pre-v3 code, delivery equal to
ref.step3.inbox on played states, profile masking, unseen cells, M14, heard_far quadrants, own_utter, recv_*, assay,
compass, hidden-param route, numpy == jax."""
import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.config import M2Config, M3Config, SensorProfile, WorldConfig
from crucible6.env.handbuilt import blank_params, blank_state
from crucible6.env.observe import QUADRANTS, grid_channels, hear_far_on, obs_bandwidth, observe, vec_fields
from crucible6.env.public import assay_map, cell_solid, public_params, sensing_v3
from crucible6.ref import step3

# ------------------------------------------------------------------ frozen pre-v3 observe (feat 8bc188727), v1/v2


def _frozen_window_coords(xp, cfg: WorldConfig, pos, direction):
    """World (y, x) of every window cell for every agent: int32 [A, V, V] each (may be out of bounds).

    Rotation: forward = DIRS[dir], right = DIRS[(dir + 1) % 4]; window cell (i, j) lies (V//2 - i) cells ahead and
    (j - V//2) cells to the right of the agent."""
    V = cfg.view
    c = V // 2
    dirs = xp.asarray(schema.DIRS, dtype=xp.int32)                 # [4, 2]
    d = xp.asarray(direction).astype(xp.int32)
    fwd = dirs[d]                                                  # [A, 2]
    rgt = dirs[(d + 1) % 4]                                        # [A, 2]
    ahead = (c - xp.arange(V, dtype=xp.int32))[None, :, None]      # [1, V, 1]
    right = (xp.arange(V, dtype=xp.int32) - c)[None, None, :]      # [1, 1, V]
    pos = xp.asarray(pos).astype(xp.int32)
    y = pos[:, 0, None, None] + ahead * fwd[:, 0, None, None] + right * rgt[:, 0, None, None]
    x = pos[:, 1, None, None] + ahead * fwd[:, 1, None, None] + right * rgt[:, 1, None, None]
    return y, x


def _frozen_v2_channels(xp, cfg: WorldConfig, state, yc, xc, inb_f):
    """bond_fwd, bond_right, excited, refractory, mark_1..mark_M for every window cell: f32 [A, V, V, 4 + M]."""
    f32 = xp.float32
    H, W = cfg.height, cfg.width
    M = cfg.m2.n_marks
    bond = xp.asarray(state["cell_bond"]).astype(xp.int32)              # [H, W, 2]: east, south
    north = xp.concatenate([xp.zeros((1, W), dtype=xp.int32), bond[:-1, :, 1]], axis=0)
    west = xp.concatenate([xp.zeros((H, 1), dtype=xp.int32), bond[:, :-1, 0]], axis=1)
    bond4 = xp.stack([north, bond[:, :, 0], bond[:, :, 1], west], axis=-1)   # [H, W, 4] toward N, E, S, W
    b_win = bond4[yc, xc]                                               # [A, V, V, 4]
    d = xp.asarray(state["agent_dir"]).astype(xp.int32)
    four = xp.arange(4, dtype=xp.int32)
    fwd = (d[:, None] == four[None, :]).astype(xp.int32)                # [A, 4]
    rgt = (((d + 1) % 4)[:, None] == four[None, :]).astype(xp.int32)
    bmax = float(cfg.m2.bond_max)
    b_fwd = xp.sum(b_win * fwd[:, None, None, :], axis=-1).astype(f32) / bmax * inb_f
    b_rgt = xp.sum(b_win * rgt[:, None, None, :], axis=-1).astype(f32) / bmax * inb_f
    e_win = xp.asarray(state["cell_excite"])[yc, xc]
    excited = (e_win == 1).astype(f32) * inb_f
    refractory = (e_win < 0).astype(f32) * inb_f
    mk = xp.asarray(state["cell_mark"])[yc, xc]
    marks = (mk[..., None] == xp.arange(1, M + 1, dtype=mk.dtype)).astype(f32) * inb_f[..., None]
    return xp.concatenate([b_fwd[..., None], b_rgt[..., None], excited[..., None], refractory[..., None], marks],
                          axis=-1)


def frozen_observe_v2(xp, cfg, params_public, state, solid=None):
    """Observations of every agent slot of ONE world: {"grid": f32[A, V, V, C], "vec": f32[A, D]}."""
    f32 = xp.float32
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K, S = cfg.chemistry.n_species, cfg.n_symbols

    terrain = state["cell_terrain"]
    matter = state["cell_matter"]
    heat = state["cell_heat"]
    alive = state["agent_alive"] > 0                               # [A]
    pos = xp.asarray(state["agent_pos"]).astype(xp.int32)          # [A, 2]

    y, x = _frozen_window_coords(xp, cfg, pos, state["agent_dir"])         # [A, V, V]
    inb = (y >= 0) & (y < H) & (x >= 0) & (x < W)
    yc = xp.clip(y, 0, H - 1)
    xc = xp.clip(x, 0, W - 1)
    inb_f = inb.astype(f32)

    # terrain one-hot
    t_win = terrain[yc, xc]                                        # [A, V, V]
    t_onehot = (t_win[..., None] == xp.arange(schema.N_TERRAIN, dtype=t_win.dtype)).astype(f32) * inb_f[..., None]
    # matter and heat (log-compressed measurements)
    m_win = matter[yc, xc].astype(f32)                             # [A, V, V, K]
    m_ch = xp.log2(1.0 + m_win) / 8.0 * inb_f[..., None]
    h_win = heat[yc, xc].astype(f32)
    h_ch = (xp.log2(1.0 + h_win) / 16.0 * inb_f)[..., None]
    # solidity
    if solid is None:
        s_win = t_win == schema.TERRAIN_ROCK
    else:
        s_win = xp.asarray(solid)[yc, xc] > 0
    blocked = (s_win & inb).astype(f32)[..., None]
    # other alive agents and their signals (pairwise match; agents are always in bounds)
    py = pos[:, 0]
    px = pos[:, 1]
    match = (y[..., None] == py[None, None, None, :]) & (x[..., None] == px[None, None, None, :]) \
        & alive[None, None, None, :]                               # [A(obs), V, V, A(other)]
    eye = xp.arange(A)[:, None] == xp.arange(A)[None, :]
    other = xp.any(match & ~eye[:, None, None, :], axis=-1).astype(f32)[..., None]
    sig = xp.asarray(state["agent_signal"])
    sig_onehot = sig[:, None] == (xp.arange(S, dtype=sig.dtype) + 1)[None, :]       # [A(other), S]
    sig_ch = xp.any(match[..., None] & sig_onehot[None, None, None, :, :], axis=-2).astype(f32)  # [A, V, V, S]
    oob = (1.0 - inb_f)[..., None]

    grid = xp.concatenate([t_onehot, m_ch, h_ch, blocked, other, oob, sig_ch], axis=-1)
    if getattr(cfg, "m2", None) is not None:
        grid = xp.concatenate([grid, _frozen_v2_channels(xp, cfg, state, yc, xc, inb_f)], axis=-1)

    # proprioceptive / internal vector
    carry = state["agent_carry"].astype(f32)                       # [A, K]
    energy = state["agent_energy"].astype(f32)[:, None] / 1000.0
    den = xp.clip(state["agent_last_denergy"].astype(f32) / 32.0, -1.0, 1.0)[:, None]
    last_ok = state["agent_last_ok"].astype(f32)[:, None]
    heat_here = (xp.log2(1.0 + heat[xp.clip(py, 0, H - 1), xp.clip(px, 0, W - 1)].astype(f32)) / 16.0)[:, None]
    cap = float(cfg.carry_cap)
    carry_total = xp.sum(carry, axis=-1, keepdims=True) / cap
    carry_k = carry / cap
    la = xp.asarray(state["agent_last_action"])
    la_onehot = (la[:, None] == xp.arange(schema.n_actions(cfg), dtype=la.dtype)[None, :]).astype(f32)
    vec = xp.concatenate([energy, den, last_ok, heat_here, carry_total, carry_k, la_onehot], axis=-1)
    return {"grid": grid.astype(f32), "vec": vec.astype(f32)}


# ------------------------------------------------------------------ helpers
def _obs(cfg, p, s, **kw):
    return observe(np, cfg, public_params(p), s, sensing=sensing_v3(cfg, p, s, **kw))


def _G(cfg):
    return {n: i for i, n in enumerate(grid_channels(cfg))}


def _Vf(cfg):
    return {n: i for i, n in enumerate(vec_fields(cfg))}


def _randomize(cfg, s, g):
    s = {k: np.array(v, copy=True) for k, v in s.items()}
    A = cfg.n_agents
    s["agent_dir"][:] = g.integers(0, 4, A)
    s["agent_signal"][:] = g.integers(0, cfg.n_symbols + 1, A)
    s["agent_last_action"][:] = g.integers(0, schema.n_actions(cfg), A)
    s["agent_last_ok"][:] = g.integers(0, 2, A)
    s["agent_last_denergy"][:] = g.integers(-50, 50, A)
    s["agent_alive"][:] = g.random(A) < 0.85
    s["cell_heat"][:] = g.integers(0, 3000, s["cell_heat"].shape)
    s["agent_carry"][:] = g.integers(0, 3, s["agent_carry"].shape)
    if "cell_mark" in s:
        s["cell_mark"][:] = g.integers(0, cfg.m2.n_marks + 1, s["cell_mark"].shape) * (g.random(s["cell_mark"].shape) < .2)
        s["cell_excite"][:] = g.integers(-2, 2, s["cell_excite"].shape)
        s["cell_bond"][:] = g.integers(0, cfg.m2.bond_max + 1, s["cell_bond"].shape) * (g.random(s["cell_bond"].shape) < .2)
    return s


# ------------------------------------------------------------------ 1. v1 / v2 unchanged
@pytest.mark.parametrize("cfg", [WorldConfig(height=16, width=16), WorldConfig(height=16, width=16, m2=M2Config())],
                         ids=["v1", "v2"])
def test_v1_v2_observation_bit_identical_to_frozen_code(cfg):
    for seed in range(4):
        p = gen.generate(cfg, seed)
        s = _randomize(cfg, gen.initial_state(cfg, p, seed), np.random.default_rng(seed))
        solid = cell_solid(np, cfg, p, s)
        for so in (None, solid):
            new = observe(np, cfg, public_params(p), s, solid=so)
            old = frozen_observe_v2(np, cfg, public_params(p), s, solid=so)
            assert new["grid"].shape == old["grid"].shape and new["vec"].shape == old["vec"].shape
            assert np.array_equal(new["grid"], old["grid"]) and np.array_equal(new["vec"], old["vec"])
        assert grid_channels(cfg) == schema.obs_grid_channels(cfg) and vec_fields(cfg) == schema.obs_vec_fields(cfg)


# ------------------------------------------------------------------ 2. delivery on played states == ref.step3.inbox
CFG_A = WorldConfig(height=14, width=14, n_agents=6, m3=M3Config())
CFG_B = WorldConfig(height=14, width=14, n_agents=6, m2=M2Config(),
                    m3=M3Config(bandwidth=3, comm_range=5, profiles=(SensorProfile(), SensorProfile(radius=1)),
                                agent_profile=(0, 1, 0, 1, 0, 1)))
CFG_C = WorldConfig(height=14, width=14, n_agents=8, m3=M3Config(comm_range=-1))
CFG_E = WorldConfig(height=14, width=14, n_agents=6, m3=M3Config.emit_control(comm_range=5))


def _world_of_window(cfg, s, j, r, c):
    C = cfg.view // 2
    d = int(s["agent_dir"][j])
    fy, fx = schema.DIRS[d]
    ry, rx = schema.DIRS[(d + 1) % 4]
    a, rr = C - r, c - C
    return int(s["agent_pos"][j][0]) + a * fy + rr * ry, int(s["agent_pos"][j][1]) + a * fx + rr * rx


def _expected_and_decoded(cfg, p, s, obs, inbox):
    """Independent (loop) decoding of every receiver's observation vs the inbox; returns coverage counts."""
    m3 = cfg.m3
    G, Vf = _G(cfg), _Vf(cfg)
    S, Bo, V = cfg.n_symbols, obs_bandwidth(cfg), cfg.view
    C = V // 2
    parallel = m3.channel == "parallel"
    cov = {"in_window": 0, "far": 0, "far_inside_V": 0}
    prof = list(m3.agent_profile or [0] * cfg.n_agents)
    for j in range(cfg.n_agents):
        rj = min(m3.profiles[prof[j]].radius if m3.profiles[prof[j]].radius is not None else C, C)
        d = int(s["agent_dir"][j])
        fwd, rgt = np.array(schema.DIRS[d]), np.array(schema.DIRS[(d + 1) % 4])
        # decode the grid
        placed = {}
        for r in range(V):
            for c in range(V):
                frame = []
                for b in range(Bo):
                    names = [f"msg_{b}_{x}" for x in range(S)] if parallel else [f"signal_{x}" for x in range(S)]
                    on = [x for x, n in enumerate(names) if obs["grid"][j, r, c, G[n]] > 0]
                    assert len(on) <= 1
                    frame.append(on[0] + 1 if on else 0)
                if any(frame):
                    wy, wx = _world_of_window(cfg, s, j, r, c)
                    who = [i for i in range(cfg.n_agents) if i != j and s["agent_alive"][i]
                           and tuple(s["agent_pos"][i]) == (wy, wx)]
                    assert len(who) == 1, (j, r, c)
                    placed[who[0]] = frame
        exp_counts = np.zeros((4, Bo, S))
        for i in range(cfg.n_agents):
            fr = list(inbox[j, i])
            if not any(fr):
                assert i not in placed
                continue
            disp = np.asarray(s["agent_pos"][i]) - np.asarray(s["agent_pos"][j])
            ah, ri = int(disp @ fwd), int(disp @ rgt)
            if max(abs(ah), abs(ri)) <= rj:
                assert placed.get(i) == fr, (j, i, placed.get(i), fr)
                cov["in_window"] += 1
            else:
                assert i not in placed
                q = (0 if ah > 0 else 2) if abs(ah) >= abs(ri) else (1 if ri > 0 else 3)
                for b in range(Bo):
                    if fr[b]:
                        exp_counts[q, b, fr[b] - 1] += 1
                cov["far"] += 1
                cov["far_inside_V"] += int(max(abs(ah), abs(ri)) <= C)
        if hear_far_on(cfg):
            got = np.array([obs["vec"][j, Vf[f"heard_{q}_{b}_{x}"]] for q in QUADRANTS for b in range(Bo)
                            for x in range(S)]).reshape(4, Bo, S)
            np.testing.assert_allclose(got, np.minimum(exp_counts / 3.0, 1.0), rtol=0, atol=1e-7)
        else:
            assert not any(k.startswith("heard_") for k in Vf)
    return cov


@pytest.mark.parametrize("cfg", [CFG_A, CFG_B, CFG_C, CFG_E], ids=["A-parallel", "B-profiles-v2", "C-unlimited", "E-emit"])
def test_observation_encodes_exactly_the_inbox_on_played_states(cfg):
    m3 = cfg.m3
    g = np.random.default_rng(5)
    Bp = schema.utter_bandwidth(cfg)
    cov = {"in_window": 0, "far": 0, "far_inside_V": 0}
    for seed in (11, 12):
        p = gen.generate(cfg, seed)
        s = gen.initial_state(cfg, p, seed)
        for t in range(40):
            acts = g.integers(0, schema.n_actions(cfg), cfg.n_agents).astype(np.int32)
            acts[g.random(cfg.n_agents) < 0.4] = schema.A_MOVE
            if m3.channel == "emit":
                acts[g.random(cfg.n_agents) < 0.5] = schema.a_emit(cfg, 0) + g.integers(0, cfg.n_symbols)
                utter = None
            else:
                utter = (g.integers(1, cfg.n_symbols + 1, (cfg.n_agents, Bp)) * (g.random((cfg.n_agents, Bp)) < .5)).astype(np.int32)
            s, ev = step3.step_v3(cfg, p, s, acts, utter)
            sens = sensing_v3(cfg, p, s)
            inbox = step3.inbox(cfg, p, s)
            assert np.array_equal(sens["inbox"], inbox)
            dl = step3.delivery(cfg, p, s)
            assert np.array_equal(np.any(inbox > 0, axis=2).T, dl)               # heard pairs == ref delivery
            obs = observe(np, cfg, public_params(p), s, sensing=sens)
            c = _expected_and_decoded(cfg, p, s, obs, inbox)
            for k in cov:
                cov[k] += c[k]
            if m3.channel == "parallel":
                assert not obs["grid"][..., _G(cfg)["signal_0"]:_G(cfg)["signal_0"] + cfg.n_symbols].any()
    assert cov["in_window"] > 0
    if hear_far_on(cfg):
        assert cov["far"] > 0
    if cfg is CFG_B:
        assert cov["far_inside_V"] > 0                                          # M14 exercised


# ------------------------------------------------------------------ 3. hand-built cases
def _hand(cfg, positions, dirs, profiles_mask=None):
    p = blank_params(cfg, n_reactions=0, n_sources=0)
    p["profile_species_mask"][:] = 1 if profiles_mask is None else profiles_mask
    p["agent_profile"][:] = cfg.m3.agent_profile or [0] * cfg.n_agents
    s = blank_state(cfg)
    s["agent_pos"][:] = positions
    s["agent_dir"][:] = dirs
    return p, s


def test_profile_masking_radius_groups_and_species():
    cfg = WorldConfig(height=12, width=12, n_agents=2, m2=M2Config(),
                      m3=M3Config(profiles=(SensorProfile(), SensorProfile(radius=1, heat=False, agents=False,
                                                                           marks=False, bonds=False, excitation=False,
                                                                           species_visible=(0, 1), compass=True)),
                                  agent_profile=(0, 1)))
    mask = np.ones((2, cfg.chemistry.n_species), np.int32)
    mask[1, 2:] = 0
    p, s = _hand(cfg, [(5, 5), (5, 6)], [0, 0], mask)
    s["cell_matter"][:, :, :] = 3
    s["cell_heat"][:] = 100
    s["cell_mark"][:] = 1
    s["cell_excite"][:] = 1
    s["cell_bond"][:] = 1
    o = _obs(cfg, p, s)
    G, Vf, C = _G(cfg), _Vf(cfg), cfg.view // 2
    g0, g1 = o["grid"][0], o["grid"][1]
    cheb = np.maximum(np.abs(np.arange(7)[:, None] - C), np.abs(np.arange(7)[None, :] - C))
    assert (g1[cheb > 1][:, :G["unseen"]] == 0).all() and (g1[cheb > 1][:, G["unseen"]] == 1).all()
    assert (g1[cheb > 1][:, G["unseen"] + 1:] == 0).all()
    assert (g1[..., G["unseen"]][cheb <= 1] == 0).all() and (g0[..., G["unseen"]] == 0).all()
    near = cheb <= 1
    for ch in ("heat", "agent", "mark_1", "bond_fwd", "bond_right", "excited"):
        assert (g1[..., G[ch]] == 0).all(), ch
    assert (g1[near][:, G["matter_0"]] > 0).all() and (g1[near][:, G["matter_2"]] == 0).all()
    assert (g0[..., G["matter_2"]] > 0).all() and (g0[..., G["heat"]] > 0).all() and g0[C, C + 1, G["agent"]] == 1
    assert (g1[near][:, G["terrain_0"]] == 1).all()                         # terrain is not a switchable group
    assert o["vec"][1, Vf["compass_0"]] == 1 and o["vec"][0, Vf["compass_0"]] == 0
    assert o["vec"][1, Vf["heat_here"]] == o["vec"][0, Vf["heat_here"]] > 0  # R4: vec heat_here unaffected
    assert o["vec"][0, Vf["profile_0"]] == 1 and o["vec"][1, Vf["profile_1"]] == 1


@pytest.mark.parametrize("hear_far", ["on", "off"])
def test_m14_sender_inside_view_beyond_radius(hear_far):
    cfg = WorldConfig(height=16, width=16, n_agents=2,
                      m3=M3Config(comm_range=5, hear_far=hear_far, bandwidth=2,
                                  profiles=(SensorProfile(), SensorProfile(radius=1)), agent_profile=(1, 0)))
    p, s = _hand(cfg, [(8, 8), (6, 8)], [0, 0])          # receiver 0 faces N; sender 1 two cells ahead (in V)
    s["agent_utter"][1] = (2, 0)
    o = _obs(cfg, p, s)
    G, Vf, C = _G(cfg), _Vf(cfg), cfg.view // 2
    msg = [G[f"msg_{b}_{x}"] for b in range(2) for x in range(cfg.n_symbols)]
    assert not o["grid"][0][..., msg].any()
    assert o["grid"][0, C - 2, C, G["unseen"]] == 1
    if hear_far == "on":
        assert o["vec"][0, Vf["heard_ahead_0_1"]] == pytest.approx(1 / 3)
        assert sum(o["vec"][0, Vf[f]] for f in Vf if f.startswith("heard_")) == pytest.approx(1 / 3)
    else:
        assert not any(f.startswith("heard_") for f in Vf)
    # the sender (full radius) hears nothing back (receiver silent) and the receiver's grid shows it nowhere
    assert o["grid"][1][..., msg].sum() == 0


def test_heard_far_quadrants_with_ties_and_clipping():
    cfg = WorldConfig(height=24, width=24, n_agents=8, m3=M3Config(comm_range=-1, bandwidth=1, line_of_sight=False))
    # receiver 0 at (12, 12) facing EAST: ahead = +x, right = +y (south), behind = -x, left = -y
    pos = [(12, 12), (12, 17), (17, 12), (12, 7), (7, 12), (16, 16), (12, 18), (12, 19)]
    p, s = _hand(cfg, pos, [1] + [0] * 7)
    s["agent_utter"][:, 0] = [0, 1, 2, 3, 4, 1, 1, 1]
    o = _obs(cfg, p, s)
    Vf = _Vf(cfg)

    def h(q, x):
        return o["vec"][0, Vf[f"heard_{q}_0_{x}"]]

    assert h("ahead", 0) == 1.0                   # agents 1, 6, 7 ahead with symbol 1 -> 3/3; agent 5 tie (4, 4)
    assert h("right", 1) == pytest.approx(1 / 3) and h("behind", 2) == pytest.approx(1 / 3)
    assert h("left", 3) == pytest.approx(1 / 3)
    tie = [(q, x) for q in QUADRANTS for x in range(4) if h(q, x) > 0]
    assert sorted(tie) == sorted([("ahead", 0), ("right", 1), ("behind", 2), ("left", 3)])
    p2, s2 = _hand(cfg, pos[:2] + [(16, 16)] + pos[3:], [1] + [0] * 7)   # only the (4, 4) tie and agent 1 ahead
    s2["agent_utter"][:, 0] = [0, 1, 1, 0, 0, 0, 0, 0]
    o2 = _obs(cfg, p2, s2)
    assert o2["vec"][0, Vf["heard_ahead_0_0"]] == pytest.approx(2 / 3)     # tie (dx 4, dy 4) counts as ahead


def test_own_utter_recv_fields_and_compass():
    cfg = WorldConfig(height=12, width=12, n_agents=3,
                      m3=M3Config(bandwidth=3, profiles=(SensorProfile(compass=True), SensorProfile()),
                                  agent_profile=(0, 1, 1)))
    p, s = _hand(cfg, [(2, 2), (6, 6), (9, 9)], [2, 1, 3])
    s["agent_utter"][0] = (4, 0, 1)
    s["agent_recv_energy"][:] = (16, 64, 0)
    s["agent_recv_units"][:] = (2, 9, 0)
    o = _obs(cfg, p, s)
    Vf = _Vf(cfg)
    v = o["vec"]
    assert v[0, Vf["own_utter_0_3"]] == 1 and v[0, Vf["own_utter_2_0"]] == 1
    assert sum(v[0, Vf[f]] for f in Vf if f.startswith("own_utter")) == 2
    assert v[0, Vf["recv_energy"]] == 0.5 and v[1, Vf["recv_energy"]] == 1.0
    assert v[0, Vf["recv_units"]] == 0.5 and v[1, Vf["recv_units"]] == 1.0
    assert v[0, Vf["compass_2"]] == 1 and sum(v[0, Vf[f"compass_{d}"]] for d in range(4)) == 1
    assert sum(v[1, Vf[f"compass_{d}"]] for d in range(4)) == 0
    vf = vec_fields(cfg)                                    # schema's layout since EL-V3-1 (ebcd90b68)
    assert vf == schema.obs_vec_fields(cfg)
    assert vf.index("compass_0") == vf.index(f"last_action_{schema.n_actions(cfg) - 1}") + 1   # appended after base
    assert schema.n_actions(cfg) == schema.base_n_actions(cfg) + cfg.chemistry.n_species + 1


def test_assay_values_section_4_3():
    cfg = WorldConfig(height=12, width=12, n_agents=2,
                      m3=M3Config(profiles=(SensorProfile(assay=True), SensorProfile()), agent_profile=(0, 1)))
    K = cfg.chemistry.n_species
    p = blank_params(cfg, n_reactions=3, n_sources=0)
    p["profile_species_mask"][:] = 1
    p["agent_profile"][:] = (0, 1)
    p["rx_reactants"][0, 0] = 2
    p["rx_delta_e"][0] = 30                             # 2 A -> ..., +30
    p["rx_reactants"][1, 1] = 1
    p["rx_catalyst"][1] = 2
    p["rx_delta_e"][1] = 50                             # B (catalyst C) -> ..., +50
    p["rx_reactants"][2, 0] = 1
    p["rx_delta_e"][2] = -5                             # A -> ..., -5
    s = blank_state(cfg)
    s["agent_pos"][:] = [(6, 6), (6, 7)]
    s["agent_dir"][:] = 0
    s["cell_matter"][5, 6, 0] = 2                       # ahead: 2 A -> max(30, -5) = 30
    s["cell_matter"][4, 6, 1] = 1                       # 2 ahead: B without catalyst -> 0
    s["cell_matter"][6, 5, 1] = 1
    s["cell_matter"][6, 5, 2] = 1                       # left: B + C -> 50
    s["cell_matter"][7, 6, 0] = 1                       # behind: A only -> max(0, -5) = 0
    am = assay_map(np, cfg, p, s)
    assert am[5, 6] == 30 and am[4, 6] == 0 and am[6, 5] == 50 and am[7, 6] == 0 and am.sum() == 80
    o = _obs(cfg, p, s)
    G, C = _G(cfg), cfg.view // 2
    a0 = o["grid"][0][..., G["assay"]]
    assert a0[C - 1, C] == pytest.approx(np.log2(31) / 8) and a0[C, C - 1] == pytest.approx(np.log2(51) / 8)
    assert np.count_nonzero(a0) == 2 and not o["grid"][1][..., G["assay"]].any()
    padded = dict(p)
    for k in ("rx_reactants", "rx_products"):
        padded[k] = np.concatenate([p[k], np.zeros((2, K), np.int32)])
    padded["rx_catalyst"] = np.concatenate([p["rx_catalyst"], [-1, -1]]).astype(np.int32)
    padded["rx_delta_e"] = np.concatenate([p["rx_delta_e"], [99, 99]]).astype(np.int32)
    padded["rx_valid"] = np.array([1, 1, 1, 0, 0], np.int32)
    assert np.array_equal(assay_map(np, cfg, padded, s), am)                   # padding never counts


def test_hidden_params_never_reach_observe_and_deliver_filter():
    cfg = CFG_B
    p = gen.generate(cfg, 3)
    s = gen.initial_state(cfg, p, 3)
    with pytest.raises(ValueError):
        observe(np, cfg, p, s, sensing=sensing_v3(cfg, p, s))                 # profile_species_mask is hidden
    assert "profile_species_mask" not in public_params(p) and "agent_profile" in public_params(p)
    with pytest.raises(ValueError):
        observe(np, cfg, public_params(p), s)                                   # v3 needs the simulator input
    # a receiver-side filter changes only what listeners see, never who is in reach
    s = dict(s, agent_utter=np.full_like(s["agent_utter"], 2))
    o = observe(np, cfg, public_params(p), s, sensing=sensing_v3(cfg, p, s, deliver_filter=lambda sent: sent * 0 + 1))
    ref = observe(np, cfg, public_params(p), s, sensing=sensing_v3(cfg, p, s))
    G = _G(cfg)
    m1 = [G[f"msg_{b}_1"] for b in range(3)]
    m0 = [G[f"msg_{b}_0"] for b in range(3)]
    assert np.array_equal(o["grid"][..., m0], ref["grid"][..., m1]) and not o["grid"][..., m1].any()


def test_numpy_and_jax_agree_on_v3():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    for cfg in (CFG_B, CFG_E):
        p = gen.generate(cfg, 4)
        s = gen.initial_state(cfg, p, 4)
        g = np.random.default_rng(1)
        for _ in range(5):
            acts = g.integers(0, schema.n_actions(cfg), cfg.n_agents).astype(np.int32)
            Bp = schema.utter_bandwidth(cfg)
            utter = g.integers(0, cfg.n_symbols + 1, (cfg.n_agents, Bp)).astype(np.int32) if Bp else None
            s, _ = step3.step_v3(cfg, p, s, acts, utter)
        sens = sensing_v3(cfg, p, s)
        ref = observe(np, cfg, public_params(p), s, sensing=sens)
        js = {k: jnp.asarray(v) for k, v in s.items()}
        jsens = {k: (None if v is None else jnp.asarray(v)) for k, v in sens.items()}
        out = jax.jit(lambda st, se: observe(jnp, cfg, {}, st, sensing=se))(js, jsens)
        for k in ref:
            got = np.asarray(out[k])
            assert np.array_equal(got != 0, ref[k] != 0)
            np.testing.assert_allclose(got, ref[k], rtol=0, atol=1e-6)
