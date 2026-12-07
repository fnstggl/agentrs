"""Egocentric observations (INTERFACE_CONTRACTS section 5), backend-generic.

`observe(xp, cfg, params_public, state, solid=None)` is written once against the array API shared by numpy and
jax.numpy (gathers and broadcasting only, no in-place writes, no data-dependent shapes), so it runs on a single
reference-backend state with `xp=numpy` and is `jax.vmap`-able over worlds with `xp=jax.numpy`.

What it reads: `cfg` (shapes and normalisers), and these state fields: cell_terrain, cell_matter, cell_heat,
agent_alive, agent_pos, agent_dir, agent_energy, agent_carry, agent_signal, agent_last_action, agent_last_ok,
agent_last_denergy. It never reads params: the hidden laws (schema.HIDDEN_PARAMS) are rejected outright, and the
physically observable-only-through-consequences maps that remain in params_public (`sun`, `src_*`) are not touched.

The `blocked` channel is "the cell is solid" (terrain == ROCK or matter . species_mass >= solid_mass). Solidity is a
physical, perceivable property of a cell, but computing it needs `species_mass`, which is a hidden param. The world
side therefore computes the boolean solidity map with `crucible6.env.public.cell_solid(xp, cfg, params, state)` and
passes it as `solid`; observe only reads that map (contract issue EL-C1 recorded in docs/status/EL.json). Without
`solid`, blocked falls back to `terrain == ROCK` (exact whenever no cell holds solid_mass of matter).

Conventions (documented choices where the contract is silent):
* window row 0 is the farthest row ahead, the agent sits at (V//2, V//2), column 0 is to the agent's left;
* out-of-bounds window cells have every channel 0 except `out_of_bounds` = 1 (blocked is 0 there: the contract
  defines blocked as solidity of a cell, and out-of-bounds has its own channel);
* `agent` marks another alive agent (never the observer itself); `signal_s` marks a cell holding an alive agent,
  the observer included, that emitted symbol s during the last tick;
* dead agents still get an observation computed from their slot (callers mask them; VecEnv reports `valid`).

v2 worlds (cfg.m2 set; INTERFACE_CONTRACTS_v2 section 5) append, after the v1 channels: `bond_fwd` / `bond_right`
(strength / bond_max of the bond between the window cell and its neighbour one step ahead / to the right in the
agent's frame: the world-frame bond toward DIRS[dir] / DIRS[(dir + 1) % 4], 0 across the world border), `excited`
(cell_excite == 1), `refractory` (cell_excite < 0) and `mark_1 .. mark_M` (one-hot; blank = all zero). They read
only the state fields cell_bond, cell_excite, cell_mark and cfg.m2 (bond_max, n_marks are configuration, not laws);
out-of-bounds window cells are 0 in every v2 channel. v1 worlds compute exactly the v1 observation.

v3 worlds (cfg.m3 set; INTERFACE_CONTRACTS_v3 3.6, 4.1-4.4, rulings M12-M14) are assembled by `_observe_v3` from the
same base pieces (`_base`, shared with v1/v2, whose observations stay bit-identical: tests/test_env_observe_v3.py
compares them with a frozen copy of the pre-v3 code) plus the simulator-side `sensing` input built by
`env.public.sensing_v3` (the ref.step3 inbox with its receiver-side delivery filter, the per-slot species visibility
derived from the hidden profile_species_mask, the world-side assay map, solidity). The readings taken where the text
is open are recorded in docs/status/EL.json "obs_v3_readings" (R1-R13); layout: `grid_channels(cfg)`,
`vec_fields(cfg)`, `shapes(cfg)` return schema's layout (EL-V3-1 applied by the lead, ebcd90b68).
"""
from __future__ import annotations

from .. import schema
from ..config import WorldConfig

STATE_KEYS_READ = ("cell_terrain", "cell_matter", "cell_heat", "agent_alive", "agent_pos", "agent_dir",
                   "agent_energy", "agent_carry", "agent_signal", "agent_last_action", "agent_last_ok",
                   "agent_last_denergy")
STATE_KEYS_READ_V2 = ("cell_bond", "cell_excite", "cell_mark")      # additionally read in v2 worlds


def _check_public(params_public) -> None:
    if params_public is None:
        return
    from .public import WITHHELD
    leaked = [k for k in WITHHELD if k in params_public]
    if leaked:
        raise ValueError(f"observe() received hidden params {leaked}; pass env.public.public_params(params)")


def window_coords(xp, cfg: WorldConfig, pos, direction):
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


def _v2_channels(xp, cfg: WorldConfig, state, yc, xc, inb_f):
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


def _base(xp, cfg: WorldConfig, state, solid):
    """The v1 (+ v2) pieces, unassembled: the v1/v2 observation is exactly their concatenation (observe)."""
    f32 = xp.float32
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    S = cfg.n_symbols

    terrain = state["cell_terrain"]
    matter = state["cell_matter"]
    heat = state["cell_heat"]
    alive = state["agent_alive"] > 0                               # [A]
    pos = xp.asarray(state["agent_pos"]).astype(xp.int32)          # [A, 2]

    y, x = window_coords(xp, cfg, pos, state["agent_dir"])         # [A, V, V]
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
    v2 = _v2_channels(xp, cfg, state, yc, xc, inb_f) if getattr(cfg, "m2", None) is not None else None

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
    return {"t_onehot": t_onehot, "m_ch": m_ch, "h_ch": h_ch, "blocked": blocked, "other": other, "oob": oob,
            "sig_ch": sig_ch, "v2": v2, "vec": vec, "y": y, "x": x, "yc": yc, "xc": xc, "inb": inb, "inb_f": inb_f,
            "match": match, "eye": eye, "pos": pos}


def observe(xp, cfg: WorldConfig, params_public, state, solid=None, sensing=None):
    """Observations of every agent slot of ONE world: {"grid": f32[A, V, V, C], "vec": f32[A, D]}.

    v3 worlds (cfg.m3 set) need `sensing`, the simulator-side input built by env.public.sensing_v3 (inbox, per-slot
    species visibility, assay map, solidity): see _observe_v3. v1/v2 worlds ignore it."""
    _check_public(params_public)
    if getattr(cfg, "m3", None) is not None:
        return _observe_v3(xp, cfg, params_public, state, solid, sensing)
    f32 = xp.float32
    b = _base(xp, cfg, state, solid)
    grid = xp.concatenate([b["t_onehot"], b["m_ch"], b["h_ch"], b["blocked"], b["other"], b["oob"], b["sig_ch"]],
                          axis=-1)
    if b["v2"] is not None:
        grid = xp.concatenate([grid, b["v2"]], axis=-1)
    return {"grid": grid.astype(f32), "vec": b["vec"].astype(f32)}


# ================================================================================================ v3 (contract v3 4.2)
QUADRANTS = tuple(schema.OBS_QUADRANTS)                          # ("ahead", "right", "behind", "left")
STATE_KEYS_READ_V3 = ("agent_utter", "agent_recv_energy", "agent_recv_units")   # additionally read in v3 worlds
STATE_KEYS_READ_V4 = ("agent_reading", "agent_read", "cell_record")                # additionally read in v4 worlds


def _m3(cfg):
    return getattr(cfg, "m3", None)


def hear_far_on(cfg: WorldConfig) -> bool:
    """M3Config.hear_far, a world setting (M14 erratum): schema.obs_hear_far."""
    return schema.obs_hear_far(cfg)


def obs_bandwidth(cfg: WorldConfig) -> int:
    """B_obs (reading R2, ruling M15): schema.obs_bandwidth."""
    return schema.obs_bandwidth(cfg)


def agent_profiles(cfg: WorldConfig) -> list[int]:
    ap = _m3(cfg).agent_profile
    return [0] * cfg.n_agents if ap is None else [int(p) for p in ap]


def profile_radius(cfg: WorldConfig, p: int) -> int:
    r = _m3(cfg).profiles[p].radius
    return cfg.view // 2 if r is None else min(int(r), cfg.view // 2)


def grid_channels(cfg: WorldConfig) -> list[str]:
    """Grid channel names: schema.obs_grid_channels (v3 names appended there since EL-V3-1 was applied)."""
    return list(schema.obs_grid_channels(cfg))


def vec_fields(cfg: WorldConfig) -> list[str]:
    return list(schema.obs_vec_fields(cfg))


def shapes(cfg: WorldConfig) -> dict:
    return schema.obs_shapes(cfg)


def _profile_tables(cfg: WorldConfig):
    """Static per-slot sensor tables (numpy, from the configuration; agent_profile is public)."""
    import numpy as np
    m3 = _m3(cfg)
    prof = agent_profiles(cfg)
    P = len(m3.profiles)
    if any(not 0 <= p < P for p in prof):
        raise ValueError(f"agent_profile {prof} outside [0, {P})")
    radius = np.array([profile_radius(cfg, p) for p in prof], np.int32)
    flag = {g: np.array([bool(getattr(m3.profiles[p], g)) for p in prof], np.float32)
            for g in ("heat", "excitation", "bonds", "marks", "agents", "compass", "assay")}
    return np.array(prof, np.int32), radius, flag


def _observe_v3(xp, cfg: WorldConfig, params_public, state, solid, sensing):
    """Contract v3 4.2 (+ 3.6 delivery, 4.1 profiles, 4.3 assay, M12-M14) with the readings R1-R13 recorded in
    docs/status/EL.json "obs_v3_readings". `sensing` (simulator role, env.public.sensing_v3): inbox int [A(receiver),
    A(sender), B_obs]; species_seen [A, K] (the per-slot species visibility derived from the hidden
    profile_species_mask; only its effect, zeroed matter channels, reaches the observation); assay int [H, W] (world-
    side 4.3; may be None when no profile has assay); solid [H, W] (optional, as v1)."""
    import numpy as np
    m3 = _m3(cfg)
    if m3.voice_id:
        raise NotImplementedError("M3Config.voice_id has no observation text in contract v3 4.2 (reading R12)")
    if sensing is None:
        raise ValueError("a v3 observation needs the simulator-side sensing input (env.public.sensing_v3)")
    f32 = xp.float32
    A, V, S, K = cfg.n_agents, cfg.view, cfg.n_symbols, cfg.chemistry.n_species
    c = V // 2
    Bo = obs_bandwidth(cfg)
    parallel = m3.channel == "parallel"
    b = _base(xp, cfg, state, solid if solid is not None else sensing.get("solid"))
    prof, radius_np, flag_np = _profile_tables(cfg)
    radius = xp.asarray(radius_np)
    flag = {k: xp.asarray(v) for k, v in flag_np.items()}

    # sensed window (R5): Chebyshev distance from the centre <= r_p
    idx = np.arange(V)
    cheb = np.maximum(np.abs(idx[:, None] - c), np.abs(idx[None, :] - c)).astype(np.int32)
    sensed = xp.asarray(cheb)[None, :, :] <= radius[:, None, None]          # [A, V, V]
    sens_f = sensed.astype(f32)[..., None]

    def g(name):                                                            # [A] -> [A, 1, 1, 1]
        return flag[name][:, None, None, None]

    # ---- delivery placement (R6, R7; M14)
    inbox = xp.asarray(sensing["inbox"]).astype(xp.int32)                  # [A(recv), A(send), Bo]
    sym = inbox[..., None] == (xp.arange(S, dtype=xp.int32) + 1)           # [A, A, Bo, S]
    match_other = b["match"] & ~b["eye"][:, None, None, :]                  # [A, V, V, A(sender)]
    placed = match_other & sensed[..., None]                               # sender's cell sensed by the receiver
    at_cell = xp.any(placed[..., None, None] & sym[:, None, None, :, :, :], axis=3)   # [A, V, V, Bo, S]
    pos = b["pos"]
    dirs = xp.asarray(schema.DIRS, dtype=xp.int32)
    d = xp.asarray(state["agent_dir"]).astype(xp.int32)
    fwd, rgt = dirs[d], dirs[(d + 1) % 4]                                   # [A, 2]
    disp = pos[None, :, :] - pos[:, None, :]                                # [A(recv), A(send), 2]
    ahead = xp.sum(disp * fwd[:, None, :], axis=-1)
    right = xp.sum(disp * rgt[:, None, :], axis=-1)
    far = xp.maximum(xp.abs(ahead), xp.abs(right)) > radius[:, None]       # not in the sensed window
    vert = xp.abs(ahead) >= xp.abs(right)                                   # ties to ahead / behind
    quad = xp.where(vert, xp.where(ahead > 0, 0, 2), xp.where(right > 0, 1, 3))
    q1 = quad[..., None] == xp.arange(4)                                    # [A, A, 4]
    heard_cnt = xp.sum((far[..., None, None, None] & q1[..., :, None, None]
                        & sym[:, :, None, :, :]).astype(f32), axis=1)     # [A, 4, Bo, S]

    # ---- grid: base channels with profile groups (R4) and the radius (R5)
    m_seen = xp.asarray(sensing["species_seen"]).astype(f32)[:, None, None, :]   # [A, 1, 1, K]
    signal = at_cell[..., 0, :].astype(f32) if not parallel else xp.zeros_like(b["sig_ch"])
    parts = [b["t_onehot"], b["m_ch"] * m_seen, b["h_ch"] * g("heat"), b["blocked"], b["other"] * g("agents"),
             b["oob"], signal]
    if b["v2"] is not None:
        M = cfg.m2.n_marks
        v2 = b["v2"]
        parts += [v2[..., 0:2] * g("bonds"), v2[..., 2:4] * g("excitation"), v2[..., 4:4 + M] * g("marks")]
    grid = xp.concatenate(parts, axis=-1) * sens_f
    unseen = 1.0 - sens_f
    extra = [unseen]
    if parallel:
        extra.append(at_cell.astype(f32).reshape((A, V, V, Bo * S)) * sens_f)
    assay = sensing.get("assay")
    if assay is not None:
        a_win = xp.asarray(assay)[b["yc"], b["xc"]].astype(f32)
        a_ch = (xp.log2(1.0 + a_win) / 8.0 * b["inb_f"])[..., None] * g("assay") * sens_f
    else:
        if bool(flag_np["assay"].any()):
            raise ValueError("a profile has the assay sensor: sensing['assay'] (world-side map) is required")
        a_ch = xp.zeros_like(unseen)
    extra.append(a_ch)
    m4 = getattr(cfg, "m4", None)
    if m4 is not None:                         # contract v4 3.6 (readings R15-R18 in docs/status/EL.json)
        rec = xp.asarray(state["cell_record"]).astype(xp.int32)[b["yc"], b["xc"]]          # [A, V, V, L_rec]
        nonblank = xp.any(rec > 0, axis=-1).astype(f32)[..., None]
        extra.append(nonblank * b["inb_f"][..., None] * sens_f * g("marks"))
    grid = xp.concatenate([grid] + extra, axis=-1)

    # ---- vec (R9)
    vparts = [b["vec"]]
    compass = (d[:, None] == xp.arange(4, dtype=xp.int32)[None, :]).astype(f32) * flag["compass"][:, None]
    vparts.append(compass)
    if hear_far_on(cfg):
        vparts.append(xp.minimum(heard_cnt / 3.0, 1.0).reshape((A, 4 * Bo * S)))
    if parallel:
        own = xp.asarray(state["agent_utter"]).astype(xp.int32)            # [A, B]
    else:
        own = xp.asarray(state["agent_signal"]).astype(xp.int32)[:, None]  # [A, 1]
    own_oh = (own[..., None] == (xp.arange(S, dtype=xp.int32) + 1)).astype(f32).reshape((A, Bo * S))
    vparts.append(own_oh)
    vparts.append(xp.minimum(xp.asarray(state["agent_recv_energy"]).astype(f32) / 32.0, 1.0)[:, None])
    vparts.append(xp.minimum(xp.asarray(state["agent_recv_units"]).astype(f32) / 4.0, 1.0)[:, None])
    if m3.obs_profile_id:
        P = len(m3.profiles)
        vparts.append(xp.asarray((prof[:, None] == np.arange(P)[None, :]).astype(np.float32)))
    if m4 is not None:
        Q, L = schema.n_quantities(cfg), schema.record_len(cfg)
        rd = xp.asarray(state["agent_reading"]).astype(xp.int64)                          # [A, 2]: (q + 1, value)
        vparts.append((rd[:, 0:1] == xp.arange(Q + 2, dtype=xp.int64)[None, :]).astype(f32))   # R15
        vparts.append((rd[:, 1:2] < 0).astype(f32))                                        # R16
        mag = xp.minimum(xp.abs(rd[:, 1]), 2 ** schema.READING_BITS - 1)
        bits = (mag[:, None] // (2 ** xp.arange(schema.READING_BITS, dtype=xp.int64))[None, :]) % 2
        vparts.append(bits.astype(f32))                                                    # R17: bit b = 2^b
        ar = xp.asarray(state["agent_read"]).astype(xp.int32)                              # [A, L_rec]
        vparts.append((ar[..., None] == (xp.arange(S, dtype=xp.int32) + 1)).astype(f32).reshape((A, L * S)))  # R18
    vec = xp.concatenate(vparts, axis=-1)
    return {"grid": grid.astype(f32), "vec": vec.astype(f32)}
