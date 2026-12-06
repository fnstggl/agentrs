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


def observe(xp, cfg: WorldConfig, params_public, state, solid=None):
    """Observations of every agent slot of ONE world: {"grid": f32[A, V, V, C], "vec": f32[A, D]}."""
    _check_public(params_public)
    f32 = xp.float32
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K, S = cfg.chemistry.n_species, cfg.n_symbols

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

    grid = xp.concatenate([t_onehot, m_ch, h_ch, blocked, other, oob, sig_ch], axis=-1)
    if getattr(cfg, "m2", None) is not None:
        grid = xp.concatenate([grid, _v2_channels(xp, cfg, state, yc, xc, inb_f)], axis=-1)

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
