"""Batched multi-agent observations for v3 worlds (INTERFACE_CONTRACTS_v3 4.1-4.2), jax-only fast path.

`observe_batch(cfg, params, state)` -> {"grid": f32[B, A, V, V, C], "vec": f32[B, A, D]} for B worlds at once (every
agent slot of every world in one vectorised call), or agent-major [A, B, ...] with `agent_major=True`, the layout an
independent-learner population (one parameter set per slot, vmapped over the agent axis) consumes directly.

Layout = the base observation of `crucible6.env.observe` (v1 [+ v2] channels / vec fields, unchanged order) with the
body's sensor profile applied, then the v3 additions appended:
  grid: unseen, msg_{b}_{s} (b < B, s < S; parallel channel), assay
  vec : compass_{0..3}, heard_{q}_{b}_{s} (hear_far: q in ahead/right/behind/left), own_utter_{b}_{s}, recv_energy,
        recv_units, profile_{p} (obs_profile_id)
Profile (4.1): window cells at Chebyshev distance > radius are zero in every channel with unseen = 1; switched-off
groups are zero everywhere (heat -> heat; agents -> agent channel; bonds -> bond_fwd/bond_right; excitation ->
excited/refractory; marks -> mark_*; messages -> msg_* and heard_*); matter_k is zeroed where
profile_species_mask[p, k] == 0. Messages follow delivery (core_v2.delivery: range, line of sight, receiver profile)
of senders that spoke (agent_utter non-zero) in the end-of-tick state the observation is taken from. Ruling M14:
a heard sender appears in the grid only in a SENSED cell (inside V and within the receiver's radius); otherwise it is
counted in the heard_far quadrant summary when hear_far is on (M3Config.hear_far; auto: comm_range > view // 2 or
unlimited) and is not perceived when it is off. Hearing does not depend on sight.

STATUS: jaxb's reading of 4.2 (workstream M); the numpy reference observation is env.observe (workstream EL), which
has no v3 channels yet. When it does, this module must equal it (tests compare); until then the channel names are
listed by `obs_layout_v3` and the semantics follow the contract text.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from .. import schema
import importlib

_obs = importlib.import_module("crucible6.env.observe")      # the module (the env package re-exports the function)
from . import m3spec
from .core_v2 import delivery

F32 = jnp.float32
I32 = jnp.int32


def hear_far(cfg) -> bool:
    m3 = m3spec.m3_of(cfg)
    if m3.hear_far in (True, False):
        return bool(m3.hear_far)
    return m3.comm_range < 0 or m3.comm_range > cfg.view // 2


def obs_layout_v3(cfg) -> dict:
    """Names of the appended v3 grid channels and vec fields (after the base layout of env.observe)."""
    B, S = m3spec.bandwidth(cfg), cfg.n_symbols
    grid = ["unseen"] + [f"msg_{b}_{s}" for b in range(B) for s in range(S)] + ["assay"]
    vec = [f"compass_{d}" for d in range(4)]
    if hear_far(cfg):
        vec += [f"heard_{q}_{b}_{s}" for q in ("ahead", "right", "behind", "left") for b in range(B) for s in range(S)]
    vec += [f"own_utter_{b}_{s}" for b in range(B) for s in range(S)] + ["recv_energy", "recv_units"]
    if m3spec.m3_of(cfg).obs_profile_id:
        vec += [f"profile_{p}" for p in range(m3spec.n_profiles(cfg))]
    return {"grid": grid, "vec": vec}


def _profile_tables(cfg):
    """Static per-profile arrays: radius, group switches (heat, agents, bonds, excitation, marks, messages, compass,
    assay)."""
    m3 = m3spec.m3_of(cfg)
    rad, sw = [], []
    for pr in m3.profiles:
        r = cfg.view // 2 if pr.radius is None else min(int(pr.radius), cfg.view // 2)
        rad.append(r)
        sw.append([pr.heat, pr.agents, pr.bonds, pr.excitation, pr.marks, pr.messages, pr.compass, pr.assay])
    return jnp.asarray(rad, I32), jnp.asarray(sw, bool)


def _assay(cfg, p, matter_hwk):
    """4.3: max(0, max over valid reactions applicable to the cell's contents (reactants + catalyst) of delta_e)."""
    reac, cat, de = p["rx_reactants"], p["rx_catalyst"], p["rx_delta_e"]
    K = cfg.chemistry.n_species
    m = matter_hwk[..., None, :]                                         # [H, W, 1, K]
    ok = jnp.all(m >= reac, axis=-1) & (p["rx_valid"] != 0)              # [H, W, R]
    catv = jnp.take_along_axis(matter_hwk[..., None, :], jnp.clip(cat, 0, K - 1)[None, None, :, None], axis=-1)[..., 0]
    ok = ok & ((cat < 0) | (catv >= 1))
    return jnp.maximum(0, jnp.max(jnp.where(ok, de, 0), axis=-1, initial=0))


def _base_obs(cfg, params, state):
    """env.observe's base observation (v1 [+ v2] channels and vec, identical layout and values; tested against it),
    with the 'other agent' and signal channels looked up through an occupancy map (O(A V^2 + H W)) instead of
    env.observe's pairwise [A, V, V, A] match (O(A^2 V^2): 600-900 us/world at 64 agents, 32x32)."""
    from ..env.public import cell_solid
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K, S = cfg.chemistry.n_species, cfg.n_symbols
    terrain, matter, heat = state["cell_terrain"], state["cell_matter"], state["cell_heat"]
    alive = state["agent_alive"] > 0
    pos = state["agent_pos"].astype(I32)
    y, x = _obs.window_coords(jnp, cfg, pos, state["agent_dir"])
    inb = (y >= 0) & (y < H) & (x >= 0) & (x < W)
    yc, xc = jnp.clip(y, 0, H - 1), jnp.clip(x, 0, W - 1)
    inb_f = inb.astype(F32)
    t_win = terrain[yc, xc]
    t_onehot = (t_win[..., None] == jnp.arange(schema.N_TERRAIN, dtype=t_win.dtype)).astype(F32) * inb_f[..., None]
    m_ch = jnp.log2(1.0 + matter[yc, xc].astype(F32)) / 8.0 * inb_f[..., None]
    h_ch = (jnp.log2(1.0 + heat[yc, xc].astype(F32)) / 16.0 * inb_f)[..., None]
    solid = cell_solid(jnp, cfg, params, state)
    blocked = ((jnp.asarray(solid)[yc, xc] > 0) & inb).astype(F32)[..., None]
    occ = jnp.full(H * W, -1, I32).at[pos[:, 0] * W + pos[:, 1]].max(jnp.where(alive, jnp.arange(A, dtype=I32), -1))
    who = jnp.where(inb, occ[yc * W + xc], -1)                                       # [A, V, V]
    other = ((who >= 0) & (who != jnp.arange(A, dtype=I32)[:, None, None])).astype(F32)[..., None]
    sig = state["agent_signal"]
    sig_onehot = (sig[:, None] == (jnp.arange(S, dtype=sig.dtype) + 1)[None, :]).astype(F32)   # [A, S]
    sig_ch = jnp.where((who >= 0)[..., None], sig_onehot[jnp.clip(who, 0, A - 1)], 0.0)
    oob = (1.0 - inb_f)[..., None]
    grid = jnp.concatenate([t_onehot, m_ch, h_ch, blocked, other, oob, sig_ch], axis=-1)
    if getattr(cfg, "m2", None) is not None:
        grid = jnp.concatenate([grid, _obs._v2_channels(jnp, cfg, state, yc, xc, inb_f)], axis=-1)
    carry = state["agent_carry"].astype(F32)
    energy = state["agent_energy"].astype(F32)[:, None] / 1000.0
    den = jnp.clip(state["agent_last_denergy"].astype(F32) / 32.0, -1.0, 1.0)[:, None]
    last_ok = state["agent_last_ok"].astype(F32)[:, None]
    py, px = jnp.clip(pos[:, 0], 0, H - 1), jnp.clip(pos[:, 1], 0, W - 1)
    heat_here = (jnp.log2(1.0 + heat[py, px].astype(F32)) / 16.0)[:, None]
    cap = float(cfg.carry_cap)
    la = state["agent_last_action"]
    la_onehot = (la[:, None] == jnp.arange(schema.n_actions(cfg), dtype=la.dtype)[None, :]).astype(F32)
    vec = jnp.concatenate([energy, den, last_ok, heat_here, jnp.sum(carry, axis=-1, keepdims=True) / cap,
                           carry / cap, la_onehot], axis=-1)
    return {"grid": grid, "vec": vec}


def observe_one(cfg, params, state):
    """All agent slots of ONE v3 world: {"grid": f32[A, V, V, C], "vec": f32[A, D]} (vmap over worlds outside)."""
    m3 = m3spec.m3_of(cfg)
    A, V, S, K = cfg.n_agents, cfg.view, cfg.n_symbols, cfg.chemistry.n_species
    Bw = m3spec.bandwidth(cfg)
    c = V // 2
    base = _base_obs(cfg, params, state)
    grid, vec = base["grid"], base["vec"]
    prof = params["agent_profile"]
    rad, sw = _profile_tables(cfg)
    r = rad[prof]                                                        # [A]
    s_on = sw[prof]                                                      # [A, 8]
    ii = jnp.abs(jnp.arange(V) - c)
    cheb = jnp.maximum(ii[:, None], ii[None, :])                         # [V, V]
    unseen = cheb[None] > r[:, None, None]                               # [A, V, V]

    # channel switches of the base layout (env.observe order): terrain(3), matter(K), heat, blocked, agent, oob,
    # signal(S) [+ v2: bond_fwd, bond_right, excited, refractory, mark_1..M]
    C0 = grid.shape[-1]
    keep = jnp.ones((A, C0), bool)
    keep = keep.at[:, 3:3 + K].set(params["profile_species_mask"][prof] != 0)
    keep = keep.at[:, 3 + K].set(s_on[:, 0])                             # heat
    keep = keep.at[:, 3 + K + 2].set(s_on[:, 1])                         # agent
    if getattr(cfg, "m2", None) is not None:
        b0 = 3 + K + 4 + S
        keep = keep.at[:, b0:b0 + 2].set(s_on[:, 2:3])                   # bonds
        keep = keep.at[:, b0 + 2:b0 + 4].set(s_on[:, 3:4])               # excitation
        keep = keep.at[:, b0 + 4:].set(s_on[:, 4:5])                     # marks
    grid = jnp.where(unseen[..., None], 0.0, grid * keep[:, None, None, :].astype(F32))

    # messages heard (end-of-tick state): receiver-major heard[j, i] & sender spoke
    pos = state["agent_pos"].astype(I32)
    alive = state["agent_alive"] != 0
    heard = delivery(cfg, params, state["cell_terrain"], pos, alive)    # [recv, send]
    utt = state["agent_utter"].astype(I32)                               # [A, Bw]
    spoke = alive & jnp.any(utt > 0, axis=1) if Bw else alive & (state["agent_signal"] > 0)
    heard = heard & spoke[None, :] & s_on[:, 5][:, None]
    onehot = (utt[:, :, None] == (jnp.arange(S, dtype=I32) + 1)[None, None, :]).reshape(A, Bw * S).astype(F32)
    y, x = _obs.window_coords(jnp, cfg, pos, state["agent_dir"])        # [A, V, V]
    H, W = cfg.height, cfg.width
    # who stands in each window cell: an occupancy map (alive agents are on distinct cells) instead of an [A, V, V, A]
    # pairwise match, O(A V^2 + H W) rather than O(A^2 V^2)
    occ = jnp.full(H * W, -1, I32).at[pos[:, 0] * W + pos[:, 1]].max(jnp.where(alive, jnp.arange(A, dtype=I32), -1))
    inb_w = (y >= 0) & (y < H) & (x >= 0) & (x < W)
    who = jnp.where(inb_w, occ[jnp.clip(y, 0, H - 1) * W + jnp.clip(x, 0, W - 1)], -1)        # [A, V, V]
    snd = jnp.clip(who, 0, A - 1)
    hit = (who >= 0) & jnp.take_along_axis(heard, snd.reshape(A, V * V), axis=1).reshape(A, V, V)
    msg = jnp.where((hit & ~unseen)[..., None], onehot[snd], 0.0)                              # [A, V, V, Bw*S]
    # assay (4.3), only for assay bodies, inside the radius
    matter_hwk = state["cell_matter"]
    a_cell = _assay(cfg, params, matter_hwk)                             # [H, W]
    inb = (y >= 0) & (y < H) & (x >= 0) & (x < W)
    a_win = a_cell[jnp.clip(y, 0, H - 1), jnp.clip(x, 0, W - 1)]
    assay = jnp.where(inb & ~unseen & s_on[:, 7][:, None, None], jnp.log2(1.0 + a_win.astype(F32)) / 8.0, 0.0)
    grid = jnp.concatenate([grid, unseen[..., None].astype(F32), msg, assay[..., None]], axis=-1)

    # vec additions
    d = state["agent_dir"].astype(I32)
    compass = ((d[:, None] == jnp.arange(4)[None, :]) & s_on[:, 6][:, None]).astype(F32)
    parts = [vec, compass]          # the base vec's last-action one-hot already spans schema.n_actions (v3 ids)
    if hear_far(cfg):
        dirs = jnp.asarray(schema.DIRS, I32)
        fwd, rgt = dirs[d], dirs[(d + 1) % 4]                            # [A, 2]
        dy = pos[None, :, 0] - pos[:, None, 0]                           # [recv, send]
        dx = pos[None, :, 1] - pos[:, None, 1]
        ahead = dy * fwd[:, None, 0] + dx * fwd[:, None, 1]
        right = dy * rgt[:, None, 0] + dx * rgt[:, None, 1]
        # ruling M14: a heard sender in a cell the receiver does not SENSE (outside V, or inside V beyond the
        # profile radius r_p, i.e. unseen) goes to the quadrant summary; senders in sensed cells are in the grid
        far = heard & (jnp.maximum(jnp.abs(dy), jnp.abs(dx)) > r[:, None])
        q = jnp.where(jnp.abs(ahead) >= jnp.abs(right), jnp.where(ahead > 0, 0, 2), jnp.where(right > 0, 1, 3))
        qh = (q[..., None] == jnp.arange(4)[None, None, :]) & far[..., None]           # [recv, send, 4]
        counts = jnp.einsum("jiq,ic->jqc", qh.astype(F32), onehot)                       # [recv, 4, Bw*S]
        parts.append(jnp.minimum(counts / 3.0, 1.0).reshape(A, 4 * Bw * S))
    own = onehot
    parts += [own, jnp.minimum(state["agent_recv_energy"].astype(F32) / 32.0, 1.0)[:, None],
              jnp.minimum(state["agent_recv_units"].astype(F32) / 4.0, 1.0)[:, None]]
    if m3.obs_profile_id:
        parts.append((prof[:, None] == jnp.arange(m3spec.n_profiles(cfg))[None, :]).astype(F32))
    return {"grid": grid.astype(F32), "vec": jnp.concatenate(parts, axis=-1).astype(F32)}


@functools.partial(jax.jit, static_argnums=0, static_argnames=("agent_major",))
def observe_batch(cfg, params, state, agent_major: bool = False):
    """Observations of every agent slot of B worlds (params/state with a leading world axis, jaxb layout).
    agent_major=False: grid [B, A, V, V, C], vec [B, A, D]; True: [A, B, ...] (independent learners: per-slot
    parameters vmapped over axis 0)."""
    out = jax.vmap(lambda p, s: observe_one(cfg, p, s))(params, state)
    if agent_major:
        out = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), out)
    return out
