"""Batched JAX transition function (INTERFACE_CONTRACTS 3.1 / 3.2), bit-identical to the reference backend.

Layout: see `layout.py` (state = schema fields; params = schema fields padded to cfg maxima + rx_valid/src_valid).
Structure (per world; `batch_step` vmaps over a leading world axis):

  1 basal upkeep          vectorised over agents (scatter-add into heat)
  2 agent actions         lax.scan over the agents in rng.agent_order (earlier agents' effects are visible to later
                          ones); every action type is evaluated branch-free and selected with masks
  3-4 signals, deaths     vectorised over agents
  5 environment           vectorised over cells; spontaneous reactions are a lax.scan over reaction index r with all
                          cells updated at once (each reaction applies at most once per cell, in index order)
  6 bookkeeping

Integer exactness: grid fields stay int32. Products that could exceed int32 are computed without overflow:
`(|d| * g) >> s` uses the exact decomposition `(|d| >> s) * g + (((|d| & (2**s - 1)) * g) >> s)` (equal to the
mathematical value for 0 <= |d| < 2**31 and (|d| >> s) * g < 2**31); the solidity mass `matter . species_mass` and all
ledger sums are computed in int64.
"""
from __future__ import annotations

import functools

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from .. import rng, schema  # noqa: E402
from ..config import WorldConfig  # noqa: E402

I32 = jnp.int32
I64 = jnp.int64
ROCK = schema.TERRAIN_ROCK

# Contract issue CI-1 (docs/status/M.json): 3.1 step 5.2 credits source emissions to ledger_atoms_in only, which
# contradicts the 3.4 energy identity (an emitted unit carries species_mu of chemical energy). The reference backend
# resolves it by adding species_mu[species] to ledger_energy_in and events["energy_in"] (CD clarification C1);
# jaxb follows ref (bit-equivalence) pending the lead's decision. The contract oracle reads the same switch.
SOURCE_MU_TO_ENERGY_LEDGER = True


def _mulshift(ad, g, s: int):
    """floor(ad * g / 2**s) for int32 ad >= 0, g >= 0, exact without forming ad * g."""
    if s == 0:
        return ad * g
    return (ad >> s) * g + (((ad & ((1 << s) - 1)) * g) >> s)


def _edge_flow(a, b, g, s: int):
    """Flow a -> b = sign(d) * ((|d| * g) >> s) with d = a - b (int32, exact)."""
    d = a - b
    return jnp.sign(d) * _mulshift(jnp.abs(d), g, s)


def _apply_edge_flows(fh, fv, pad_trailing=()):
    """Net change per cell from horizontal flows fh[y, x] (x -> x+1) and vertical flows fv[y, x] (y -> y+1)."""
    z = [(0, 0)] * len(pad_trailing)
    dh = jnp.pad(-fh, [(0, 0), (0, 1)] + z) + jnp.pad(fh, [(0, 0), (1, 0)] + z)
    dv = jnp.pad(-fv, [(0, 1), (0, 0)] + z) + jnp.pad(fv, [(1, 0), (0, 0)] + z)
    return dh + dv


def _step_impl(cfg: WorldConfig, p: dict, s: dict, actions):
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K = cfg.chemistry.n_species
    n_act = schema.n_actions(cfg)
    a_react, a_heat, a_emit0 = schema.a_react(cfg), schema.a_heat(cfg), schema.a_emit(cfg, 0)

    t = s["tick"]
    terrain = s["cell_terrain"]
    matter = s["cell_matter"]
    heat = s["cell_heat"]
    alive = s["agent_alive"]
    alive_b = alive != 0
    energy_start = s["agent_energy"]
    actions = jnp.asarray(actions).astype(I32)

    # ---------------------------------------------------------------- 1. basal upkeep
    pos = s["agent_pos"]
    c = jnp.where(alive_b, jnp.minimum(I32(cfg.basal_cost), energy_start), 0).astype(I32)
    energy = energy_start - c
    heat = heat.at[pos[:, 0], pos[:, 1]].add(c)

    # ---------------------------------------------------------------- 2. agent actions (sequential, rng order)
    order = rng.agent_order(jnp, p["seed"], t, A)
    cost_table = jnp.asarray(schema.action_cost_table(cfg), I32)
    dy_tab = jnp.asarray([d[0] for d in schema.DIRS], I32)
    dx_tab = jnp.asarray([d[1] for d in schema.DIRS], I32)
    mass64 = p["species_mass"].astype(I64)
    reac = p["rx_reactants"]
    prod = p["rx_products"]
    cat = p["rx_catalyst"]
    has_cat = cat >= 0
    cat_c = jnp.clip(cat, 0, K - 1)
    de = p["rx_delta_e"]
    rx_valid = p["rx_valid"] != 0
    rx_delta = prod - reac
    R = reac.shape[0]
    slots = jnp.arange(A, dtype=I32)

    def agent_body(carry, i):
        heat, matter, pos, dirs, energy, cr, sig, last_a, last_ok, ok_ev, rxa = carry
        a = actions[i]
        al = alive_b[i]
        e0 = energy[i]
        y, x = pos[i, 0], pos[i, 1]
        d = dirs[i]
        cost = cost_table[jnp.clip(a, 0, n_act - 1)]
        pay = al & (e0 >= cost)
        e1 = jnp.where(pay, e0 - cost, e0)
        hp = jnp.where(pay, cost, 0)                       # heat added at the agent's cell

        fy = y + dy_tab[d]
        fx = x + dx_tab[d]
        inb = (fy >= 0) & (fy < H) & (fx >= 0) & (fx < W)
        fyc = jnp.clip(fy, 0, H - 1)
        fxc = jnp.clip(fx, 0, W - 1)
        notrock = terrain[fyc, fxc] != ROCK
        mf = matter[fyc, fxc]
        solid = (~notrock) | (jnp.sum(mf.astype(I64) * mass64) >= cfg.solid_mass)
        occ = jnp.any(alive_b & (slots != i) & (pos[:, 0] == fy) & (pos[:, 1] == fx))
        ci = cr[i]

        is_move = a == schema.A_MOVE
        is_tl = a == schema.A_TURN_L
        is_tr = a == schema.A_TURN_R
        is_grasp = (a >= 4) & (a < 4 + K)
        is_rel = (a >= 4 + K) & (a < 4 + 2 * K)
        is_react = a == a_react
        is_heat = a == a_heat
        is_emit = a >= a_emit0

        # MOVE
        ok_move = inb & (~solid) & (~occ)
        # GRASP(k)
        kg = jnp.clip(a - 4, 0, K - 1)
        n_g = jnp.minimum(jnp.minimum(I32(cfg.grasp_units), mf[kg]), cfg.carry_cap - jnp.sum(ci, dtype=I32))
        ok_grasp = inb & notrock & (n_g > 0)
        # RELEASE(k)
        kr = jnp.clip(a - 4 - K, 0, K - 1)
        n_r = jnp.minimum(I32(cfg.grasp_units), ci[kr])
        ok_rel = inb & notrock & (~occ) & (n_r > 0)
        # REACT: first reaction in index order that is feasible against the pre-reaction carry/energy
        feas = (rx_valid & jnp.all(ci[None, :] >= reac, axis=1) & ((~has_cat) | (ci[cat_c] >= 1))
                & (e1 + de >= 0))
        ok_react = jnp.any(feas)
        r_star = jnp.argmax(feas)
        # APPLY_HEAT
        n_h = jnp.minimum(I32(cfg.heat_units), e1)
        ok_heat = inb & notrock & (n_h > 0)

        ok = jnp.select([is_move, is_grasp, is_rel, is_react, is_heat], [ok_move, ok_grasp, ok_rel, ok_react, ok_heat],
                        default=True)
        eff = pay & ok
        e_move = eff & is_move
        e_grasp = eff & is_grasp
        e_rel = eff & is_rel
        e_react = eff & is_react
        e_heat = eff & is_heat

        # energy (REACT: cap after the reaction; the excess is released as heat at the agent's cell)
        e2 = e1 + jnp.where(e_react, de[r_star], 0) - jnp.where(e_heat, n_h, 0)
        excess = jnp.where(pay & is_react, jnp.maximum(e2 - cfg.agent_energy_cap, 0), 0)
        e2 = e2 - excess
        hp = hp + excess

        kvec = jnp.arange(K, dtype=I32)
        dm = (jnp.where(e_rel & (kvec == kr), n_r, 0) - jnp.where(e_grasp & (kvec == kg), n_g, 0)).astype(I32)
        ci2 = ci - dm + jnp.where(e_react, rx_delta[r_star], 0)

        heat = heat.at[y, x].add(hp)
        heat = heat.at[fyc, fxc].add(jnp.where(e_heat, n_h, 0))
        matter = matter.at[fyc, fxc].add(dm)
        new_pos = jnp.where(e_move, jnp.stack([fy, fx]), pos[i])
        pos = pos.at[i].set(new_pos)
        nd = jnp.where(pay & is_tl, (d + 3) % 4, jnp.where(pay & is_tr, (d + 1) % 4, d))
        dirs = dirs.at[i].set(nd)
        energy = energy.at[i].set(e2)
        cr = cr.at[i].set(ci2)
        sig = sig.at[i].set(jnp.where(pay & is_emit, a - a_emit0 + 1, 0))
        last_a = last_a.at[i].set(jnp.where(al, a, last_a[i]))
        last_ok = last_ok.at[i].set(jnp.where(al, eff.astype(I32), last_ok[i]))
        ok_ev = ok_ev.at[i].set(eff.astype(I32))
        rxa = rxa.at[r_star].add(e_react.astype(I32))
        return (heat, matter, pos, dirs, energy, cr, sig, last_a, last_ok, ok_ev, rxa), None

    init = (heat, matter, pos, s["agent_dir"], energy, s["agent_carry"], jnp.zeros(A, I32),
            s["agent_last_action"], s["agent_last_ok"], jnp.zeros(A, I32), jnp.zeros(R, I32))
    (heat, matter, pos, dirs, energy, carry, sig, last_a, last_ok, ok_ev, rxa), _ = lax.scan(agent_body, init, order)

    # ---------------------------------------------------------------- 3. signals; 4. deaths
    died = alive_b & (energy == 0)
    drop = jnp.where(died[:, None], carry, 0)
    matter = matter.at[pos[:, 0], pos[:, 1]].add(drop)
    carry = jnp.where(died[:, None], 0, carry)
    alive_new = jnp.where(died, 0, alive).astype(I32)

    # ---------------------------------------------------------------- 5. environment processes
    notrock_c = terrain != ROCK
    # 5.1 sunlight
    heat = heat + p["sun"]
    energy_in = jnp.sum(p["sun"].astype(I64))
    # 5.2 sources
    sy, sx, sk = p["src_y"], p["src_x"], p["src_species"]
    fire = ((p["src_valid"] != 0) & ((t + p["src_phase"].astype(I64)) % p["src_period"].astype(I64) == 0)
            & (terrain[sy, sx] != ROCK))
    matter = matter.at[sy, sx, sk].add(fire.astype(I32))
    atoms_in = jnp.sum(jnp.where(fire[:, None], p["species_comp"][sk].astype(I64), 0), axis=0)
    if SOURCE_MU_TO_ENERGY_LEDGER:
        energy_in = energy_in + jnp.sum(jnp.where(fire, p["species_mu"][sk].astype(I64), 0))

    # 5.3 spontaneous reactions: index order, each at most once per cell, all cells at once
    def rx_body(carry, r):
        matter, heat = carry
        reac_r, delta_r, act_r, cat_r, hc_r, de_r, ok_r = r
        catv = lax.dynamic_index_in_dim(matter, cat_r, axis=2, keepdims=False)
        cond = (notrock_c & ok_r & jnp.all(matter >= reac_r, axis=-1) & ((~hc_r) | (catv >= 1))
                & (heat >= act_r) & (heat + de_r >= 0))
        matter = matter + jnp.where(cond[..., None], delta_r, 0)
        heat = heat + jnp.where(cond, de_r, 0)
        return (matter, heat), jnp.sum(cond, dtype=I32)

    (matter, heat), rx_cell = lax.scan(
        rx_body, (matter, heat), (reac, rx_delta, p["rx_activation"], cat_c, has_cat, de, rx_valid))

    # 5.4 heat diffusion (simultaneous, pre-diffusion field)
    gc = jnp.minimum(16, p["terrain_cond"][terrain]
                     + jnp.sum(p["species_cond"] * jnp.minimum(matter, 3), axis=-1, dtype=I32))
    gh = jnp.minimum(gc[:, :-1], gc[:, 1:])
    gv = jnp.minimum(gc[:-1, :], gc[1:, :])
    fh = _edge_flow(heat[:, :-1], heat[:, 1:], gh, cfg.cond_shift)
    fv = _edge_flow(heat[:-1, :], heat[1:, :], gv, cfg.cond_shift)
    heat = heat + _apply_edge_flows(fh, fv)

    # 5.5 mobile matter (per species, edges between two non-ROCK cells)
    mob = p["species_mobility"]
    eh = (notrock_c[:, :-1] & notrock_c[:, 1:])[..., None]
    ev = (notrock_c[:-1, :] & notrock_c[1:, :])[..., None]
    mh = jnp.where(eh, _edge_flow(matter[:, :-1], matter[:, 1:], mob, cfg.mobility_shift), 0)
    mv = jnp.where(ev, _edge_flow(matter[:-1, :], matter[1:, :], mob, cfg.mobility_shift), 0)
    matter = matter + _apply_edge_flows(mh, mv, pad_trailing=(K,))

    # 5.6 radiation
    loss = heat >> cfg.rad_shift
    heat = heat - loss
    energy_out = jnp.sum(loss.astype(I64))

    # ---------------------------------------------------------------- 6. bookkeeping
    alive_end = alive_new != 0
    out = {
        "tick": t + 1,
        "cell_terrain": terrain,
        "cell_matter": matter,
        "cell_heat": heat,
        "agent_alive": alive_new,
        "agent_pos": pos,
        "agent_dir": dirs,
        "agent_energy": energy,
        "agent_carry": carry,
        "agent_signal": sig,
        "agent_last_action": last_a,
        "agent_last_ok": last_ok,
        "agent_last_denergy": jnp.where(alive_end, energy - energy_start, 0).astype(I32),
        "agent_age": s["agent_age"] + alive_end.astype(I32),
        "ledger_energy_in": s["ledger_energy_in"] + energy_in,
        "ledger_energy_out": s["ledger_energy_out"] + energy_out,
        "ledger_atoms_in": s["ledger_atoms_in"] + atoms_in,
        "ledger_atoms_out": s["ledger_atoms_out"],
    }
    events = {
        "actions": actions,
        "ok": ok_ev,
        "died": died.astype(I32),
        "rx_cell_count": rx_cell,
        "rx_agent_count": rxa,
        "energy_in": energy_in,
        "energy_out": energy_out,
        "atoms_in": atoms_in,
    }
    return out, events


# ---------------------------------------------------------------- public, jit-compiled entry points
@functools.partial(jax.jit, static_argnums=0)
def step(cfg: WorldConfig, params: dict, state: dict, actions):
    """One tick of one world: (state, events). `cfg` is static; params in the jaxb layout (layout.to_jax)."""
    return _step_impl(cfg, params, state, actions)


@functools.partial(jax.jit, static_argnums=0)
def batch_step(cfg: WorldConfig, params: dict, state: dict, actions):
    """One tick of B worlds: every params/state field and `actions` carry a leading world axis of length B."""
    return jax.vmap(lambda p, s, a: _step_impl(cfg, p, s, a))(params, state, actions)


@functools.partial(jax.jit, static_argnums=0, static_argnames=("keep_events",))
def rollout(cfg: WorldConfig, params: dict, state: dict, actions_seq, keep_events: bool = True):
    """T ticks of one world via lax.scan. actions_seq: int32[T, A]. Returns (final state, events stacked [T, ...]
    or None when keep_events=False)."""
    def body(st, a):
        st2, ev = _step_impl(cfg, params, st, a)
        return st2, (ev if keep_events else None)
    return lax.scan(body, state, actions_seq)


@functools.partial(jax.jit, static_argnums=0, static_argnames=("keep_events",))
def batch_rollout(cfg: WorldConfig, params: dict, state: dict, actions_seq, keep_events: bool = True):
    """T ticks of B worlds. actions_seq is time-major int32[T, B, A]; events come back as [T, B, ...]."""
    vstep = jax.vmap(lambda p, s, a: _step_impl(cfg, p, s, a))

    def body(st, a):
        st2, ev = vstep(params, st, a)
        return st2, (ev if keep_events else None)
    return lax.scan(body, state, actions_seq)
