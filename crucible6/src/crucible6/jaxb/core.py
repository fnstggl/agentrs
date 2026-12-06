"""Batched JAX transition function (INTERFACE_CONTRACTS 3.1 / 3.2), bit-identical to the reference backend.

Layout: see `layout.py` (state = schema fields; params = schema fields padded to cfg maxima + rx_valid/src_valid).
Internally `cell_matter` is held as K planes [K, H, W] (species-major) so that every per-cell rule is plain
elementwise arithmetic on contiguous planes; `step` / `batch_step` transpose at entry and exit, `rollout` /
`batch_rollout` only once around the whole lax.scan.

Structure (per world; the batched entry points vmap over a leading world axis):

  1 basal upkeep          vectorised over agents (scatter-add into heat)
  2 agent actions         lax.scan over the agents in rng.agent_order (earlier agents' effects are visible to later
                          ones); every action type is evaluated branch-free and committed with masks
  3-4 signals, deaths     vectorised over agents
  5 environment           vectorised over cells. Spontaneous reactions run r = 0..R-1 in order over all cells at once
                          (each reaction applies at most once per cell); the loop over r is unrolled (R <=
                          RX_UNROLL_MAX) so XLA fuses the R sequential reactions into one pass over the cells, the
                          condition `matter >= reactants` is an AND over K planes and the catalyst plane is chosen by
                          selects (no gathers)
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
RX_UNROLL_MAX = 32          # reactions are unrolled up to this R_max, scanned beyond it (compile time)



def _mulshift(ad, g, s: int):
    """floor(ad * g / 2**s) for int32 ad >= 0, g >= 0, exact without forming ad * g."""
    if s == 0:
        return ad * g
    return (ad >> s) * g + (((ad & ((1 << s) - 1)) * g) >> s)


def _edge_flow(a, b, g, s: int):
    """Flow a -> b = sign(d) * ((|d| * g) >> s) with d = a - b (int32, exact)."""
    d = a - b
    return jnp.sign(d) * _mulshift(jnp.abs(d), g, s)


def _net_change(fh, fv):
    """Net change per cell (last two axes = y, x) from flows fh[.., y, x] (x -> x+1) and fv[.., y, x] (y -> y+1)."""
    fh, fv = lax.optimization_barrier((fh, fv))        # each flow feeds two cells: compute it once
    lead = [(0, 0)] * (fh.ndim - 2)
    dh = jnp.pad(-fh, lead + [(0, 0), (0, 1)]) + jnp.pad(fh, lead + [(0, 0), (1, 0)])
    dv = jnp.pad(-fv, lead + [(0, 1), (0, 0)]) + jnp.pad(fv, lead + [(1, 0), (0, 0)])
    return dh + dv


def _to_internal(s: dict) -> dict:
    s = dict(s)
    s["cell_matter"] = jnp.moveaxis(s["cell_matter"], -1, -3)        # [.., H, W, K] -> [.., K, H, W]
    return s


def _from_internal(s: dict) -> dict:
    s = dict(s)
    s["cell_matter"] = jnp.moveaxis(s["cell_matter"], -3, -1)
    return s


def _step_internal(cfg: WorldConfig, p: dict, s: dict, actions):
    """One tick of one world on the internal layout (cell_matter as [K, H, W])."""
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K = cfg.chemistry.n_species
    n_act = schema.n_actions(cfg)
    a_react, a_heat, a_emit0 = schema.a_react(cfg), schema.a_heat(cfg), schema.a_emit(cfg, 0)

    t = s["tick"]
    terrain = s["cell_terrain"]
    matter = s["cell_matter"]                                         # [K, H, W]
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
    act = p["rx_activation"]
    rx_valid = p["rx_valid"] != 0
    rx_delta = prod - reac
    R = reac.shape[0]
    slots = jnp.arange(A, dtype=I32)
    kvec = jnp.arange(K, dtype=I32)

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
        mf = matter[:, fyc, fxc]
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
        if R:
            feas = (rx_valid & jnp.all(ci[None, :] >= reac, axis=1) & ((~has_cat) | (ci[cat_c] >= 1))
                    & (e1 + de >= 0))
            ok_react = jnp.any(feas)
            r_star = jnp.argmax(feas)
            de_star, delta_star = de[r_star], rx_delta[r_star]
        else:                                              # R_max = 0: REACT always fails
            ok_react = jnp.zeros((), bool)
            r_star, de_star, delta_star = 0, I32(0), jnp.zeros(K, I32)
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
        e2 = e1 + jnp.where(e_react, de_star, 0) - jnp.where(e_heat, n_h, 0)
        excess = jnp.where(pay & is_react, jnp.maximum(e2 - cfg.agent_energy_cap, 0), 0)
        e2 = e2 - excess
        hp = hp + excess

        dm = (jnp.where(e_rel & (kvec == kr), n_r, 0) - jnp.where(e_grasp & (kvec == kg), n_g, 0)).astype(I32)
        ci2 = ci - dm + jnp.where(e_react, delta_star, 0)

        heat = heat.at[y, x].add(hp)
        heat = heat.at[fyc, fxc].add(jnp.where(e_heat, n_h, 0))
        matter = matter.at[:, fyc, fxc].add(dm)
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
        if R:
            rxa = rxa.at[r_star].add(e_react.astype(I32))
        return (heat, matter, pos, dirs, energy, cr, sig, last_a, last_ok, ok_ev, rxa), None

    init = (heat, matter, pos, s["agent_dir"], energy, s["agent_carry"], jnp.zeros(A, I32),
            s["agent_last_action"], s["agent_last_ok"], jnp.zeros(A, I32), jnp.zeros(R, I32))
    (heat, matter, pos, dirs, energy, carry, sig, last_a, last_ok, ok_ev, rxa), _ = lax.scan(agent_body, init, order)

    # ---------------------------------------------------------------- 3. signals; 4. deaths
    died = alive_b & (energy == 0)
    drop = jnp.where(died[:, None], carry, 0)
    matter = matter.at[:, pos[:, 0], pos[:, 1]].add(drop.T)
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
    matter = matter.at[sk, sy, sx].add(fire.astype(I32))
    atoms_in = jnp.sum(jnp.where(fire[:, None], p["species_comp"][sk].astype(I64), 0), axis=0)
    energy_in = energy_in + jnp.sum(jnp.where(fire, p["species_mu"][sk].astype(I64), 0))      # [v1.1] C1

    # 5.3 spontaneous reactions: index order, each at most once per cell, all cells at once
    def rx_one(matter, heat, reac_r, delta_r, act_r, cat_r, hc_r, de_r, ok_r):
        cond = notrock_c & ok_r & (heat >= act_r) & (heat + de_r >= 0)
        catv = matter[0]
        for k in range(K):
            cond = cond & (matter[k] >= reac_r[k])
            if k:
                catv = jnp.where(cat_r == k, matter[k], catv)
        cond = cond & ((~hc_r) | (catv >= 1))
        # materialise the condition once: without the barrier XLA re-derives it inside every consumer fusion (K
        # times per cell for the matter update, compounding across unrolled reactions): ~3-10x slower
        cond = lax.optimization_barrier(cond)
        matter = matter + jnp.where(cond[None], delta_r[:, None, None], 0)
        heat = heat + jnp.where(cond, de_r, 0)
        matter, heat = lax.optimization_barrier((matter, heat))
        return matter, heat, jnp.sum(cond, dtype=I32)

    rx_args = (reac, rx_delta, act, cat_c, has_cat, de, rx_valid)
    if R <= RX_UNROLL_MAX:
        counts = []
        for r in range(R):
            matter, heat, n = rx_one(matter, heat, *(a_[r] for a_ in rx_args))
            counts.append(n)
        rx_cell = jnp.stack(counts) if R else jnp.zeros(0, I32)
    else:
        def rx_body(mh, r_args):
            m, h, n = rx_one(*mh, *r_args)
            return (m, h), n
        (matter, heat), rx_cell = lax.scan(rx_body, (matter, heat), rx_args)

    # 5.4 heat diffusion (simultaneous, pre-diffusion field)
    gc = jnp.minimum(16, p["terrain_cond"][terrain]
                     + jnp.sum(p["species_cond"][:, None, None] * jnp.minimum(matter, 3), axis=0, dtype=I32))
    gh = jnp.minimum(gc[:, :-1], gc[:, 1:])
    gv = jnp.minimum(gc[:-1, :], gc[1:, :])
    fh = _edge_flow(heat[:, :-1], heat[:, 1:], gh, cfg.cond_shift)
    fv = _edge_flow(heat[:-1, :], heat[1:, :], gv, cfg.cond_shift)
    heat = heat + _net_change(fh, fv)

    # 5.5 mobile matter (per species plane, edges between two non-ROCK cells)
    mob = p["species_mobility"][:, None, None]
    eh = notrock_c[:, :-1] & notrock_c[:, 1:]
    ev = notrock_c[:-1, :] & notrock_c[1:, :]
    mh = jnp.where(eh[None], _edge_flow(matter[:, :, :-1], matter[:, :, 1:], mob, cfg.mobility_shift), 0)
    mv = jnp.where(ev[None], _edge_flow(matter[:, :-1, :], matter[:, 1:, :], mob, cfg.mobility_shift), 0)
    matter = matter + _net_change(mh, mv)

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
        "agent_last_denergy": jnp.where(alive_b, energy - energy_start, 0).astype(I32),     # [v1.1] C4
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


def _fns(cfg):
    """(step_internal, to_internal, from_internal) for the world's schema version; static, so v1 worlds trace exactly
    the v1 program (contract v2 section 0: m2 = None is a v1 world) and v2 worlds the v2 program (v3 section 0)."""
    if getattr(cfg, "m2", None) is None and getattr(cfg, "m3", None) is None:
        return _step_internal, _to_internal, _from_internal
    from . import core_v2
    core_v2.check_supported(cfg)
    return core_v2._step_internal_v2, core_v2.to_internal, core_v2.from_internal


def _call(stepi, cfg, p, s, a, u):
    """utter (contract v3 parallel channel) is passed only when given, so v1/v2 calls are unchanged."""
    return stepi(cfg, p, s, a) if u is None else stepi(cfg, p, s, a, u)


def _step_impl(cfg: WorldConfig, p: dict, s: dict, actions, utter=None):
    """One tick of one world on the schema layout."""
    stepi, to_i, from_i = _fns(cfg)
    out, ev = _call(stepi, cfg, p, to_i(s), actions, utter)
    return from_i(out), ev


# ---------------------------------------------------------------- public, jit-compiled entry points
@functools.partial(jax.jit, static_argnums=0)
def step(cfg: WorldConfig, params: dict, state: dict, actions, utter=None):
    """One tick of one world: (state, events). `cfg` is static; params in the jaxb layout (layout.to_jax).
    utter: contract v3 parallel channel, int32[A, B] (None = silent); None for v1/v2 worlds."""
    return _step_impl(cfg, params, state, actions, utter)


AUTO_CHUNK_WORLDS = 4          # chunk="auto", when it chunks: worlds per sequential group (measured best, run3)
AUTO_CHUNK_MIN_CELLS = 65536   # chunk="auto" chunks only if one device's batch holds at least this many cells


def _chunk_size(B: int, chunk, cfg: WorldConfig, n_devices: int | None = None) -> int:
    """Worlds per sequential group: the largest divisor of B that is <= chunk; None or >= B: no chunking. B is the
    batch one device processes (inside shard_map/pmap: the per-device shard).

    "auto" chunks only where it measurably helped (review finding C6-M-1; bench/results/jaxb_20261206_run3_chunks.json,
    chunk none/auto/1/4 timed interleaved per (config, B, mode), all agents alive):
      * never on a single XLA device: XLA spreads each large op over its intra-op threads; explicit chunks of 1 or 4
        worlds were 1.4-2.4x SLOWER there (the reviewer measured 0.51x with the old always-chunk rule);
      * with several host devices (about one core each) only if the device's batch holds >= AUTO_CHUNK_MIN_CELLS
        cells (>= 64 worlds of 32x32, >= 16 of 64x64): there groups of AUTO_CHUNK_WORLDS = 4 worlds were the best or
        tied-best setting, 1.2-2.8x faster than no chunking; below that size results were mixed (+-30%), so auto
        leaves the batch whole.
    Chunking never changes results (worlds are independent; tested)."""
    if chunk == "auto":
        n_dev = jax.device_count() if n_devices is None else int(n_devices)
        cells = cfg.height * cfg.width
        chunk = AUTO_CHUNK_WORLDS if (n_dev > 1 and B * cells >= AUTO_CHUNK_MIN_CELLS) else None
    if chunk is None or chunk >= B:
        return B
    c = max(1, int(chunk))
    while B % c:
        c -= 1
    return c


def _split(tree, c: int, axis: int = 0):
    """[.., B, ..] -> [B // c, .., c, ..]: the world axis `axis` split into (chunks, c) with chunks moved to front."""
    def f(x):
        x = jnp.reshape(x, x.shape[:axis] + (x.shape[axis] // c, c) + x.shape[axis + 1:])
        return jnp.moveaxis(x, axis, 0)
    return jax.tree.map(f, tree)


def _merge(tree, axis: int = 0):
    """Inverse of _split."""
    def f(x):
        x = jnp.moveaxis(x, 0, axis)
        return jnp.reshape(x, x.shape[:axis] + (x.shape[axis] * x.shape[axis + 1],) + x.shape[axis + 2:])
    return jax.tree.map(f, tree)


@functools.partial(jax.jit, static_argnums=0, static_argnames=("chunk",))
def batch_step(cfg: WorldConfig, params: dict, state: dict, actions, utter=None, chunk="auto"):
    """One tick of B worlds: every params/state field, `actions` (and `utter` [B, A, Bw] for v3 parallel-channel
    worlds) carry a leading world axis of length B.
    chunk: process the worlds in sequential groups of `chunk` (largest divisor of B not above it; "auto" = by grid
    size; None = all at once), each group vmapped; identical results, better cache locality for large B."""
    if utter is None:
        vstep = jax.vmap(lambda p, s, a: _step_impl(cfg, p, s, a))
        args = (params, state, actions)
    else:
        vstep = jax.vmap(lambda p, s, a, u: _step_impl(cfg, p, s, a, u))
        args = (params, state, actions, utter)
    B = actions.shape[0]
    c = _chunk_size(B, chunk, cfg)
    if c == B:
        return vstep(*args)
    out = lax.map(lambda xs: vstep(*xs), _split(args, c))
    return _merge(out)


@functools.partial(jax.jit, static_argnums=0, static_argnames=("keep_events",))
def rollout(cfg: WorldConfig, params: dict, state: dict, actions_seq, utter_seq=None, keep_events: bool = True):
    """T ticks of one world via lax.scan. actions_seq: int32[T, A] (utter_seq: int32[T, A, Bw] for v3 parallel-channel
    worlds). Returns (final state, events stacked [T, ...] or None when keep_events=False)."""
    stepi, to_i, from_i = _fns(cfg)

    def body(st, x):
        a, u = x
        st2, ev = _call(stepi, cfg, params, st, a, u)
        return st2, (ev if keep_events else None)
    s_int, evs = lax.scan(body, to_i(state), (actions_seq, utter_seq))
    return from_i(s_int), evs


@functools.partial(jax.jit, static_argnums=0, static_argnames=("keep_events", "chunk"))
def batch_rollout(cfg: WorldConfig, params: dict, state: dict, actions_seq, utter_seq=None, keep_events: bool = True,
                  chunk="auto"):
    """T ticks of B worlds. actions_seq is time-major int32[T, B, A] (utter_seq int32[T, B, A, Bw] for v3
    parallel-channel worlds); events come back as [T, B, ...].
    chunk: run the whole T-tick rollout for sequential groups of `chunk` worlds (worlds are independent, so the
    result is identical); keeps each group's working set in cache across all T ticks."""
    stepi, to_i, from_i = _fns(cfg)
    if utter_seq is None:
        vstep = jax.vmap(lambda p, s, a: stepi(cfg, p, s, a))
    else:
        vstep = jax.vmap(lambda p, s, a, u: stepi(cfg, p, s, a, u))

    def roll(p, st, acts, utts):
        def body(st, x):
            a, u = x
            st2, ev = vstep(p, st, a) if u is None else vstep(p, st, a, u)
            return st2, (ev if keep_events else None)
        s_int, evs = lax.scan(body, to_i(st), (acts, utts))
        return from_i(s_int), evs

    B = actions_seq.shape[1]
    c = _chunk_size(B, chunk, cfg)
    if c == B:
        return roll(params, state, actions_seq, utter_seq)
    utt = None if utter_seq is None else _split(utter_seq, c, 1)
    s_out, evs = lax.map(lambda xs: roll(*xs), (_split(params, c), _split(state, c), _split(actions_seq, c, 1), utt))
    s_out = _merge(s_out)
    if evs is not None:
        evs = _merge(evs, axis=1)          # [chunks, T, c, ..] -> [T, B, ..]
    return s_out, evs
