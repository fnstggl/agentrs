"""Batched JAX transition for v2 worlds (INTERFACE_CONTRACTS_v2 section 3 with lead rulings L1-L15).

Separate from the v1 path (`core._step_internal`), which v1 worlds (cfg.m2 is None) keep using unchanged: the dispatch
is static, so v1 throughput and bit-identity are untouched. Disabled v2 layers are removed at trace time; their
actions are charged and fail (L12). EXEC is not implemented in jaxb (L11): a world with m2.vm raises.

Internal layout: cell_matter [K, H, W]; cell_bond [2, H, W] (channel 0 = east edge, 1 = south edge, as the schema's
[H, W, 2]); during the agent scan every grid plane is padded by P = push_max_cells + 1 on each side so that PUSH can
work on the (2P+1)^2 window around the front cell with fixed shapes (dynamic_slice / dynamic_update_slice).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .. import rng, schema
from . import m2spec, m3spec, m4spec
from .core import _edge_flow, _net_change

I32 = jnp.int32
I64 = jnp.int64
ROCK = schema.TERRAIN_ROCK
REL_OFF = (3, 0, 1)                       # ATTACH/DETACH rel 0 left, 1 ahead, 2 right of the facing direction
RX_UNROLL_MAX = 32


def _shift(x, dy: int, dx: int, fill=0):
    """out[.., y, x] = x[.., y - dy, x - dx] (content moved by (dy, dx)); `fill` enters from outside."""
    lead = [(0, 0)] * (x.ndim - 2)
    p = jnp.pad(x, lead + [(max(dy, 0), max(-dy, 0)), (max(dx, 0), max(-dx, 0))], constant_values=fill)
    H, W = x.shape[-2], x.shape[-1]
    y0, x0 = max(-dy, 0), max(-dx, 0)
    return p[..., y0:y0 + H, x0:x0 + W]


def _shift_dyn(x, dy, dx, fill=0):
    """Same as _shift for traced (dy, dx) in {-1, 0, 1}: pad by 1 and slice dynamically."""
    lead = [(0, 0)] * (x.ndim - 2)
    p = jnp.pad(x, lead + [(1, 1), (1, 1)], constant_values=fill)
    z = jnp.zeros((), I32)
    start = (z,) * (x.ndim - 2) + (jnp.asarray(1 - dy, I32), jnp.asarray(1 - dx, I32))
    return lax.dynamic_slice(p, start, x.shape)


def _sat_dot(matter, coef):
    """sum_k coef[k] * min(matter[k], 3) over species planes [K, ...] -> [...] (int32)."""
    return jnp.sum(coef.reshape((-1,) + (1,) * (matter.ndim - 1)) * jnp.minimum(matter, 3), axis=0, dtype=I32)


def _deg(bond):
    """Bond degree per cell from bond planes [2, ..., H, W] (east, south)."""
    bE, bS = bond[0], bond[1]
    return bE + bS + _shift(bE, 0, 1) + _shift(bS, 1, 0)


def check_supported(cfg) -> None:
    m = m2spec.m2_of(cfg)
    if m is not None and getattr(m, "vm", False):
        raise NotImplementedError("contract v2 ruling L11: the VM (EXEC) runs on the reference backend only")
    m3 = m3spec.m3_of(cfg)
    if m3 is not None:
        if m is None:
            raise NotImplementedError("jaxb implements v3 on a v2 base (m2 set); v3 on a v1 base is not wired yet")
    # contract v4 section 0 / 3.10: m2 and m3 required, records need marks; formal_bridge (VERIFY, the in-world
    # theorem registry) is reference-only and dropped from M4 (N10): refused here as the VM is (L11)
    m4spec.check_config(cfg)
    if m4spec.m4_of(cfg) is not None and m4spec.m4_of(cfg).records and m4spec.speech_frames(cfg) == 0:
        # contract issue M-V4-1: B_s > L_rec leaves the FIFO no frame; ref.step4 raises there (broadcast error), so
        # the semantics are unsettled and jaxb refuses the configuration instead of choosing one
        raise ValueError("v4 speech FIFO: speech bandwidth B_s > record_len L_rec (contract issue M-V4-1)")


def _respawn(cfg, p, t, terrain, matter, alive, died, pos, dirs, energy, carry, last_a, last_ok, sig, x3, counter):
    """v3 3.9 (ref.step3.phase_respawn): slots dead before this tick with a running counter count down in slot order;
    at 0 the slot is born at the first cell, in rng.hash4(seed, tick, STREAM_ENV, cell) order (ties by index), that is
    not ROCK, not solid and not occupied by an alive agent (earlier newborns included); no free cell: retry next tick
    (counter 1). Newborns: energy respawn_energy (booked as external input, M7), empty carry, dir from the same stream
    (index H*W + slot), utterance 0, last_action WAIT, last_ok 1, signal 0. This tick's deaths start their counter."""
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    m3 = m3spec.m3_of(cfg)
    e_born = int(m3spec.respawn_energy(cfg))
    cells = jnp.arange(H * W, dtype=jnp.uint32)
    keys = rng.hash4(jnp, p["seed"], t, rng.STREAM_ENV, cells)
    order_c = jnp.lexsort((cells, keys)).astype(I32)                  # birth-cell order
    mass64 = p["species_mass"].astype(I64)
    solid = (terrain == ROCK) | (jnp.sum(matter.astype(I64) * mass64[:, None, None], axis=0) >= cfg.solid_mass)
    blocked0 = solid.reshape(-1)
    dir_born = (rng.hash4(jnp, p["seed"], t, rng.STREAM_ENV, jnp.uint32(H * W) + jnp.arange(A, dtype=jnp.uint32))
                % jnp.uint32(4)).astype(I32)
    (utter_next, recv_e, recv_u, tr_e, tr_u, intent, f_int, d_int) = x3

    def body(c, j):
        alive, pos, counter, born = c
        waiting = (alive[j] == 0) & (~died[j]) & (counter[j] > 0)
        cnt = jnp.where(waiting, counter[j] - 1, counter[j])
        due = waiting & (cnt == 0)
        occ = jnp.zeros(H * W, bool).at[pos[:, 0] * W + pos[:, 1]].max(alive != 0)
        free_sorted = ~(blocked0 | occ)[order_c]
        has = jnp.any(free_sorted)
        cell = order_c[jnp.argmax(free_sorted)]
        b = due & has
        cnt = jnp.where(due & ~has, 1, cnt)
        alive = alive.at[j].set(jnp.where(b, 1, alive[j]))
        pos = pos.at[j].set(jnp.where(b, jnp.stack([cell // W, cell % W]), pos[j]))
        return (alive, pos, counter.at[j].set(cnt), born.at[j].set(b)), None

    (alive, pos, counter, born), _ = lax.scan(body, (alive, pos, counter, jnp.zeros(A, bool)),
                                              jnp.arange(A, dtype=I32))
    counter = jnp.where(died, max(1, int(m3.respawn_delay)), counter)
    dirs = jnp.where(born, dir_born, dirs)
    energy = jnp.where(born, e_born, energy)
    carry = jnp.where(born[:, None], 0, carry)
    last_a = jnp.where(born, schema.A_WAIT, last_a)
    last_ok = jnp.where(born, 1, last_ok)
    sig = jnp.where(born, 0, sig)
    utter_next = jnp.where(born[:, None], 0, utter_next)
    x3 = (utter_next, recv_e, recv_u, tr_e, tr_u, intent, f_int, d_int)
    births_energy = jnp.sum(born.astype(I64)) * e_born
    return alive, pos, dirs, energy, carry, last_a, last_ok, sig, x3, born, counter, births_energy


def _ceil_log2(n):
    """ceil(log2(n)) for 1 <= n < 2**8 (count of powers 2**b, b >= 0, below n)."""
    return jnp.sum((jnp.left_shift(1, jnp.arange(8, dtype=I32)) < n).astype(I32))


def _pooled_push(cfg, p, order, terr_p, inb_p, matter, bond, excite, mark, origin, heat, energy, last_ok, ok_ev,
                 pmass, pos, alive_b, intent, f_int, d_int, P, S_WIN, record=None):
    """Contract v3 3.8 step 2b (ruling M6): intents processed in agent order; the first unresolved intent i floods C
    from f_i on the current state, its group is every unresolved intent with the same facing whose front cell lies
    in C (all marked resolved); the v2 PUSH conditions hold with force |G| * push_force; every member pays
    w = 1 + (mass(C) >> (push_mass_shift + ceil_log2|G|)) (heat at its own cell) and the whole group fails if one
    member cannot. A lax.while_loop over the remaining unresolved intents (worlds with few pushes do few iterations;
    under vmap the batch maximum), each iteration on the (2P+1)^2 window around the leader's front cell.
    Grids are padded by P; returns the updated grids/energies, last_ok/ok events, push_mass, push_group and the v4
    writer-id plane (moves with the content like origin, so records follow their matter; an empty tuple in v3)."""
    m2 = m2spec.m2_of(cfg)
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K = cfg.chemistry.n_species
    N = int(m2.push_max_cells)
    dy_tab = jnp.asarray([d[0] for d in schema.DIRS], I32)
    dx_tab = jnp.asarray([d[1] for d in schema.DIRS], I32)
    mass64 = p["species_mass"].astype(I64)
    rank = jnp.zeros(A, I32).at[order].set(jnp.arange(A, dtype=I32))
    wy = jnp.arange(S_WIN, dtype=I32)[:, None]
    wx = jnp.arange(S_WIN, dtype=I32)[None, :]
    z0 = jnp.zeros((), I32)
    group0 = jnp.full(A, -1, I32)

    def body(st):
        matter, bond, excite, mark, origin, heat, energy, last_ok, ok_ev, pmass, group, rec, unres = st
        i = jnp.argmin(jnp.where(unres, rank, A)).astype(I32)
        fy, fx = f_int[i, 0], f_int[i, 1]
        d = d_int[i]
        ddy, ddx = dy_tab[d], dx_tab[d]
        inb = (fy >= 0) & (fy < H) & (fx >= 0) & (fx < W)
        fyc, fxc = jnp.clip(fy, 0, H - 1).astype(I32), jnp.clip(fx, 0, W - 1).astype(I32)
        w0 = (fyc, fxc)
        Wm = lax.dynamic_slice(matter, (z0,) + w0, (K, S_WIN, S_WIN))
        Wb = lax.dynamic_slice(bond, (z0,) + w0, (2, S_WIN, S_WIN))
        We = lax.dynamic_slice(excite, w0, (S_WIN, S_WIN))
        Wk = lax.dynamic_slice(mark, w0, (S_WIN, S_WIN))
        Wo = lax.dynamic_slice(origin, w0, (S_WIN, S_WIN))
        Wt = lax.dynamic_slice(terr_p, w0, (S_WIN, S_WIN))
        Wi = lax.dynamic_slice(inb_p, w0, (S_WIN, S_WIN))
        if rec:
            Wr = lax.dynamic_slice(rec[0], w0, (S_WIN, S_WIN))
        be_w, bs_w = (Wb[0] > 0)[:, :-1], (Wb[1] > 0)[:-1, :]

        def dilate(_, M):
            e = jnp.pad(M[:, 1:] & be_w, ((0, 0), (0, 1)))
            w_ = jnp.pad(M[:, :-1] & be_w, ((0, 0), (1, 0)))
            so = jnp.pad(M[1:, :] & bs_w, ((0, 1), (0, 0)))
            no = jnp.pad(M[:-1, :] & bs_w, ((1, 0), (0, 0)))
            return M | e | w_ | so | no
        C = lax.fori_loop(0, N, dilate, (wy == P) & (wx == P))
        holds_w = jnp.sum(Wm, axis=0, dtype=I32) > 0
        deg_w = _deg(Wb)
        seed_ok = inb & (Wt[P, P] != ROCK) & (holds_w[P, P] | (deg_w[P, P] > 0))
        valid_c = seed_ok & (jnp.sum(C, dtype=I32) <= N)
        # group: unresolved intents with the same facing whose front cell is in C (i itself always)
        ry, rx_ = f_int[:, 0] - fyc + P, f_int[:, 1] - fxc + P
        inwin = (ry >= 0) & (ry < S_WIN) & (rx_ >= 0) & (rx_ < S_WIN)
        in_c = inwin & C[jnp.clip(ry, 0, S_WIN - 1), jnp.clip(rx_, 0, S_WIN - 1)]
        G = (unres & (d_int == d) & in_c & valid_c) | (jnp.arange(A) == i)
        nG = jnp.sum(G, dtype=I32)
        Cd = _shift_dyn(C, ddy, ddx, False)
        T = Cd & ~C
        vac = C & ~Cd
        holds_w, deg_w, Cd, T, vac = lax.optimization_barrier((holds_w, deg_w, Cd, T, vac))
        good_cells = ~jnp.any(Cd & ~(Wi & (Wt != ROCK)))
        good_target = ~jnp.any(T & (holds_w | (deg_w > 0) | (We != 0)))
        ay, ax = pos[:, 0] - fyc + P, pos[:, 1] - fxc + P
        ainw = (ay >= 0) & (ay < S_WIN) & (ax >= 0) & (ax < S_WIN)
        agent_block = jnp.any(alive_b & ainw & (C | T)[jnp.clip(ay, 0, S_WIN - 1), jnp.clip(ax, 0, S_WIN - 1)])
        cmass = jnp.sum(jnp.where(C[None], Wm, 0).astype(I64) * mass64[:, None, None])
        force = nG.astype(I64) * m2.push_force
        w_push = (1 + (cmass >> (m2.push_mass_shift + _ceil_log2(nG)).astype(I64))).astype(I32)
        afford = jnp.all(jnp.where(G, energy >= w_push, True))
        ok = valid_c & good_cells & good_target & (~agent_block) & (cmass <= force) & afford

        def moved(x, fill):
            return jnp.where(Cd, _shift_dyn(jnp.where(C, x, fill), ddy, ddx, fill), jnp.where(vac, fill, x))
        matter = lax.dynamic_update_slice(matter, jnp.where(ok, moved(Wm, 0), Wm), (z0,) + w0)
        bond = lax.dynamic_update_slice(bond, jnp.where(ok, moved(Wb, 0), Wb), (z0,) + w0)
        excite = lax.dynamic_update_slice(excite, jnp.where(ok, moved(We, 0), We), w0)
        mark = lax.dynamic_update_slice(mark, jnp.where(ok, moved(Wk, 0), Wk), w0)
        origin = lax.dynamic_update_slice(origin, jnp.where(ok, moved(Wo, -1), Wo), w0)
        if rec:
            rec = (lax.dynamic_update_slice(rec[0], jnp.where(ok, moved(Wr, 0), Wr), w0),)
        paid = G & ok
        energy = energy - jnp.where(paid, w_push, 0)
        heat = heat.at[pos[:, 0] + P, pos[:, 1] + P].add(jnp.where(paid, w_push, 0))
        last_ok = jnp.where(paid, 1, last_ok)
        ok_ev = jnp.where(paid, 1, ok_ev)
        pmass = jnp.where(paid, cmass.astype(I32), pmass)
        group = jnp.where(G & valid_c, i, group)        # an intent failing its own seed/size check: no group (-1)
        return matter, bond, excite, mark, origin, heat, energy, last_ok, ok_ev, pmass, group, rec, unres & ~G

    rec0 = () if record is None else (record,)
    st = (matter, bond, excite, mark, origin, heat, energy, last_ok, ok_ev, pmass, group0, rec0, intent)
    st = lax.while_loop(lambda st: jnp.any(st[-1]), body, st)
    return st[:-1]


def delivery(cfg, p, terrain, pos, alive_b):
    """Contract v3 3.6 + ruling M2: heard[j, i] (receiver j, sender i): both alive, i != j, Chebyshev distance <=
    comm_range (-1 unlimited), j's profile hears messages, and (line_of_sight, ruling M2) no ROCK cell strictly
    between them on the integer Bresenham line from the sender to the receiver (ref.step3.bresenham). Callers AND
    it with "the sender spoke" (ref.step3.speaking)."""
    m3 = m3spec.m3_of(cfg)
    A = cfg.n_agents
    y, x = pos[:, 0], pos[:, 1]
    dy = y[:, None] - y[None, :]                       # [recv, send]
    dx = x[:, None] - x[None, :]
    cheb = jnp.maximum(jnp.abs(dy), jnp.abs(dx))
    ok = alive_b[:, None] & alive_b[None, :] & ~jnp.eye(A, dtype=bool)
    if m3.comm_range >= 0:
        ok = ok & (cheb <= m3.comm_range)
    hears = jnp.asarray(m3spec.profile_messages(cfg), bool)[p["agent_profile"]]
    ok = ok & hears[:, None]
    if m3.line_of_sight:
        ok = ok & _bresenham_clear(cfg, terrain, y[None, :], x[None, :], y[:, None], x[:, None])
    return ok


def _bresenham_clear(cfg, terrain, y0, x0, y1, x1):
    """True where no ROCK lies strictly between (y0, x0) and (y1, x1) on the integer Bresenham line (lockstep over
    all pairs, division-free, a fixed number of iterations = the largest possible Chebyshev distance)."""
    H, W = cfg.height, cfg.width
    m3 = m3spec.m3_of(cfg)
    n_it = (max(H, W) if m3.comm_range < 0 else m3.comm_range)
    y0, x0, y1, x1 = jnp.broadcast_arrays(y0, x0, y1, x1)
    ddx, ddy = jnp.abs(x1 - x0), -jnp.abs(y1 - y0)
    sx, sy = jnp.where(x0 < x1, 1, -1), jnp.where(y0 < y1, 1, -1)
    err = ddx + ddy
    cy, cx = y0, x0
    clear = jnp.ones(y0.shape, bool)
    for _ in range(max(0, n_it)):
        e2 = 2 * err
        stepx = e2 > ddy                               # ref.step3.bresenham: e2 > -dy, e2 < dx (strict)
        stepy = e2 < ddx
        moving = (cy != y1) | (cx != x1)
        err = err + jnp.where(moving & stepx, ddy, 0) + jnp.where(moving & stepy, ddx, 0)
        cx = jnp.where(moving & stepx, cx + sx, cx)
        cy = jnp.where(moving & stepy, cy + sy, cy)
        inner = moving & ((cy != y1) | (cx != x1))
        rock = terrain[jnp.clip(cy, 0, H - 1), jnp.clip(cx, 0, W - 1)] == ROCK
        clear = clear & ~(inner & rock)
    return clear


def _step_internal_v2(cfg, p: dict, s: dict, actions, utter=None):
    """One tick of one v2 (or v3-on-v2, or v4) world on the internal layout (cell_matter [K,H,W], cell_bond [2,H,W],
    cell_record [L,H,W]). v3 additions (contract v3, rulings M1-M15) are behind static `m3` gates and v4 additions
    (contract v4 3.3-3.5, rulings N1-N3, N10, N15) behind static `m4` gates, so a v2 world traces the v2 program and
    a v3 world the v3 program."""
    m2 = m2spec.m2_of(cfg)
    m3 = m3spec.m3_of(cfg)
    m4 = m4spec.m4_of(cfg)
    pool = bool(m3 is not None and m3.push_pool and m2.push)          # M6: pooled PUSH in v3 worlds
    par = m3spec.parallel(cfg)                                          # M1: parallel channel
    BW = m3spec.bandwidth(cfg)
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K = cfg.chemistry.n_species
    N = int(m2.push_max_cells)
    P = N + 1 if m2.push else 2           # padding: PUSH window radius, else 2 (ATTACH/DETACH's g is <= 2 outside)
    S_WIN = 2 * P + 1
    n_act = schema.n_actions(cfg)                                       # v2 or v3 count (schema is v3-aware)
    b = m2spec.v1_n_actions(cfg)
    c3 = m3spec.base_n_actions(cfg) if m3 is not None else None          # v3 3.3: TRANSFER ids follow the base
    a_react, a_heat, a_emit0 = schema.a_react(cfg), schema.a_heat(cfg), schema.a_emit(cfg, 0)
    a_push, a_act, a_mark0 = m2spec.a_push(cfg), m2spec.a_activate(cfg), m2spec.a_mark(cfg, 0)
    a_exec = m2spec.a_exec(cfg)

    t = s["tick"]
    terrain = s["cell_terrain"]
    alive = s["agent_alive"]
    alive_b = alive != 0
    energy_start = s["agent_energy"]
    actions = jnp.asarray(actions).astype(I32)
    cap = cfg.agent_energy_cap

    def padg(x, fill=0):
        lead = [(0, 0)] * (x.ndim - 2)
        return jnp.pad(x, lead + [(P, P), (P, P)], constant_values=fill)

    def unpad(x):
        return x[..., P:P + H, P:P + W]

    terr_p = padg(terrain, ROCK)
    inb_p = padg(jnp.ones((H, W), bool), False)
    heat = padg(s["cell_heat"])
    matter = padg(s["cell_matter"])
    bond = padg(s["cell_bond"])
    excite = padg(s["cell_excite"])
    mark = padg(s["cell_mark"])
    origin = padg(jnp.arange(H * W, dtype=I32).reshape(H, W), -1)
    stim = jnp.zeros_like(heat)
    if m4 is not None:                         # v4 (3.1, 3.4, 3.5): records [L, H, W] padded like every grid plane
        L4 = m4spec.record_len(cfg)
        Q4 = m4spec.n_quantities(cfg)
        d4 = m4spec.v3_n_actions(cfg)                                   # MEASURE(q) = d4 + q, INSCRIBE, READ, VERIFY
        Bs4 = m4spec.speech_bandwidth(cfg)
        FB4 = m4spec.speech_frames(cfg) * Bs4                           # FIFO positions in use (V4-6)
        # records never enter the action scan or the PUSH windows: contents move as one unit (matter, bonds, marks,
        # origin, records), so the record of a cell after 2b is the start-of-tick record of its content's origin,
        # unless an INSCRIBE wrote that content during the scan. One int32 plane `wid` (slot + 1 of the last writer,
        # 0 = none) rides with the content exactly like `origin`; records are rebuilt from (origin, wid) after 2b.
        rec0 = s["cell_record"].reshape(L4, H * W)                      # internal [L, H, W] -> [L, H*W]
        wid = padg(jnp.zeros((H, W), I32))
        speech0 = s["agent_speech"]                                     # INSCRIBE dictates the start-of-tick buffer
        n_sym_all = jnp.sum(speech0 > 0, axis=1, dtype=I32)             # its non-blank symbols per slot
        prof4 = p["agent_profile"]
        instr_tab = jnp.asarray([m4spec.profile_instruments(pr) for pr in m3.profiles], bool)
        marks_tab = jnp.asarray([bool(pr.marks) for pr in m3.profiles], bool)
        can_measure = instr_tab[prof4] & bool(m4.instruments)
        can_read = marks_tab[prof4] & bool(m4.records)
        n_noise = int(m4.measure_noise)
        noise = None
        if n_noise > 0:                                                 # N1 [OPT] / V4-5, keyed per C6-ISO-15
            if m4spec.NOISE_KEY not in p:                               # never fall back to the world seed
                raise ValueError("measure_noise > 0 needs the run's MEASURE-noise key in the params layout "
                                 "(jaxb.params_to_jax(..., noise_key=k)); the world seed never keys it (C6-ISO-15)")
            noise = (rng.uniform_int(jnp, p[m4spec.NOISE_KEY], t, rng.STREAM_ENV,
                                     jnp.uint32(m4spec.NOISE_INDEX) + jnp.arange(A, dtype=jnp.uint32),
                                     2 * n_noise + 1).astype(I64) - n_noise)

    # ---------------------------------------------------------------- 1. basal upkeep
    pos = s["agent_pos"]
    c = jnp.where(alive_b, jnp.minimum(I32(cfg.basal_cost), energy_start), 0).astype(I32)
    energy = energy_start - c
    heat = heat.at[pos[:, 0] + P, pos[:, 1] + P].add(c)

    # ---------------------------------------------------------------- 2. agent actions
    order = rng.agent_order(jnp, p["seed"], t, A)
    cost_table = jnp.asarray(schema.action_cost_table(cfg), I32)       # v3: TRANSFER costs, emit-mode EMIT cost
    dy_tab = jnp.asarray([d[0] for d in schema.DIRS], I32)
    dx_tab = jnp.asarray([d[1] for d in schema.DIRS], I32)
    rel_tab = jnp.asarray(REL_OFF, I32)
    mass = p["species_mass"]
    mass64 = mass.astype(I64)
    aff_k = p["species_bond_aff"]
    reac = p["rx_reactants"]
    prod = p["rx_products"]
    cat = p["rx_catalyst"]
    has_cat = cat >= 0
    cat_c = jnp.clip(cat, 0, K - 1)
    de = p["rx_delta_e"]
    rx_valid = p["rx_valid"] != 0
    rx_delta = prod - reac
    R = reac.shape[0]
    rx_units = jnp.sum(reac, axis=1, dtype=I32)
    rx_rank = rx_units * (R + 1) + (R - jnp.arange(R, dtype=I32))     # L14: most units, then lowest index
    slots = jnp.arange(A, dtype=I32)
    kvec = jnp.arange(K, dtype=I32)
    bond_thr = p["bond_threshold"]
    wy = jnp.arange(S_WIN, dtype=I32)[:, None]
    wx = jnp.arange(S_WIN, dtype=I32)[None, :]

    def agent_body(carry, i):
        (heat, matter, bond, excite, mark, origin, stim, pos, dirs, energy, cr, sig, last_a, last_ok, ok_ev,
         rxa, front, adir, pmass, made, x3, x4) = carry
        a = actions[i]
        al = alive_b[i]
        e0 = energy[i]
        y, x = pos[i, 0], pos[i, 1]
        d = dirs[i]
        cost = cost_table[jnp.clip(a, 0, n_act - 1)]
        pay = al & (e0 >= cost)
        e1 = jnp.where(pay, e0 - cost, e0)
        hp = jnp.where(pay, cost, 0)                                   # heat at the agent's cell

        ddy, ddx = dy_tab[d], dx_tab[d]
        fy, fx = y + ddy, x + ddx
        inb = (fy >= 0) & (fy < H) & (fx >= 0) & (fx < W)
        fyc, fxc = jnp.clip(fy, 0, H - 1), jnp.clip(fx, 0, W - 1)
        Fy, Fx = fyc + P, fxc + P                                      # padded coordinates of the (clipped) front
        notrock = terr_p[Fy, Fx] != ROCK
        mf = matter[:, Fy, Fx]
        holds_f = jnp.sum(mf) > 0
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
        is_emit = (a >= a_emit0) & (a < b)
        is_attach = (a >= b) & (a < b + 3)
        is_detach = (a >= b + 3) & (a < b + 6)
        is_push = a == a_push
        is_act = a == a_act
        is_mark = (a >= a_mark0) & (a <= a_mark0 + m2.n_marks)
        is_exec = a == a_exec

        # v1 actions --------------------------------------------------------------------------------------------
        ok_move = inb & (~solid) & (~occ)
        kg = jnp.clip(a - 4, 0, K - 1)
        n_g = jnp.minimum(jnp.minimum(I32(cfg.grasp_units), mf[kg]), cfg.carry_cap - jnp.sum(ci, dtype=I32))
        ok_grasp = inb & notrock & (n_g > 0)
        kr = jnp.clip(a - 4 - K, 0, K - 1)
        n_r = jnp.minimum(I32(cfg.grasp_units), ci[kr])
        ok_rel = inb & notrock & (~occ) & (n_r > 0)
        if R:
            feas = (rx_valid & jnp.all(ci[None, :] >= reac, axis=1) & ((~has_cat) | (ci[cat_c] >= 1))
                    & (e1 + de >= 0))
            ok_react = jnp.any(feas)
            r_star = jnp.argmax(jnp.where(feas, rx_rank, -1))             # L14 (v2 worlds)
            de_star, delta_star = de[r_star], rx_delta[r_star]
        else:
            ok_react = jnp.zeros((), bool)
            r_star, de_star, delta_star = 0, I32(0), jnp.zeros(K, I32)
        n_h = jnp.minimum(I32(cfg.heat_units), e1)
        ok_heat = inb & notrock & (n_h > 0)

        # ATTACH / DETACH -----------------------------------------------------------------------------------------
        rel = jnp.where(is_attach, jnp.clip(a - b, 0, 2), jnp.clip(a - b - 3, 0, 2))
        gd = (d + rel_tab[rel]) % 4
        gy, gx = fy + dy_tab[gd], fx + dx_tab[gd]
        inb_g = (gy >= 0) & (gy < H) & (gx >= 0) & (gx < W)
        Gy, Gx = jnp.clip(gy, -1, H) + P, jnp.clip(gx, -1, W) + P
        owner_is_f = (gd == 1) | (gd == 2)                                   # g east or south of f
        Oy, Ox = jnp.where(owner_is_f, Fy, Gy), jnp.where(owner_is_f, Fx, Gx)
        ch = jnp.where((gd == 1) | (gd == 3), 0, 1)
        s_bond = bond[ch, Oy, Ox]
        mg = matter[:, Gy, Gx]
        holds_g = jnp.sum(mg) > 0
        aff_f, aff_g = _sat_dot(mf, aff_k), _sat_dot(mg, aff_k)
        ok_attach = (inb & inb_g & notrock & (terr_p[Gy, Gx] != ROCK) & holds_f & holds_g
                     & (aff_f + aff_g >= bond_thr) & (s_bond < m2.bond_max) & (e1 >= m2.bond_energy))
        ok_detach = inb & inb_g & (s_bond >= 1)
        if not m2.bonds:
            ok_attach = ok_detach = jnp.zeros((), bool)

        if m2.push and not pool:
            # PUSH, branch-free for every agent slot (under vmap a lax.cond becomes a select over the full padded
            # planes, measured slower than selecting only the window). The write-back of the (2P+1)^2 window happens
            # here (identity unless this agent pushes successfully); single-cell effects below are zero for pushes.
            def push_branch(ops):
                matter, bond, excite, mark, origin = ops[:5]
                rec = ops[5:]                                       # v4: (writer-id plane,) moves with content
                w0 = (fyc.astype(I32), fxc.astype(I32))                          # window origin (padded coordinates)
                z0 = jnp.zeros((), I32)
                Wm = lax.dynamic_slice(matter, (z0,) + w0, (K, S_WIN, S_WIN))
                Wb = lax.dynamic_slice(bond, (z0,) + w0, (2, S_WIN, S_WIN))
                We = lax.dynamic_slice(excite, w0, (S_WIN, S_WIN))
                Wk = lax.dynamic_slice(mark, w0, (S_WIN, S_WIN))
                Wo = lax.dynamic_slice(origin, w0, (S_WIN, S_WIN))
                Wt = lax.dynamic_slice(terr_p, w0, (S_WIN, S_WIN))
                Wi = lax.dynamic_slice(inb_p, w0, (S_WIN, S_WIN))
                if rec:
                    Wr = lax.dynamic_slice(rec[0], w0, (S_WIN, S_WIN))
                be_w, bs_w = (Wb[0] > 0)[:, :-1], (Wb[1] > 0)[:-1, :]

                def dilate(_, M):                                                # one bond dilation (pads of slices)
                    e = jnp.pad(M[:, 1:] & be_w, ((0, 0), (0, 1)))              # reached from the east neighbour
                    w_ = jnp.pad(M[:, :-1] & be_w, ((0, 0), (1, 0)))            # from the west neighbour
                    so = jnp.pad(M[1:, :] & bs_w, ((0, 1), (0, 0)))             # from the south neighbour
                    no = jnp.pad(M[:-1, :] & bs_w, ((1, 0), (0, 0)))            # from the north neighbour
                    return M | e | w_ | so | no
                # exactly N dilations in a fori_loop (each iteration materialises M; unrolled, XLA re-derived the
                # chain inside every consumer: the reaction-loop fusion pathology)
                C = lax.fori_loop(0, N, dilate, (wy == P) & (wx == P))
                small = jnp.sum(C, dtype=I32) <= N
                holds_w = jnp.sum(Wm, axis=0, dtype=I32) > 0
                deg_w = _deg(Wb)
                Cd = _shift_dyn(C, ddy, ddx, False)
                T = Cd & ~C
                vac = C & ~Cd
                holds_w, deg_w, Cd, T, vac = lax.optimization_barrier((holds_w, deg_w, Cd, T, vac))
                good_cells = ~jnp.any(Cd & ~(Wi & (Wt != ROCK)))
                good_target = ~jnp.any(T & (holds_w | (deg_w > 0) | (We != 0)))
                ry, rx_ = pos[:, 0] - fyc + P, pos[:, 1] - fxc + P
                inwin = (ry >= 0) & (ry < S_WIN) & (rx_ >= 0) & (rx_ < S_WIN)
                ryc, rxc = jnp.clip(ry, 0, S_WIN - 1), jnp.clip(rx_, 0, S_WIN - 1)
                agent_block = jnp.any(alive_b & inwin & (C | T)[ryc, rxc])
                cmass = jnp.sum(jnp.where(C[None], Wm, 0).astype(I64) * mass64[:, None, None])
                w_push = (1 + (cmass >> m2.push_mass_shift)).astype(I32)
                seed_ok = inb & notrock & (holds_f | (deg_w[P, P] > 0))
                ok = (seed_ok & small & good_cells & good_target & (~agent_block) & (cmass <= m2.push_force)
                      & (e1 >= w_push))

                def moved(x, fill):
                    return jnp.where(Cd, _shift_dyn(jnp.where(C, x, fill), ddy, ddx, fill), jnp.where(vac, fill, x))
                wb = ok & pay & is_push
                matter = lax.dynamic_update_slice(matter, jnp.where(wb, moved(Wm, 0), Wm), (z0,) + w0)
                bond = lax.dynamic_update_slice(bond, jnp.where(wb, moved(Wb, 0), Wb), (z0,) + w0)
                excite = lax.dynamic_update_slice(excite, jnp.where(wb, moved(We, 0), We), w0)
                mark = lax.dynamic_update_slice(mark, jnp.where(wb, moved(Wk, 0), Wk), w0)
                origin = lax.dynamic_update_slice(origin, jnp.where(wb, moved(Wo, -1), Wo), w0)
                if rec:
                    rec = (lax.dynamic_update_slice(rec[0], jnp.where(wb, moved(Wr, 0), Wr), w0),)
                return (matter, bond, excite, mark, origin) + rec, ok, w_push, cmass

            if m4 is not None:
                (matter, bond, excite, mark, origin, wid_p), ok_push, w_push, cmass = push_branch(
                    (matter, bond, excite, mark, origin, x4[0]))
                x4 = (wid_p,) + x4[1:]
            else:
                (matter, bond, excite, mark, origin), ok_push, w_push, cmass = push_branch(
                    (matter, bond, excite, mark, origin))
        else:
            ok_push = jnp.zeros((), bool)
            w_push = I32(0)
            cmass = jnp.zeros((), I64)

        # ACTIVATE / MARK ----------------------------------------------------------------------------------------
        ok_act = inb & notrock & (e1 >= m2.spark_energy)
        if not m2.excitation:
            ok_act = jnp.zeros((), bool)
        mark_v = jnp.clip(a - a_mark0, 0, m2.n_marks)
        ok_mark = inb & notrock & holds_f
        if not m2.marks:
            ok_mark = jnp.zeros((), bool)

        conds = [is_move, is_grasp, is_rel, is_react, is_heat, is_attach, is_detach, is_push, is_act, is_mark, is_exec]
        oks = [ok_move, ok_grasp, ok_rel, ok_react, ok_heat, ok_attach, ok_detach, ok_push, ok_act, ok_mark,
               jnp.zeros((), bool)]
        if m3 is not None:
            # TRANSFER (v3 3.7): target = the alive agent j != i on the front cell; gifts, no consent needed
            is_tm = (a >= c3) & (a < c3 + K)
            is_te = a == c3 + K
            tmask = alive_b & (slots != i) & (pos[:, 0] == fy) & (pos[:, 1] == fx)
            has_t = jnp.any(tmask)
            jt = jnp.argmax(tmask)
            kt = jnp.clip(a - c3, 0, K - 1)
            n_tm = jnp.minimum(jnp.minimum(I32(cfg.grasp_units), ci[kt]),
                               cfg.carry_cap - jnp.sum(cr[jt], dtype=I32))
            n_te = jnp.minimum(I32(m3.transfer_energy), e1 - 1)
            ok_tm = has_t & (n_tm > 0) & m3.transfer
            ok_te = has_t & (n_te > 0) & m3.transfer
            conds += [is_tm, is_te]
            oks += [ok_tm, ok_te]
            if par:                                                    # parallel channel: EMIT charged and fails
                conds += [is_emit]
                oks += [jnp.zeros((), bool)]
        if m4 is not None:
            # v4 3.4 / 3.5 (V4-3, V4-4, V4-7): MEASURE(q) on the front cell at the agent's turn; INSCRIBE dictates the
            # start-of-tick speech buffer onto a non-ROCK matter cell (base cost + inscribe_cost per non-blank symbol,
            # the per-symbol part unaffordable -> fails, base kept); READ needs the marks flag and a non-blank record;
            # VERIFY is charged and fails (N10)
            wid_g = x4[0]
            is_meas = (a >= d4) & (a < d4 + Q4)
            is_ins = a == d4 + Q4
            is_read = a == d4 + Q4 + 1
            is_ver = a == d4 + Q4 + 2
            qv = jnp.clip(a - d4, 0, Q4 - 1).astype(I32)
            # one gather for the four bond slots of f (its east and south, the west neighbour's east, the north
            # neighbour's south: deg), the quantity chosen by a select (no dynamic index)
            bq = bond[jnp.asarray([0, 1, 0, 1]), jnp.stack([Fy, Fy, Fy, Fy - 1]), jnp.stack([Fx, Fx, Fx - 1, Fx])]
            mf64 = mf.astype(I64)
            vals = jnp.concatenate([heat[Fy, Fx][None].astype(I64), mf64, excite[Fy, Fx][None].astype(I64),
                                    jnp.sum(bq, dtype=I64)[None], jnp.sum(mf64 * mass64)[None]])
            val = jnp.sum(jnp.where(jnp.arange(Q4) == qv, vals, 0))
            if noise is not None:
                val = val + noise[i]
            ok_meas = inb & can_measure[i]
            n_sym = n_sym_all[i]
            extra = n_sym * I32(m4.inscribe_cost)
            ok_ins = inb & notrock & holds_f & (e1 >= extra)
            o_f, w_f = origin[Fy, Fx], wid_g[Fy, Fx]                  # the front record right now is determined
            # by its content's (origin, last writer). These scalar reads must happen BEFORE this agent's in-place
            # updates of heat / excite / bond / the writer plane: tied to them here, otherwise XLA keeps the old
            # values by copying the whole (batched) planes every agent step (bench run8 -> run9, 64 agents, B = 128,
            # 1 device: v4 at 0.64x -> 0.92x of v3)
            val, o_f, w_f, heat, excite, bond, wid_g = lax.optimization_barrier(
                (val, o_f, w_f, heat, excite, bond, wid_g))
            x4 = (wid_g,) + x4[1:]
            rec_f = _record_at(rec0, speech0, o_f, w_f)
            ok_read = inb & can_read[i] & jnp.any(rec_f != 0)
            if not m4.records:
                ok_ins = jnp.zeros((), bool)
            conds += [is_meas, is_ins, is_read, is_ver]
            oks += [ok_meas, ok_ins, ok_read, jnp.zeros((), bool)]
        ok = jnp.select(conds, oks, default=True)
        eff = pay & ok
        e_move, e_grasp, e_rel, e_react = eff & is_move, eff & is_grasp, eff & is_rel, eff & is_react
        e_heat, e_att, e_det, e_push = eff & is_heat, eff & is_attach, eff & is_detach, eff & is_push
        e_act, e_mark = eff & is_act, eff & is_mark
        if m3 is not None:
            e_tm, e_te = eff & is_tm, eff & is_te

        e2 = (e1 + jnp.where(e_react, de_star, 0) - jnp.where(e_heat, n_h, 0) - jnp.where(e_att, m2.bond_energy, 0)
              + jnp.where(e_det, m2.bond_energy, 0) - jnp.where(e_push, w_push, 0)
              - jnp.where(e_act, m2.spark_energy, 0))
        if m3 is not None:
            e2 = e2 - jnp.where(e_te, n_te, 0)
        excess = jnp.where(pay & (is_react | e_det), jnp.maximum(e2 - cap, 0), 0)    # REACT (v1) and DETACH (L2) cap
        e2 = e2 - excess
        hp = hp + excess + jnp.where(e_push, w_push, 0)
        if m4 is not None:
            e_meas, e_ins, e_read = eff & is_meas, eff & is_ins, eff & is_read
            e2 = e2 - jnp.where(e_ins, extra, 0)                       # per-symbol part: heat at the agent's cell
            hp = hp + jnp.where(e_ins, extra, 0)

        dm = (jnp.where(e_rel & (kvec == kr), n_r, 0) - jnp.where(e_grasp & (kvec == kg), n_g, 0)).astype(I32)
        ci2 = ci - dm + jnp.where(e_react, delta_star, 0)
        if m3 is not None:
            give_u = jnp.where(e_tm & (kvec == kt), n_tm, 0).astype(I32)
            ci2 = ci2 - give_u
        heat = heat.at[y + P, x + P].add(hp)
        heat = heat.at[Fy, Fx].add(jnp.where(e_heat, n_h, 0) + jnp.where(e_act, m2.spark_energy, 0))
        matter = matter.at[:, Fy, Fx].add(dm)
        bond = bond.at[ch, Oy, Ox].add(jnp.where(e_att, 1, 0) - jnp.where(e_det, 1, 0))
        stim = stim.at[Fy, Fx].add(jnp.where(e_act, m2.act_stim, 0))
        mark = mark.at[Fy, Fx].set(jnp.where(e_mark, mark_v, mark[Fy, Fx]))

        new_pos = jnp.where(e_move, jnp.stack([fy, fx]), pos[i])
        pos = pos.at[i].set(new_pos)
        nd = jnp.where(pay & is_tl, (d + 3) % 4, jnp.where(pay & is_tr, (d + 1) % 4, d))
        dirs = dirs.at[i].set(nd)
        energy = energy.at[i].set(e2)
        cr = cr.at[i].set(ci2)
        sig = sig.at[i].set(jnp.where((eff if par else pay) & is_emit, a - a_emit0 + 1, 0))   # v3 parallel: fails
        last_a = last_a.at[i].set(jnp.where(al, a, last_a[i]))
        last_ok = last_ok.at[i].set(jnp.where(al, eff.astype(I32), last_ok[i]))
        ok_ev = ok_ev.at[i].set(eff.astype(I32))
        if R:
            rxa = rxa.at[r_star].add(e_react.astype(I32))
        front = front.at[i].set(jnp.where(al, jnp.stack([fy, fx]), -1))
        adir = adir.at[i].set(jnp.where(al, d, -1))
        pmass = pmass.at[i].set(jnp.where(e_push, cmass, 0).astype(I32))
        made = made + e_att.astype(I32)
        if m3 is not None:
            (utter_next, recv_e, recv_u, tr_e, tr_u, intent, f_int, d_int) = x3
            # TRANSFER effects on the receiver (after the giver's own update)
            cr = cr.at[jt].add(give_u)
            add_e = jnp.where(e_te, n_te, 0)
            ej = energy[jt] + add_e
            exc_j = jnp.where(e_te, jnp.maximum(ej - cap, 0), 0)
            energy = energy.at[jt].set(ej - exc_j)
            heat = heat.at[pos[jt, 0] + P, pos[jt, 1] + P].add(exc_j)
            recv_e = recv_e.at[jt].add(add_e - exc_j)
            recv_u = recv_u.at[jt].add(jnp.sum(give_u, dtype=I32))
            tr_e = tr_e.at[i].set(add_e)
            tr_u = tr_u.at[i].set(jnp.sum(give_u, dtype=I32))
            if par:                                                    # 3.5: utterance right after the action
                u = utter[i]
                c_u = jnp.sum(u > 0, dtype=I32) * m3.utter_cost
                ei = energy[i]
                ok_u = al & (ei >= c_u)
                energy = energy.at[i].set(ei - jnp.where(ok_u, c_u, 0))
                heat = heat.at[new_pos[0] + P, new_pos[1] + P].add(jnp.where(ok_u, c_u, 0))
                utter_next = utter_next.at[i].set(jnp.where(ok_u, u, 0))
            if pool:                                                   # 3.8: PUSH records an intent
                intent = intent.at[i].set(pay & is_push)
                f_int = f_int.at[i].set(jnp.stack([fy, fx]))
                d_int = d_int.at[i].set(d)
            x3 = (utter_next, recv_e, recv_u, tr_e, tr_u, intent, f_int, d_int)
        if m4 is not None:
            wid_g, row = x4
            wid_g = wid_g.at[Fy, Fx].set(jnp.where(e_ins, i + 1, wid_g[Fy, Fx]))   # INSCRIBE: this slot wrote here
            # one per-slot row (each slot acts once per tick): reading (q + 1, value), the read record's source
            # (origin, writer; the L_rec symbols are gathered once after the scan), measure_q, inscribed, read_ok
            row = row.at[i].set(jnp.stack([jnp.where(e_meas, qv + 1, 0), jnp.where(e_meas, val, 0).astype(I32),
                                           o_f, w_f, jnp.where(e_meas, qv, -1), jnp.where(e_ins, n_sym, 0),
                                           e_read.astype(I32)]))
            x4 = (wid_g, row)
        return (heat, matter, bond, excite, mark, origin, stim, pos, dirs, energy, cr, sig, last_a, last_ok, ok_ev,
                rxa, front, adir, pmass, made, x3, x4), None

    x3 = ()
    if m3 is not None:
        if par:
            utter = jnp.zeros((A, BW), I32) if utter is None else jnp.asarray(utter).astype(I32).reshape(A, BW)
        x3 = (jnp.zeros((A, BW), I32), jnp.zeros(A, I32), jnp.zeros(A, I32), jnp.zeros(A, I32), jnp.zeros(A, I32),
              jnp.zeros(A, bool), jnp.zeros((A, 2), I32), jnp.zeros(A, I32))
    x4 = ()
    if m4 is not None:                         # (writer ids, per-slot v4 rows; see agent_body)
        x4 = (wid, jnp.zeros((A, 7), I32).at[:, 4].set(-1))
    init = (heat, matter, bond, excite, mark, origin, stim, pos, s["agent_dir"], energy, s["agent_carry"],
            jnp.zeros(A, I32), s["agent_last_action"], s["agent_last_ok"], jnp.zeros(A, I32), jnp.zeros(R, I32),
            jnp.full((A, 2), -1, I32), jnp.full((A,), -1, I32), jnp.zeros(A, I32), jnp.zeros((), I32), x3, x4)
    (heat, matter, bond, excite, mark, origin, stim, pos, dirs, energy, carry, sig, last_a, last_ok, ok_ev, rxa,
     front, adir, pmass, made, x3, x4), _ = lax.scan(agent_body, init, order)
    push_group = None
    if pool:                                                            # 2b: pooled PUSH resolution (3.8)
        (matter, bond, excite, mark, origin, heat, energy, last_ok, ok_ev, pmass, push_group, rec_t) = _pooled_push(
            cfg, p, order, terr_p, inb_p, matter, bond, excite, mark, origin, heat, energy, last_ok, ok_ev, pmass,
            pos, alive_b, x3[5], x3[6], x3[7], P, S_WIN, record=x4[0] if m4 is not None else None)
        if m4 is not None:                                              # v4 3.3 2b: records move with their matter
            x4 = rec_t + x4[1:]
    heat, matter, bond, excite, mark, origin, stim = (unpad(heat), unpad(matter), unpad(bond), unpad(excite),
                                                      unpad(mark), unpad(origin), unpad(stim))
    if m4 is not None:
        # records after 2b: the inscription of the content's last writer, else the start-of-tick record of its origin
        record = jnp.moveaxis(_record_at(rec0, speech0, origin, unpad(x4[0])), -1, 0)          # [L, H, W]
        # v4 3.3 step 4 / 3.5 speech FIFO (V4-6), after the signals and before deaths / respawn: every agent alive at
        # this point appends the frame it actually sent (parallel: agent_utter as charged; emit: its signal symbol),
        # oldest first from position 0; agents dead here are zeroed; with records off the FIFO is not updated
        if m4.records:
            frame = x3[0] if par else sig[:, None]
            used = (jnp.concatenate([speech0[:, Bs4:FB4], frame], axis=1) if FB4 > 0
                    else jnp.zeros((A, 0), I32))
            speech_next = jnp.concatenate([used, jnp.zeros((A, L4 - FB4), I32)], axis=1)
            speech_next = jnp.where(alive_b[:, None], speech_next, 0).astype(I32)
        else:
            speech_next = speech0

    # ---------------------------------------------------------------- 3. signals; 4. deaths
    died = alive_b & (energy == 0)
    drop = jnp.where(died[:, None], carry, 0)
    matter = matter.at[:, pos[:, 0], pos[:, 1]].add(drop.T)
    carry = jnp.where(died[:, None], 0, carry)
    alive_new = jnp.where(died, 0, alive).astype(I32)
    born = None
    births_energy = jnp.zeros((), I64)
    if m3 is not None and m3.respawn:                                      # v3 3.9 / M7 (ref.step3.phase_respawn)
        (alive_new, pos, dirs, energy, carry, last_a, last_ok, sig, x3, born, respawn_next,
         births_energy) = _respawn(cfg, p, t, terrain, matter, alive_new, died, pos, dirs, energy, carry, last_a,
                                   last_ok, sig, x3, s["agent_respawn"])

    # ---------------------------------------------------------------- 5. environment
    notrock_c = terrain != ROCK
    heat = heat + p["sun"]                                                      # 5.1
    energy_in = jnp.sum(p["sun"].astype(I64))
    sy, sx, sk = p["src_y"], p["src_x"], p["src_species"]                      # 5.2 (C1)
    fire_src = ((p["src_valid"] != 0) & ((t + p["src_phase"].astype(I64)) % p["src_period"].astype(I64) == 0)
                & (terrain[sy, sx] != ROCK))
    matter = matter.at[sk, sy, sx].add(fire_src.astype(I32))
    atoms_in = jnp.sum(jnp.where(fire_src[:, None], p["species_comp"][sk].astype(I64), 0), axis=0)
    energy_in = energy_in + jnp.sum(jnp.where(fire_src, p["species_mu"][sk].astype(I64), 0))
    energy_in = energy_in + births_energy                                        # v3 M7: births are a source
    fire_cost = jnp.zeros((), I64)

    # 5.3 excitation (simultaneous, from pre-step excite) -------------------------------------------------------
    ex_fired = jnp.zeros((), I32)
    if m2.excitation:
        e = excite
        bE, bS = bond[0], bond[1]
        exv = _sat_dot(matter, p["species_excit"])
        ihv = _sat_dot(matter, p["species_inhib"])
        excitable = notrock_c & (exv >= p["ex_min"])
        src = jnp.where(e == 1, jnp.where(ihv >= p["ih_min"], -1, 1), 0).astype(I32)
        nbs = ((_shift(bS, 1, 0), _shift(src, 1, 0)),          # north neighbour: bond owned by it (south channel)
               (bE, _shift(src, 0, -1)),                        # east
               (bS, _shift(src, -1, 0)),                        # south
               (_shift(bE, 0, 1), _shift(src, 0, 1)))           # west
        inp = stim
        for bnd, sn in nbs:
            inp = inp + bnd * sn
        if m2.contact_conduction:                               # L1: weight 1 across unbonded edges
            cc = _sat_dot(matter, p["species_econd"]) >= p["econd_min"]
            ccn = (_shift(cc, 1, 0, False), _shift(cc, 0, -1, False), _shift(cc, -1, 0, False),
                   _shift(cc, 0, 1, False))
            for (bnd, sn), cn in zip(nbs, ccn):
                inp = inp + jnp.where((bnd == 0) & cc & cn, sn, 0)
        th = jnp.maximum(1, p["ex_threshold_base"] - _sat_dot(matter, p["species_excitability"]))    # L6
        ex_e = p["ex_energy"]
        fire = ((e == 0) & excitable & (heat >= ex_e + 1)                                      # L5
                & ((inp >= th) | ((heat >= p["ex_fire_heat"]) & (inp >= 0))))
        refr = -p["ex_refractory"]
        e_new = jnp.where(fire, 1, jnp.where(e == 1, refr, jnp.where((e <= 0) & (inp < 0), refr,
                                                                       jnp.where(e < 0, e + 1, 0))))
        heat = heat - jnp.where(fire, ex_e + 1, 0) + jnp.where(e == 1, ex_e, 0)
        excite = e_new.astype(I32)
        ex_fired = jnp.sum(fire, dtype=I32)
        fire_cost = ex_fired.astype(I64)

    # 5.4 spontaneous reactions (index order, at most once per cell; excitation-coupled activation) --------------
    act = p["rx_activation"]
    ex_drop = p["rx_ex_drop"]
    cond_all = _law_conditions(cfg, p, heat, excite, bond, matter)  # L15 snapshot [R_max, H, W] or None
    excited_now = excite == 1

    def rx_one(matter, heat, r_idx, reac_r, delta_r, act_r, drop_r, cat_r, hc_r, de_r, ok_r):
        if m2.ex_chem:
            act_c = jnp.where(excited_now, jnp.maximum(0, act_r - drop_r), act_r)
        else:
            act_c = act_r
        cond = notrock_c & ok_r & (heat >= act_c) & (heat + de_r >= 0)
        catv = matter[0]
        for k in range(K):
            cond = cond & (matter[k] >= reac_r[k])
            if k:
                catv = jnp.where(cat_r == k, matter[k], catv)
        cond = cond & ((~hc_r) | (catv >= 1))
        if cond_all is not None:
            cond = cond & cond_all[r_idx]
        cond = lax.optimization_barrier(cond)
        matter = matter + jnp.where(cond[None], delta_r[:, None, None], 0)
        heat = heat + jnp.where(cond, de_r, 0)
        matter, heat = lax.optimization_barrier((matter, heat))
        return matter, heat, jnp.sum(cond, dtype=I32)

    rx_args = (jnp.arange(R, dtype=I32), reac, rx_delta, act, ex_drop, cat_c, has_cat, de, rx_valid)
    if R <= RX_UNROLL_MAX:
        counts = []
        for r in range(R):
            matter, heat, n = rx_one(matter, heat, *(a_[r] for a_ in rx_args))
            counts.append(n)
        rx_cell = jnp.stack(counts) if R else jnp.zeros(0, I32)
    else:
        def rx_body(mh, r_args):
            m_, h_, n = rx_one(*mh, *r_args)
            return (m_, h_), n
        (matter, heat), rx_cell = lax.scan(rx_body, (matter, heat), rx_args)

    # 5.5 heat diffusion (v1) ------------------------------------------------------------------------------------
    gc = jnp.minimum(16, p["terrain_cond"][terrain] + _sat_dot(matter, p["species_cond"]))
    gh = jnp.minimum(gc[:, :-1], gc[:, 1:])
    gv = jnp.minimum(gc[:-1, :], gc[1:, :])
    fh = _edge_flow(heat[:, :-1], heat[:, 1:], gh, cfg.cond_shift)
    fv = _edge_flow(heat[:-1, :], heat[1:, :], gv, cfg.cond_shift)
    heat = heat + _net_change(fh, fv)

    # 5.6 mobile matter on edges whose two cells are non-ROCK and unbonded -----------------------------------------
    free = notrock_c & (_deg(bond) == 0)
    mob = p["species_mobility"][:, None, None]
    eh = free[:, :-1] & free[:, 1:]
    ev_ = free[:-1, :] & free[1:, :]
    mh = jnp.where(eh[None], _edge_flow(matter[:, :, :-1], matter[:, :, 1:], mob, cfg.mobility_shift), 0)
    mv = jnp.where(ev_[None], _edge_flow(matter[:, :-1, :], matter[:, 1:, :], mob, cfg.mobility_shift), 0)
    matter = matter + _net_change(mh, mv)

    # 5.7 structural integrity (from the field after 5.6; releases applied at once) -------------------------------
    holds = jnp.sum(matter, axis=0, dtype=I32) > 0
    broken = jnp.zeros((), I32)
    release = jnp.zeros((H, W), I32)
    if True:                                     # integrity runs in every v2 world (no-op without bonds/marks/ex)
        affc = _sat_dot(matter, aff_k)
        new_planes = []
        for chn, (dy, dx) in ((0, (0, 1)), (1, (1, 0))):
            sb = bond[chn]
            hb = _shift(holds, -dy, -dx, False)                 # holds(b), b = the east / south neighbour
            ab = _shift(affc, -dy, -dx)
            hn = _shift(heat, -dy, -dx)
            valid = holds & hb & (affc + ab >= bond_thr)
            brk = (sb > 0) & ~valid
            melt = (sb > 0) & valid & (jnp.maximum(heat, hn) >= p["bond_melt_heat"])
            release = release + jnp.where(brk, sb * m2.bond_energy, 0) + jnp.where(melt, m2.bond_energy, 0)
            broken = broken + jnp.sum(jnp.where(brk, sb, 0), dtype=I32) + jnp.sum(melt, dtype=I32)
            new_planes.append(jnp.where(brk, 0, jnp.where(melt, sb - 1, sb)))
        bond = jnp.stack(new_planes)
    empty = ~holds
    release = release + jnp.where(empty & (excite == 1), p["ex_energy"], 0)
    excite = jnp.where(empty, 0, excite)
    mark = jnp.where(empty, 0, mark)
    if m4 is not None:                         # v4 3.3 step 6: records are cleared with their matter
        record = jnp.where(empty[None], 0, record)
    heat = heat + release

    # 5.8 radiation ----------------------------------------------------------------------------------------------
    loss = heat >> cfg.rad_shift
    heat = heat - loss
    energy_out = jnp.sum(loss.astype(I64)) + fire_cost                        # L5: firing cost to the sink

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
        "agent_last_denergy": jnp.where(alive_b, energy - energy_start, 0).astype(I32),
        "agent_age": s["agent_age"] + alive_end.astype(I32),
        "ledger_energy_in": s["ledger_energy_in"] + energy_in,
        "ledger_energy_out": s["ledger_energy_out"] + energy_out,
        "ledger_atoms_in": s["ledger_atoms_in"] + atoms_in,
        "ledger_atoms_out": s["ledger_atoms_out"],
        "cell_bond": bond,
        "cell_excite": excite,
        "cell_mark": mark,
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
        "act_front": front,
        "act_dir": adir,
        "origin": origin,
        "ex_fired": ex_fired,
        "bond_units_made": made,
        "bond_units_broken": broken,
        "push_mass": pmass,
        "vm_steps": jnp.zeros(A, I32),            # L11: no VM in jaxb (EXEC charged and fails)
        "vm_status": jnp.zeros(A, I32),
    }
    if m3 is not None:                           # v3 3.1 / 3.10 (appended)
        (utter_next, recv_e, recv_u, tr_e, tr_u, _, _, _) = x3
        sent = jnp.any(utter_next > 0, axis=1) if par else (sig > 0)
        heard = delivery(cfg, p, terrain, pos, alive_new != 0)
        out["agent_utter"] = utter_next
        out["agent_recv_energy"] = recv_e
        out["agent_recv_units"] = recv_u
        out["agent_respawn"] = respawn_next if born is not None else s["agent_respawn"]
        if born is not None:                   # newborn: age 0 at birth, then aged in step 6 like everyone alive
            out["agent_age"] = jnp.where(born, 1, out["agent_age"]).astype(I32)
        events["utter"] = utter_next
        events["heard_count"] = jnp.sum(heard & sent[None, :], axis=1, dtype=I32)
        events["transfer_e"] = tr_e
        events["transfer_units"] = tr_u
        events["push_group"] = push_group if push_group is not None else jnp.full(A, -1, I32)
        events["born"] = born.astype(I32) if born is not None else jnp.zeros(A, I32)
    if m4 is not None:                           # v4 3.1 / 3.9 (appended; verify_* always present and zero, V4-3)
        row = x4[1]
        rok = row[:, 6]
        out["agent_reading"] = row[:, 0:2]
        out["agent_speech"] = speech_next
        out["agent_read"] = jnp.where((rok != 0)[:, None], _record_at(rec0, speech0, row[:, 2], row[:, 3]), 0)
        out["cell_record"] = record
        events["measure_q"] = row[:, 4]
        events["inscribed"] = row[:, 5]
        events["read_ok"] = rok
        events["verify_status"] = jnp.zeros(A, I32)
        events["verify_steps"] = jnp.zeros(A, I32)
    return out, events


def _record_at(rec0, speech0, origin, wid):
    """v4 record of contents (any shape of origin / wid): the writer's start-of-tick speech buffer if an INSCRIBE
    wrote the content this tick (wid = slot + 1), else the start-of-tick record of the content's origin cell (0 for
    an origin of -1: a cell vacated by PUSH). rec0 [L, H*W], speech0 [A, L] -> [..., L]."""
    A = speech0.shape[0]
    from_origin = jnp.where((origin >= 0)[..., None], jnp.moveaxis(rec0[:, jnp.clip(origin, 0, rec0.shape[1] - 1)],
                                                                   0, -1), 0)
    return jnp.where((wid > 0)[..., None], speech0[jnp.clip(wid - 1, 0, A - 1)], from_origin)


def _law_conditions(cfg, p, heat, excite, bond, matter):
    """Ruling L15 / contract amendment v2.1 section 1.2: every reaction's condition program evaluated ONCE per tick on
    the snapshot at the start of step 5.4 (heat and excitation after 5.3, bond degree, matter after 5.2; excitation /
    bond degree read 0 when that layer is off, as ref.conditions.snapshot), with crucible6.law.eval_jax (the budget's
    stack_max): bool [R_max, H, W]. Padded reactions carry all-NOP rows (true) and never fire anyway (rx_valid).
    None when the world's law_conditions is off (static: every program is empty = true, nothing to evaluate)."""
    from .. import law
    if not law.conditions_enabled(cfg):
        return None
    m2 = cfg.m2
    zero = jnp.zeros_like(heat)
    ex = excite if m2.excitation else zero
    deg = law.bond_degree(jnp, jnp.moveaxis(bond, 0, -1)) if m2.bonds else zero
    fields = law.cell_fields(jnp, heat, ex, deg, matter)                 # matter is species-major [K, H, W]
    fields = lax.optimization_barrier(fields)          # built once (neighbour sums), not re-derived per READ
    cond = law.eval_jax(p[m2spec.COND_PARAM], fields, int(law.budget_of(cfg).stack_max)) != 0
    # materialise the [R, H, W] masks once: unmaterialised, XLA re-derives the unrolled stack machine inside each
    # reaction's fusion (measured ~11x the isolated evaluation cost)
    return lax.optimization_barrier(cond)


_PLANE_MAJOR = ("cell_matter", "cell_bond", "cell_record")        # [H, W, n] <-> internal [n, H, W]


def to_internal(s: dict) -> dict:
    s = dict(s)
    for k in _PLANE_MAJOR:
        if k in s:
            s[k] = jnp.moveaxis(s[k], -1, -3)
    return s


def from_internal(s: dict) -> dict:
    s = dict(s)
    for k in _PLANE_MAJOR:
        if k in s:
            s[k] = jnp.moveaxis(s[k], -3, -1)
    return s
