"""Reference transition of v3 worlds (INTERFACE_CONTRACTS_v3 section 3 with lead rulings M1-M11).

A v3 world is a v1 or v2 base world (``cfg.m2``) plus the communication / multi-agent layer (``cfg.m3``, staged in
``gen.schema3``). Order of one tick (v3 3.4):
  1 basal upkeep;
  2 agent actions in ``rng.agent_order`` (base semantics) with TRANSFER_M / TRANSFER_E (3.7); PUSH only records an
    intent when pooled PUSH is on (3.8, M6); right after agent i's own action, its utterance (3.5, parallel mode);
  2b pooled PUSH resolution (3.8);
  3 signals (v1, emit mode), agent_utter = utter_next, agent_recv_* = recv_next;
  4 deaths (v1), then the respawn countdown and births (3.9, M7);
  5 environment processes (base: v1 5.1-5.6 or v2 5.1-5.8, unchanged);
  6 bookkeeping (v1.1).
Delivery (3.6, M2) is a pure function of the end-of-tick state: ``delivery(cfg, params, state)``.

Readings fixed here (docs/status/CD.json "contract_issues_v3"):
  * parallel mode: EMIT ids are charged ``emit_cost`` and fail (L12); emit mode: EMIT costs ``utter_cost``.
  * a pooled-push intent whose own seed or size check fails is resolved alone (others stay unresolved); the group id
    reported in ``push_group`` is the slot of the intent that formed the group; members get push_mass on success.
  * respawn: dead slots with a running counter count down in step 4 (after this tick's deaths, which start their
    counter at respawn_delay); a slot whose counter reaches 0 is born this tick; newborns get age 0 and step 6 then
    ages them like every alive agent (age 1 at the end of the birth tick); last_action WAIT, last_ok 1.
  * line of sight: the Bresenham cells strictly between sender and receiver (sender to receiver); any ROCK blocks.
"""
from __future__ import annotations

import numpy as np

from .. import rng, schema
from ..gen import schema3
from ..schema import A_WAIT, DIRS, TERRAIN_ROCK
from .step import (I64, _agent_action, _i32, _World, charge, env_v1, finish_v1, phase_actions, phase_basal,
                   phase_deaths, prepare, v1_events)


# ---------------------------------------------------------------------------------------------- delivery (3.6)
def bresenham(a: tuple, b: tuple) -> list[tuple[int, int]]:
    """Lattice cells strictly between a and b on the Bresenham line from a to b."""
    (y0, x0), (y1, x1) = a, b
    dy, dx = abs(y1 - y0), abs(x1 - x0)
    sy, sx = (1 if y1 > y0 else -1), (1 if x1 > x0 else -1)
    err = dx - dy
    y, x = y0, x0
    out = []
    while (y, x) != (y1, x1):
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
        if (y, x) != (y1, x1):
            out.append((y, x))
    return out


def speaking(cfg, state) -> np.ndarray:
    """bool[A]: slots that sent something during the last tick (alive)."""
    alive = np.asarray(state["agent_alive"]) == 1
    if schema3.bandwidth(cfg) == 0:
        return alive & (np.asarray(state["agent_signal"]) > 0)
    return alive & (np.asarray(state["agent_utter"]) > 0).any(axis=1)


def reach(cfg, params, state) -> np.ndarray:
    """bool[A(sender), A(receiver)]: the geometric part of delivery (3.6, M2) in the end-of-tick state, whether or
    not the sender spoke: i != j, both alive, Chebyshev distance <= comm_range (or comm_range = -1), no ROCK on the
    Bresenham cells strictly between them (sender to receiver; when line_of_sight) and j's profile has messages."""
    m3 = schema3.m3_of(cfg)
    A = cfg.n_agents
    alive = np.asarray(state["agent_alive"]) == 1
    prof = [int(p) for p in np.asarray(params["agent_profile"])]
    pos = np.asarray(state["agent_pos"]).astype(int)
    terrain = np.asarray(state["cell_terrain"])
    out = np.zeros((A, A), bool)
    for i in range(A):
        if not alive[i]:
            continue
        for j in range(A):
            if j == i or not alive[j] or not m3.profiles[prof[j]].messages:
                continue
            d = int(np.abs(pos[i] - pos[j]).max())
            if m3.comm_range >= 0 and d > m3.comm_range:
                continue
            if m3.line_of_sight and any(terrain[c] == TERRAIN_ROCK
                                        for c in bresenham(tuple(pos[i]), tuple(pos[j]))):
                continue
            out[i, j] = True
    return out


def delivery(cfg, params, state) -> np.ndarray:
    """bool[A(sender), A(receiver)] of the end-of-tick state: ``reach`` and the sender spoke (a non-silent
    agent_utter frame, or agent_signal > 0 in emit mode). ``events["heard_count"]`` is its column sum."""
    return reach(cfg, params, state) & speaking(cfg, state)[:, None]


def sent_frames(cfg, state) -> np.ndarray:
    """int32[A, B]: what each slot sent during the last tick (agent_utter; emit mode: agent_signal as one symbol)."""
    if schema3.bandwidth(cfg) == 0:
        return np.asarray(state["agent_signal"]).astype(np.int32).reshape(-1, 1).copy()
    return np.asarray(state["agent_utter"]).astype(np.int32).copy()


def inbox(cfg, params, state, deliver_filter=None) -> np.ndarray:
    """int32[A(receiver), A(sender), B]: the symbols receiver j perceives from sender i after the tick that produced
    ``state`` (0 = nothing; a sender out of reach shows all zeros). The input of the v3 observation (3.6, 4.2).

    ``deliver_filter`` is the optional RECEIVER-SIDE delivery filter of the evaluation controls (evalx.comm.controls,
    contract v3 8.3): a callable ``f(sent[A, B]) -> int32[A, B]`` (what every receiver gets from each sender slot;
    e.g. ``lambda sent: ctl.deliver(episode, tick, sent)`` for an ``OnlineControl``) or ``-> int32[A, A, B]`` (per
    receiver: [receiver, sender, B]). Filtered frames are delivered by ``reach`` of the real world state, so a
    filter can silence, replace, shuffle or delay what listeners SEE but cannot change who is within reach. Pure:
    the world state, speakers' costs, events and every hashed field are untouched (the filter only ever sees a
    copy of the sent frames)."""
    sent = sent_frames(cfg, state)
    A, B = sent.shape
    frames = np.broadcast_to(sent, (A, A, B))
    if deliver_filter is not None:
        f = np.asarray(deliver_filter(sent.copy()))
        if f.shape == (A, B):
            frames = np.broadcast_to(f, (A, A, B))
        elif f.shape == (A, A, B):
            frames = f
        else:
            raise ValueError(f"deliver_filter must return [A, B] = {(A, B)} or [A, A, B], got {f.shape}")
        if (frames < 0).any() or (frames > cfg.n_symbols).any():
            raise ValueError(f"filtered symbols must be in [0, {cfg.n_symbols}]")
    mask = reach(cfg, params, state).T[:, :, None]                 # [receiver, sender, 1]
    return np.where(mask, frames, 0).astype(np.int32)


# ---------------------------------------------------------------------------------------------- the agent phase
def _front(w, i):
    d = int(w.dir[i])
    return (int(w.pos[i, 0]) + DIRS[d][0], int(w.pos[i, 1]) + DIRS[d][1]), d


def _target(w, i):
    """The alive agent j != i on i's front cell, or None."""
    (fy, fx), _ = _front(w, i)
    for j in range(len(w.alive)):
        if j != i and w.alive[j] == 1 and w.pos[j, 0] == fy and w.pos[j, 1] == fx:
            return j
    return None


def _transfer(w, cfg, i: int, kind: str, k: int) -> int:
    """3.7 for alive agent i (cost already charged)."""
    m3 = cfg.m3
    j = _target(w, i)
    if j is None:
        return 0
    if kind == "TRANSFER_M":
        n = min(cfg.grasp_units, int(w.carry[i, k]), cfg.carry_cap - int(w.carry[j].sum()))
        if n <= 0:
            return 0
        w.carry[i, k] -= n
        w.carry[j, k] += n
        w.v3_recv_units[j] += n
        w.v3_transfer_units[i] += n
        return 1
    n = min(m3.transfer_energy, int(w.energy[i]) - 1)          # the giver keeps at least 1
    if n <= 0:
        return 0
    w.energy[i] -= n
    w.energy[j] += n
    excess = max(0, int(w.energy[j]) - cfg.agent_energy_cap)
    if excess:
        w.energy[j] -= excess
        w.heat[w.pos[j, 0], w.pos[j, 1]] += excess
    w.v3_recv_energy[j] += n - excess
    w.v3_transfer_e[i] += n
    return 1


def make_handler(cfg, base_handler, utter, decode=None):
    """Agent-phase handler for v3 worlds: TRANSFER, pooled-PUSH intents, EMIT by channel mode, base actions, then
    the agent's utterance (parallel mode). ``decode`` (default schema3.decode) lets a v4 world pass its own ids to
    ``base_handler``."""
    m3 = cfg.m3
    pooled = bool(cfg.m2 is not None and cfg.m2.push and m3.push_pool)
    parallel = m3.channel == "parallel"
    decode = schema3.decode if decode is None else decode

    def act(w, params, i, a, signal_next, rx_agent_count):
        kind, arg = decode(cfg, a)
        f, d = _front(w, i)
        intercepted = kind in ("TRANSFER_M", "TRANSFER_E", "EMIT") or (kind == "PUSH" and pooled)
        if intercepted and hasattr(w, "act_front"):
            w.act_front[i] = f
            w.act_dir[i] = d
        if kind in ("TRANSFER_M", "TRANSFER_E"):
            ok = _transfer(w, cfg, i, kind, arg) if (charge(w, i, m3.transfer_cost) and m3.transfer) else 0
        elif kind == "PUSH" and pooled:
            ok = 0
            if charge(w, i, cfg.m2.push_cost):
                w.v3_intents.append((i, f, d))                 # resolved in 2b (last_ok set there)
        elif kind == "EMIT":
            if parallel:
                charge(w, i, schema.action_cost(cfg, a))       # L12: charged and fails
                ok = 0
            elif charge(w, i, m3.utter_cost):                  # emit mode: v1 EMIT with utter_cost
                signal_next[i] = arg + 1
                ok = 1
            else:
                ok = 0
        else:
            ok = base_handler(w, params, i, a, signal_next, rx_agent_count)
        if parallel:                                           # 3.5: the utterance right after the action
            u = utter[i]
            n = int((u > 0).sum())
            c = n * m3.utter_cost
            if int(w.energy[i]) >= c:
                w.energy[i] -= c
                w.heat[w.pos[i, 0], w.pos[i, 1]] += c
                w.v3_utter_next[i] = u
            else:
                w.v3_utter_next[i] = 0                         # the whole utterance is lost
        return ok
    return act


# ---------------------------------------------------------------------------------------------- 2b pooled PUSH
def phase_pooled_push(cfg, w, acts: dict) -> None:
    """3.8: resolve the recorded intents in agent order."""
    from .step2 import flood, translate
    m2 = cfg.m2
    N = m2.push_max_cells
    resolved = set()
    intents = w.v3_intents
    for i, f, d in intents:
        if i in resolved:
            continue
        fy, fx = f
        if not w.in_bounds(fy, fx) or w.terrain[fy, fx] == TERRAIN_ROCK or not (w.holds(fy, fx) or w.deg(fy, fx) > 0):
            resolved.add(i)
            continue
        C = flood(w.bond, fy, fx, N)
        cells = [(int(cy), int(cx)) for cy, cx in zip(*np.nonzero(C))]
        if len(cells) > N:
            resolved.add(i)
            continue
        # G = {j unresolved : d_j = d_i and f_j in C}; an off-grid front cell is never in C (explicit bounds check:
        # a negative index would wrap to the far edge, an index of H / W would raise)
        group = [j for j, (gy, gx), dj in intents
                 if j not in resolved and dj == d and w.in_bounds(gy, gx) and C[gy, gx]]
        resolved.update(group)
        for j in group:
            w.v3_push_group[j] = i
        dy, dx = DIRS[d]
        good = True
        for cy, cx in cells:
            if w.occupied_by_any(cy, cx):
                good = False
                break
            ty, tx = cy + dy, cx + dx
            if not w.in_bounds(ty, tx) or w.terrain[ty, tx] == TERRAIN_ROCK:
                good = False
                break
            if not C[ty, tx] and (w.holds(ty, tx) or w.deg(ty, tx) > 0 or w.excite[ty, tx] != 0 or
                                  w.occupied_by_any(ty, tx)):
                good = False
                break
        mass_c = sum(int(w.matter[c] @ w.mass) for c in cells)
        if not good or mass_c > len(group) * m2.push_force:
            continue
        work = 1 + (mass_c >> (m2.push_mass_shift + (len(group) - 1).bit_length()))
        if any(int(w.energy[j]) < work for j in group):
            continue
        for j in group:
            w.energy[j] -= work
            w.heat[w.pos[j, 0], w.pos[j, 1]] += work
            acts["ok"][j] = 1
            acts["last_ok"][j] = 1
            w.push_mass[j] = mass_c
        translate(w, cells, dy, dx)                    # v4: records move with their matter


# ---------------------------------------------------------------------------------------------- respawn (3.9)
def phase_respawn(cfg, params, w, acts, died, t: int) -> int:
    """Countdown of dead slots and births; returns the energy booked into ledger_energy_in."""
    m3 = cfg.m3
    if not m3.respawn:
        return 0
    A, H, W = cfg.n_agents, cfg.height, cfg.width
    booked = 0
    order = None
    for j in range(A):
        if w.alive[j] == 1 or died[j] == 1 or w.v3_respawn[j] <= 0:
            continue
        w.v3_respawn[j] -= 1
        if w.v3_respawn[j] > 0:
            continue
        if order is None:
            keys = rng.hash4(np, params["seed"], np.int64(t), rng.STREAM_ENV, np.arange(H * W, dtype=np.uint32))
            order = np.lexsort((np.arange(H * W), keys))
        cell = None
        for c in order:
            y, x = int(c) // W, int(c) % W
            if w.terrain[y, x] == TERRAIN_ROCK or w.is_solid(y, x) or w.is_occupied(y, x, -1):
                continue
            cell = (y, x)
            break
        if cell is None:
            w.v3_respawn[j] = 1                               # no free cell: retry next tick
            continue
        w.alive[j] = 1
        w.pos[j] = cell
        w.dir[j] = int(rng.hash4(np, params["seed"], np.int64(t), rng.STREAM_ENV, np.uint32(H * W + j))) % 4
        e = schema3.respawn_energy(cfg)
        w.energy[j] = e
        w.carry[j] = 0
        w.v3_age_reset[j] = 1
        w.v3_utter_next[j] = 0
        acts["last_action"][j] = A_WAIT
        acts["last_ok"][j] = 1
        acts["signal_next"][j] = 0
        w.v3_born[j] = 1
        booked += e
    for j in range(A):
        if died[j] == 1:
            w.v3_respawn[j] = max(1, int(m3.respawn_delay))
    return booked


# ---------------------------------------------------------------------------------------------- the v3 tick
def _check_utter(cfg, utter) -> np.ndarray:
    A, B = cfg.n_agents, schema3.bandwidth(cfg)
    if B == 0:
        if utter is not None and np.asarray(utter).size:
            raise ValueError("emit mode: utter must be None")
        return np.zeros((A, 0), I64)
    if utter is None:
        raise ValueError("parallel mode: utter[A, B] is required (zeros = silent)")
    u = np.asarray(utter).astype(I64).reshape(A, B)
    if (u < 0).any() or (u > cfg.n_symbols).any():
        raise ValueError(f"utterance symbols must be in [0, {cfg.n_symbols}]")
    return u


def step_v3(cfg, params: dict, state: dict, actions, utter=None, *, environment: bool = True,
            _ext=None) -> tuple[dict, dict]:
    """One tick of a v3 world. Pure: returns (state, events); inputs untouched.

    ``environment=False`` skips step 6 (environment processes: sunlight, sources, reactions, conduction, mobility,
    integrity, radiation) and is NOT a world transition: it is a diagnostic for per-tick counterfactual oracles
    (e.g. E7.C1's silent-speaker re-run), whose end-of-tick comparison otherwise also sees the utterance heat spread
    by conduction and radiation. Bookkeeping (tick, ages, ledgers, events) runs as usual, so the invariants hold.

    ``_ext`` is the v4 layer (``ref.step4.V4Layer``): its own action ids, working fields, the speech FIFO (step 4)
    and the v4 state fields / events; None for v3 worlds."""
    from .step2 import _agent_action_v2, _World2, env_v2, finish_v2
    m3 = cfg.m3
    utter = _check_utter(cfg, utter)
    s, actions = prepare(cfg, params, state, actions, cfg.n_agents)
    n_act = schema3.n_actions(cfg) if _ext is None else _ext.n_actions
    for a, al in zip(actions, s["agent_alive"]):
        if al == 1 and not 0 <= int(a) < n_act:
            raise ValueError(f"action id {int(a)} outside [0, {n_act})")
    t = int(s["tick"])
    v2 = cfg.m2 is not None
    w = _World2(cfg, params, s) if v2 else _World(cfg, params, s)
    A, B = cfg.n_agents, schema3.bandwidth(cfg)
    w.v3_utter_next = np.zeros((A, B), I64)
    w.v3_recv_energy = np.zeros(A, I64)
    w.v3_recv_units = np.zeros(A, I64)
    w.v3_transfer_e = np.zeros(A, I64)
    w.v3_transfer_units = np.zeros(A, I64)
    w.v3_intents = []
    w.v3_push_group = np.full(A, -1, I64)
    w.v3_born = np.zeros(A, I64)
    w.v3_age_reset = np.zeros(A, I64)
    w.v3_respawn = s["agent_respawn"].astype(I64)
    energy_before = w.energy.copy()
    alive_at_start = w.alive.copy()
    base = _agent_action_v2 if v2 else _agent_action
    if _ext is not None:
        _ext.init(w, s, t)
        base = _ext.wrap(base)
    phase_basal(w)                                                                     # 1
    # v3 worlds keep the 3-argument call (evaluator instrumentation, e.g. evalx.proc_e7.transfer_probe, wraps it)
    handler = make_handler(cfg, base, utter) if _ext is None else make_handler(cfg, base, utter, _ext.decode)
    acts = phase_actions(w, params, s, actions, t, handler)                            # 2
    if w.v3_intents:
        phase_pooled_push(cfg, w, acts)                                                # 2b
    if _ext is not None:
        _ext.speech_fifo(w, acts)                                                      # 3 (v4: speech FIFO)
    died = phase_deaths(w)                                                             # 4
    births = phase_respawn(cfg, params, w, acts, died, t)                              # 4 (3.9)
    if environment:
        env = env_v2(cfg, params, w, t) if v2 else env_v1(cfg, params, w, t)           # 5
    else:
        env = {"energy_in": 0, "atoms_in": np.zeros(cfg.chemistry.n_atoms, I64), "fired": 0, "broken": 0,
               "rx_cell_count": np.zeros(int(params["rx_reactants"].shape[0]), I64), "energy_out": 0}
    env["energy_in"] += births                                                         # M7: explicit source
    if v2:
        out, ev = finish_v2(cfg, s, w, acts, energy_before, alive_at_start, died, actions, env)
    else:
        out = finish_v1(cfg, s, w, acts, energy_before, alive_at_start, env["energy_in"], env["energy_out"],
                        env["atoms_in"])
        ev = v1_events(actions, acts, alive_at_start, died, env["rx_cell_count"], env["energy_in"],
                       env["energy_out"], env["atoms_in"])
    if w.v3_age_reset.any():                                                           # newborn: age 0 at birth
        out["agent_age"] = np.where(w.v3_age_reset == 1, 1, out["agent_age"]).astype(np.int32)
    out["agent_utter"] = w.v3_utter_next.astype(np.int32).reshape(A, B)
    out["agent_recv_energy"] = _i32("agent_recv_energy", w.v3_recv_energy)
    out["agent_recv_units"] = _i32("agent_recv_units", w.v3_recv_units)
    out["agent_respawn"] = w.v3_respawn.astype(np.int32)
    if _ext is not None:
        _ext.finish(w, out)
    out = {name: out[name] for name, _, _ in (schema3.state_fields(cfg) if _ext is None else _ext.state_fields)}
    heard = delivery(cfg, params, out)
    ev.update({
        "utter": w.v3_utter_next.astype(np.int32).reshape(A, B),
        "heard_count": heard.sum(axis=0).astype(np.int32),
        "transfer_e": w.v3_transfer_e.astype(np.int32),
        "transfer_units": w.v3_transfer_units.astype(np.int32),
        "push_group": w.v3_push_group.astype(np.int32),
        "born": w.v3_born.astype(np.int32),
    })
    if _ext is not None:
        _ext.events(w, ev)
    return out, ev
