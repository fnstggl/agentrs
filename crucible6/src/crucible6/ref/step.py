"""Reference transition (INTERFACE_CONTRACTS section 3.1), written to be read against the contract line by line.

Agents are processed one by one in ``rng.agent_order`` with plain Python control flow. The per-cell environment
processes are vectorised over cells only where cells are independent (sunlight, sources, spontaneous reactions:
each cell runs r = 0..R-1 in order, which is a sequential loop over reactions applied to every cell at once) or
where the contract defines simultaneous updates from a pre-update field (diffusion, mobile matter, radiation).
Internal arithmetic is int64; results are stored back into the schema dtypes.

Clarifications fixed here (recorded in docs/status/CD.json "contract_issues"; C1/C4 adopted in contract v1.1):
  * C1 (energy ledger of sources): a source emission brings ``species_mu[species]`` of chemical energy into the
    world, so it is added to ``ledger_energy_in`` (and ``events["energy_in"]``); without it the section 3.4 energy
    invariant cannot hold.
  * The agent-order seed is ``params["seed"]``.
  * The energy cap is applied after every charged REACT attempt (no-op unless energy > cap).
  * [v1.1, C4] ``agent_last_denergy`` covers every agent alive at the START of the tick, including agents that die
    during it (energy_after = 0, so the loss at death is visible); 0 only for agents already dead before the tick.
  * Action ids outside [0, n_actions) for alive agents raise ValueError (dead agents' entries are ignored).
  * A grid/agent quantity leaving the int32 range raises OverflowError instead of wrapping (admission keeps
    no-agent runs below 2**30).
"""
from __future__ import annotations

import numpy as np

from .. import rng, schema
from ..config import WorldConfig
from ..schema import A_MOVE, A_TURN_L, A_TURN_R, A_WAIT, DIRS, TERRAIN_ROCK

I64 = np.int64


_I32_MIN, _I32_MAX = -2 ** 31, 2 ** 31 - 1


def _i32(name: str, arr: np.ndarray) -> np.ndarray:
    """Store an int64 working array back as int32; the reference refuses to wrap silently."""
    if arr.size and (int(arr.max()) > _I32_MAX or int(arr.min()) < _I32_MIN):
        raise OverflowError(f"{name} leaves the int32 range (max {int(arr.max())}, min {int(arr.min())})")
    return arr.astype(np.int32)


def _copy_state(state: dict) -> dict:
    return {k: np.array(v, copy=True) for k, v in state.items()}


def decode_action(cfg: WorldConfig, a: int) -> tuple[str, int]:
    """Flat action id -> (kind, argument)."""
    K, S = cfg.chemistry.n_species, cfg.n_symbols
    if a == A_WAIT:
        return "WAIT", 0
    if a == A_MOVE:
        return "MOVE", 0
    if a == A_TURN_L:
        return "TURN_L", 0
    if a == A_TURN_R:
        return "TURN_R", 0
    if 4 <= a < 4 + K:
        return "GRASP", a - 4
    if 4 + K <= a < 4 + 2 * K:
        return "RELEASE", a - 4 - K
    if a == schema.a_react(cfg):
        return "REACT", 0
    if a == schema.a_heat(cfg):
        return "APPLY_HEAT", 0
    if schema.a_emit(cfg, 0) <= a < schema.a_emit(cfg, 0) + S:
        return "EMIT", a - schema.a_emit(cfg, 0)
    raise ValueError(f"action id {a} outside [0, {schema.n_actions(cfg)})")


class _World:
    """Mutable working view of one tick (always operating on copies)."""

    def __init__(self, cfg: WorldConfig, params: dict, s: dict):
        self.cfg = cfg
        self.H, self.W = cfg.height, cfg.width
        self.terrain = s["cell_terrain"]
        self.matter = s["cell_matter"].astype(I64)
        self.heat = s["cell_heat"].astype(I64)
        self.alive = s["agent_alive"].astype(I64)
        self.pos = s["agent_pos"].astype(I64)
        self.dir = s["agent_dir"].astype(I64)
        self.energy = s["agent_energy"].astype(I64)
        self.carry = s["agent_carry"].astype(I64)
        self.mass = params["species_mass"].astype(I64)

    def in_bounds(self, y: int, x: int) -> bool:
        return 0 <= y < self.H and 0 <= x < self.W

    def is_solid(self, y: int, x: int) -> bool:
        return bool(self.terrain[y, x] == TERRAIN_ROCK or
                    int(self.matter[y, x] @ self.mass) >= self.cfg.solid_mass)

    def is_occupied(self, y: int, x: int, i: int) -> bool:
        for j in range(len(self.alive)):
            if j != i and self.alive[j] == 1 and self.pos[j, 0] == y and self.pos[j, 1] == x:
                return True
        return False


def _agent_action(w: _World, params: dict, i: int, a: int, signal_next: np.ndarray, rx_agent_count: np.ndarray
                  ) -> int:
    """Section 3.1 step 2 for alive agent i. Returns ok (1/0)."""
    cfg = w.cfg
    kind, arg = decode_action(cfg, a)
    cost = schema.action_cost(cfg, a)
    if w.energy[i] < cost:
        return 0                                          # fails: no effect, nothing charged
    y, x = int(w.pos[i, 0]), int(w.pos[i, 1])
    w.energy[i] -= cost                                   # charge first; work is dissipated where the agent stands
    w.heat[y, x] += cost
    dy, dx = DIRS[int(w.dir[i])]
    fy, fx = y + dy, x + dx                               # front cell

    if kind == "WAIT":
        return 1
    if kind == "MOVE":
        if w.in_bounds(fy, fx) and not w.is_solid(fy, fx) and not w.is_occupied(fy, fx, i):
            w.pos[i] = (fy, fx)
            return 1
        return 0
    if kind == "TURN_L":
        w.dir[i] = (w.dir[i] + 3) % 4
        return 1
    if kind == "TURN_R":
        w.dir[i] = (w.dir[i] + 1) % 4
        return 1
    if kind == "GRASP":
        k = arg
        if not w.in_bounds(fy, fx) or w.terrain[fy, fx] == TERRAIN_ROCK:
            return 0
        n = min(cfg.grasp_units, int(w.matter[fy, fx, k]), cfg.carry_cap - int(w.carry[i].sum()))
        if n <= 0:
            return 0
        w.matter[fy, fx, k] -= n
        w.carry[i, k] += n
        return 1
    if kind == "RELEASE":
        k = arg
        if not w.in_bounds(fy, fx) or w.terrain[fy, fx] == TERRAIN_ROCK or w.is_occupied(fy, fx, i):
            return 0
        n = min(cfg.grasp_units, int(w.carry[i, k]))
        if n <= 0:
            return 0
        w.carry[i, k] -= n
        w.matter[fy, fx, k] += n
        return 1
    if kind == "REACT":
        ok = 0
        reactants, products = params["rx_reactants"], params["rx_products"]
        catalyst, delta_e = params["rx_catalyst"], params["rx_delta_e"]
        for r in range(reactants.shape[0]):
            if not np.all(w.carry[i] >= reactants[r]):
                continue
            c = int(catalyst[r])
            if c != -1 and w.carry[i, c] < 1:
                continue
            if w.energy[i] + int(delta_e[r]) < 0:
                continue
            w.carry[i] += products[r].astype(I64) - reactants[r].astype(I64)
            w.energy[i] += int(delta_e[r])
            rx_agent_count[r] += 1
            ok = 1
            break                                         # applied once: the first applicable reaction
        if w.energy[i] > cfg.agent_energy_cap:            # excess above the cap is released as heat at pos
            w.heat[y, x] += w.energy[i] - cfg.agent_energy_cap
            w.energy[i] = cfg.agent_energy_cap
        return ok
    if kind == "APPLY_HEAT":
        n = min(cfg.heat_units, int(w.energy[i]))
        if not w.in_bounds(fy, fx) or w.terrain[fy, fx] == TERRAIN_ROCK or n <= 0:
            return 0
        w.energy[i] -= n
        w.heat[fy, fx] += n
        return 1
    if kind == "EMIT":
        signal_next[i] = arg + 1
        return 1
    raise AssertionError(kind)


def _edge_flows(field: np.ndarray, g_vert: np.ndarray, g_horz: np.ndarray, shift: int) -> np.ndarray:
    """Net change from simultaneous flows on every vertical/horizontal neighbour edge (no wraparound):
    flow a -> b = sign(d) * ((|d| * g) >> shift), d = field_a - field_b, all from the pre-update field."""
    delta = np.zeros_like(field)
    d = field[:-1, :] - field[1:, :]                     # a = (y, x), b = (y + 1, x)
    f = np.sign(d) * ((np.abs(d) * g_vert) >> shift)
    delta[:-1, :] -= f
    delta[1:, :] += f
    d = field[:, :-1] - field[:, 1:]                     # a = (y, x), b = (y, x + 1)
    f = np.sign(d) * ((np.abs(d) * g_horz) >> shift)
    delta[:, :-1] -= f
    delta[:, 1:] += f
    return delta


def step(cfg: WorldConfig, params: dict, state: dict, actions) -> tuple[dict, dict]:
    """One tick of the world (INTERFACE_CONTRACTS 3.1). Pure: returns (new state, events); inputs untouched."""
    s = _copy_state(state)
    actions = np.asarray(actions).astype(np.int64).reshape(-1)
    A, R = cfg.n_agents, int(params["rx_reactants"].shape[0])
    NA = cfg.chemistry.n_atoms
    if actions.shape[0] != A:
        raise ValueError(f"expected {A} actions, got {actions.shape[0]}")
    t = int(s["tick"])
    w = _World(cfg, params, s)
    energy_before = w.energy.copy()
    alive_at_start = w.alive.copy()

    # 1. basal upkeep
    for i in range(A):
        if w.alive[i] == 1:
            c = min(cfg.basal_cost, int(w.energy[i]))
            w.energy[i] -= c
            w.heat[w.pos[i, 0], w.pos[i, 1]] += c

    # 2. agent actions in the per-tick order
    order = rng.agent_order(np, params["seed"], np.int64(t), A)
    signal_next = np.zeros(A, dtype=I64)
    ok = np.zeros(A, dtype=I64)
    rx_agent_count = np.zeros(R, dtype=I64)
    last_action = s["agent_last_action"].astype(I64)
    last_ok = s["agent_last_ok"].astype(I64)
    for i in (int(j) for j in order):
        if w.alive[i] != 1:
            continue                                      # dead agents' actions are ignored
        a = int(actions[i])
        ok[i] = _agent_action(w, params, i, a, signal_next, rx_agent_count)
        last_action[i] = a
        last_ok[i] = ok[i]

    # 3. signals
    agent_signal = signal_next

    # 4. deaths
    died = np.zeros(A, dtype=I64)
    for i in range(A):
        if w.alive[i] == 1 and w.energy[i] == 0:
            w.alive[i] = 0
            died[i] = 1
            w.matter[w.pos[i, 0], w.pos[i, 1]] += w.carry[i]
            w.carry[i] = 0

    # 5. environment processes
    not_rock = w.terrain != TERRAIN_ROCK
    #   5.1 sunlight
    sun = params["sun"].astype(I64)
    w.heat += sun
    energy_in = int(sun.sum())
    #   5.2 sources (chemical energy of the emitted unit enters the energy ledger: clarification C1)
    comp = params["species_comp"].astype(I64)
    mu = params["species_mu"].astype(I64)
    atoms_in = np.zeros(NA, dtype=I64)
    for sidx in range(params["src_species"].shape[0]):
        if (t + int(params["src_phase"][sidx])) % int(params["src_period"][sidx]) != 0:
            continue
        y, x, k = int(params["src_y"][sidx]), int(params["src_x"][sidx]), int(params["src_species"][sidx])
        if w.terrain[y, x] == TERRAIN_ROCK:
            continue
        w.matter[y, x, k] += 1
        atoms_in += comp[k]
        energy_in += int(mu[k])
    #   5.3 spontaneous reactions: every cell independently runs r = 0..R-1 in order, each applied at most once
    rx_cell_count = np.zeros(R, dtype=I64)
    for r in range(R):
        reac = params["rx_reactants"][r].astype(I64)
        prod = params["rx_products"][r].astype(I64)
        de = int(params["rx_delta_e"][r])
        c = int(params["rx_catalyst"][r])
        fire = not_rock.copy()
        for k in np.flatnonzero(reac):                    # matter >= reactants (species with zero need: trivially)
            fire &= w.matter[:, :, k] >= reac[k]
        if c != -1:
            fire &= w.matter[:, :, c] >= 1
        fire &= w.heat >= int(params["rx_activation"][r])
        fire &= w.heat + de >= 0
        n_fire = int(fire.sum())
        if n_fire:
            w.matter[fire] += prod - reac
            w.heat[fire] += de
        rx_cell_count[r] = n_fire
    #   5.4 heat diffusion
    tcond = params["terrain_cond"].astype(I64)
    scond = params["species_cond"].astype(I64)
    g_cell = np.minimum(16, tcond[w.terrain] + (scond * np.minimum(w.matter, 3)).sum(axis=-1))
    g_vert = np.minimum(g_cell[:-1, :], g_cell[1:, :])
    g_horz = np.minimum(g_cell[:, :-1], g_cell[:, 1:])
    w.heat = w.heat + _edge_flows(w.heat, g_vert, g_horz, cfg.cond_shift)
    #   5.5 mobile matter (edges between two non-ROCK cells only)
    mob = params["species_mobility"]
    nr_vert = (not_rock[:-1, :] & not_rock[1:, :]).astype(I64)
    nr_horz = (not_rock[:, :-1] & not_rock[:, 1:]).astype(I64)
    for k in range(mob.shape[0]):
        m = int(mob[k])
        if m <= 0:
            continue
        w.matter[:, :, k] = w.matter[:, :, k] + _edge_flows(w.matter[:, :, k], nr_vert * m, nr_horz * m,
                                                            cfg.mobility_shift)
    #   5.6 radiation
    loss = w.heat >> cfg.rad_shift
    w.heat = w.heat - loss
    energy_out = int(loss.sum())

    # 6. bookkeeping
    denergy = np.where(alive_at_start == 1, w.energy - energy_before, 0)   # v1.1: deaths this tick included
    age = s["agent_age"].astype(I64) + (w.alive == 1)

    out = {
        "tick": np.int64(t + 1),
        "cell_terrain": s["cell_terrain"],
        "cell_matter": _i32("cell_matter", w.matter),
        "cell_heat": _i32("cell_heat", w.heat),
        "agent_alive": w.alive.astype(np.int32),
        "agent_pos": w.pos.astype(np.int32),
        "agent_dir": w.dir.astype(np.int32),
        "agent_energy": _i32("agent_energy", w.energy),
        "agent_carry": _i32("agent_carry", w.carry),
        "agent_signal": agent_signal.astype(np.int32),
        "agent_last_action": last_action.astype(np.int32),
        "agent_last_ok": last_ok.astype(np.int32),
        "agent_last_denergy": _i32("agent_last_denergy", denergy),
        "agent_age": age.astype(np.int32),
        "ledger_energy_in": np.int64(int(s["ledger_energy_in"]) + energy_in),
        "ledger_energy_out": np.int64(int(s["ledger_energy_out"]) + energy_out),
        "ledger_atoms_in": (s["ledger_atoms_in"].astype(I64) + atoms_in).astype(np.int64),
        "ledger_atoms_out": s["ledger_atoms_out"].astype(np.int64),
    }
    out = {name: out[name] for name, _, _ in schema.state_fields(cfg)}
    events = {
        "actions": actions.astype(np.int32),
        "ok": np.where(alive_at_start == 1, ok, 0).astype(np.int32),
        "died": died.astype(np.int32),
        "rx_cell_count": rx_cell_count.astype(np.int32),
        "rx_agent_count": rx_agent_count.astype(np.int32),
        "energy_in": np.int64(energy_in),
        "energy_out": np.int64(energy_out),
        "atoms_in": atoms_in.astype(np.int64),
    }
    return out, events
