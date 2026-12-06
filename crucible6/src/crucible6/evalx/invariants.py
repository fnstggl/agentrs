"""E2 transition checker: declared invariants and resource accounting of one tick (INTERFACE_CONTRACTS 3.1, 3.4).

``TransitionChecker(cfg, params, state0)`` is fed every transition ``(state_prev, actions, state_next, events)`` and
returns the names of the checks that failed for that tick. It is written independently of the backends from the
contract text (it never calls a step function), computes balances with exact Python/int64 integers, and counts
coverage (what the tick actually exercised) so a zero-violation result can be read against what was tested.

Check groups (each name is reported separately):

contract 3.4 (declared invariants, relative to state0 through the ledgers; via ``ref.invariants``, which is a pure
function of states and params): energy_balance, atom_balance, nonnegative, one_alive_agent_per_cell,
agents_in_bounds, agents_not_on_rock, rock_holds_no_matter; plus no_move_into_solid (an agent that changed cell
entered a cell that was ROCK, or whose matter mass at the time of the move was provably >= solid_mass: pre-tick mass
minus everything other agents could have grasped from it this tick; sound, so never a false alarm).

resource accounting (this tick against its events): tick_energy_accounting (E_next - E_prev = energy_in -
energy_out), tick_atom_accounting (atoms_next - atoms_prev = atoms_in), ledger_matches_events (ledger deltas equal
the events; ledger_atoms_out never moves: M1 has no matter sinks), events_nonnegative.

lifecycle and kinematics (contract 3.1 consequences): tick_increment, terrain_static, no_resurrection,
dead_agents_inert (dead agents hold no energy or carry and do not move or turn), death_events_consistent,
energy_cap, moves_single_step (a cell change only by a successful MOVE, one step in the facing direction),
turn_rules (heading changes only by a successful TURN, by the declared rotation), signal_rules (signal = s + 1 iff a
successful EMIT(s), else 0), action_record (last_action/last_ok of agents alive at the start equal the events),
denergy_rule (agent_last_denergy = energy change over the tick for agents alive at the start, 0 otherwise).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .. import schema
from ..config import WorldConfig
from ..ref.invariants import invariants as ref_invariants
from ..ref.invariants import total_atoms, total_energy
from ..schema import A_MOVE, A_TURN_L, A_TURN_R, DIRS, TERRAIN_ROCK

CONTRACT_CHECKS = ("energy_balance", "atom_balance", "nonnegative", "one_alive_agent_per_cell", "agents_in_bounds",
                   "agents_not_on_rock", "rock_holds_no_matter", "no_move_into_solid")
ACCOUNTING_CHECKS = ("tick_energy_accounting", "tick_atom_accounting", "ledger_matches_events", "events_nonnegative")
LIFECYCLE_CHECKS = ("tick_increment", "terrain_static", "no_resurrection", "dead_agents_inert",
                    "death_events_consistent", "energy_cap", "moves_single_step", "turn_rules", "signal_rules",
                    "action_record", "denergy_rule")
ALL_CHECKS = CONTRACT_CHECKS + ACCOUNTING_CHECKS + LIFECYCLE_CHECKS

_REF_MAP = {"energy_ok": "energy_balance", "atoms_ok": "atom_balance", "nonnegative_ok": "nonnegative",
            "one_agent_per_cell_ok": "one_alive_agent_per_cell", "agents_in_bounds_ok": "agents_in_bounds",
            "agents_not_on_rock_ok": "agents_not_on_rock", "rock_holds_no_matter_ok": "rock_holds_no_matter"}


def certainly_solid_at_move(cfg: WorldConfig, mass: np.ndarray, sp: dict, ev: dict, i: int, y: int, x: int) -> bool:
    """True iff cell (y, x) was certainly solid when agent i acted this tick: ROCK, or matter mass >= solid_mass even
    after removing every unit that other agents' successful GRASPs could have taken from it (only GRASP removes
    matter during the action phase; reactions conserve mass and run after actions). Sound: never a false alarm."""
    if sp["cell_terrain"][y, x] == TERRAIN_ROCK:
        return True
    K = cfg.chemistry.n_species
    m = int(sp["cell_matter"][y, x].astype(np.int64) @ mass)
    acts, ok = ev["actions"], ev["ok"]
    for j in range(cfg.n_agents):
        if j == i or not sp["agent_alive"][j] or not ok[j]:
            continue
        a = int(acts[j])
        if 4 <= a < 4 + K:
            dy, dx = DIRS[int(sp["agent_dir"][j])]
            if int(sp["agent_pos"][j, 0]) + dy == y and int(sp["agent_pos"][j, 1]) + dx == x:
                m -= cfg.grasp_units * int(mass[a - 4])
    return m >= cfg.solid_mass


class TransitionChecker:
    def __init__(self, cfg: WorldConfig, params: dict, state0: dict):
        self.cfg, self.params, self.s0 = cfg, params, state0
        K = cfg.chemistry.n_species
        self.mass = params["species_mass"].astype(np.int64)
        self.cat = params["rx_catalyst"].astype(np.int64)
        self.de = params["rx_delta_e"].astype(np.int64)
        self.a_react, self.a_heat = schema.a_react(cfg), schema.a_heat(cfg)
        self.a_emit0 = schema.a_emit(cfg, 0)
        self.K = K
        self.coverage: Counter = Counter()
        self.ticks = 0
        self._e_prev = None
        self._a_prev = None

    # ------------------------------------------------------------------ main
    def check(self, sp: dict, actions, sn: dict, ev: dict) -> list[str]:
        cfg, p = self.cfg, self.params
        A, H, W = cfg.n_agents, cfg.height, cfg.width
        bad: list[str] = []
        self.ticks += 1
        # contract 3.4 relative to state0
        rep = ref_invariants(cfg, p, self.s0, sn)
        for k, name in _REF_MAP.items():
            if not rep[k]:
                bad.append(name)
        # per-tick accounting
        e_prev = total_energy(p, sp) if self._e_prev is None else self._e_prev
        a_prev = total_atoms(p, sp) if self._a_prev is None else self._a_prev
        e_next, a_next = total_energy(p, sn), total_atoms(p, sn)
        self._e_prev, self._a_prev = e_next, a_next
        e_in, e_out = int(ev["energy_in"]), int(ev["energy_out"])
        atoms_in = np.asarray(ev["atoms_in"]).astype(np.int64)
        if e_next - e_prev != e_in - e_out:
            bad.append("tick_energy_accounting")
        if not np.array_equal(a_next - a_prev, atoms_in):
            bad.append("tick_atom_accounting")
        led_ok = (int(sn["ledger_energy_in"]) - int(sp["ledger_energy_in"]) == e_in and
                  int(sn["ledger_energy_out"]) - int(sp["ledger_energy_out"]) == e_out and
                  np.array_equal(sn["ledger_atoms_in"].astype(np.int64) - sp["ledger_atoms_in"].astype(np.int64),
                                 atoms_in) and
                  np.array_equal(sn["ledger_atoms_out"], sp["ledger_atoms_out"]))
        if not led_ok:
            bad.append("ledger_matches_events")
        if (e_in < 0 or e_out < 0 or atoms_in.min(initial=0) < 0 or np.asarray(ev["rx_cell_count"]).min(initial=0) < 0
                or np.asarray(ev["rx_agent_count"]).min(initial=0) < 0):
            bad.append("events_nonnegative")
        # lifecycle and kinematics
        if int(sn["tick"]) != int(sp["tick"]) + 1:
            bad.append("tick_increment")
        if not np.array_equal(sn["cell_terrain"], sp["cell_terrain"]):
            bad.append("terrain_static")
        alive_p, alive_n = sp["agent_alive"] == 1, sn["agent_alive"] == 1
        if np.any(alive_n & ~alive_p):
            bad.append("no_resurrection")
        dead_n = ~alive_n
        if (np.any(sn["agent_energy"][dead_n] != 0) or np.any(sn["agent_carry"][dead_n] != 0) or
                np.any(sn["agent_pos"][~alive_p] != sp["agent_pos"][~alive_p]) or
                np.any(sn["agent_dir"][~alive_p] != sp["agent_dir"][~alive_p])):
            bad.append("dead_agents_inert")
        died = np.asarray(ev["died"]) == 1
        if not np.array_equal(died, alive_p & ~alive_n):
            bad.append("death_events_consistent")
        if np.any(sn["agent_energy"][alive_n] > cfg.agent_energy_cap):
            bad.append("energy_cap")
        acts = np.asarray(ev["actions"]).astype(np.int64)
        ok = np.asarray(ev["ok"]).astype(np.int64)
        moved_bad = turn_bad = sig_bad = rec_bad = solid_bad = False
        for i in range(A):
            if not alive_p[i]:
                if sn["agent_signal"][i] != 0:
                    sig_bad = True
                continue
            a = int(acts[i])
            py, px = int(sp["agent_pos"][i, 0]), int(sp["agent_pos"][i, 1])
            ny, nx = int(sn["agent_pos"][i, 0]), int(sn["agent_pos"][i, 1])
            d0, d1 = int(sp["agent_dir"][i]), int(sn["agent_dir"][i])
            if (ny, nx) != (py, px):
                dy, dx = DIRS[d0]
                if not (a == A_MOVE and ok[i] == 1 and (ny - py, nx - px) == (dy, dx)):
                    moved_bad = True
                if 0 <= ny < H and 0 <= nx < W and certainly_solid_at_move(cfg, self.mass, sp, ev, i, ny, nx):
                    solid_bad = True
            elif a == A_MOVE and ok[i] == 1:
                moved_bad = True
            if a == A_TURN_L and ok[i] == 1:
                turn_bad |= d1 != (d0 + 3) % 4
            elif a == A_TURN_R and ok[i] == 1:
                turn_bad |= d1 != (d0 + 1) % 4
            else:
                turn_bad |= d1 != d0
            want_sig = (a - self.a_emit0 + 1) if (a >= self.a_emit0 and ok[i] == 1) else 0
            sig_bad |= int(sn["agent_signal"][i]) != want_sig
            rec_bad |= int(sn["agent_last_action"][i]) != a or int(sn["agent_last_ok"][i]) != int(ok[i])
        if solid_bad:
            bad.append("no_move_into_solid")
        if moved_bad:
            bad.append("moves_single_step")
        if turn_bad:
            bad.append("turn_rules")
        if sig_bad:
            bad.append("signal_rules")
        if rec_bad:
            bad.append("action_record")
        want_de = np.where(alive_p, sn["agent_energy"].astype(np.int64) - sp["agent_energy"].astype(np.int64), 0)
        if not np.array_equal(sn["agent_last_denergy"].astype(np.int64), want_de):
            bad.append("denergy_rule")
        self._cover(sp, sn, ev, acts, ok, alive_p)
        return bad

    # ------------------------------------------------------------------ coverage
    def _cover(self, sp, sn, ev, acts, ok, alive_p) -> None:
        cfg, c = self.cfg, self.coverage
        c["transitions"] += 1
        c["alive_agent_ticks"] += int(alive_p.sum())
        c["deaths"] += int(np.asarray(ev["died"]).sum())
        live = alive_p
        c["react_ok"] += int(((acts == self.a_react) & (ok == 1) & live).sum())
        c["grasp_ok"] += int(((acts >= 4) & (acts < 4 + self.K) & (ok == 1) & live).sum())
        c["release_ok"] += int(((acts >= 4 + self.K) & (acts < 4 + 2 * self.K) & (ok == 1) & live).sum())
        c["move_ok"] += int(((acts == A_MOVE) & (ok == 1) & live).sum())
        c["move_failed"] += int(((acts == A_MOVE) & (ok == 0) & live).sum())
        c["apply_heat_ok"] += int(((acts == self.a_heat) & (ok == 1) & live).sum())
        c["emit_ok"] += int(((acts >= self.a_emit0) & (ok == 1) & live).sum())
        c["unaffordable_or_failed"] += int(((ok == 0) & live).sum())
        rxa = np.asarray(ev["rx_agent_count"]).astype(np.int64)
        rxc = np.asarray(ev["rx_cell_count"]).astype(np.int64)
        c["agent_reactions"] += int(rxa.sum())
        c["agent_reactions_catalysed"] += int(rxa[self.cat >= 0].sum())
        c["agent_reactions_endothermic"] += int(rxa[self.de < 0].sum())
        c["cell_reactions"] += int(rxc.sum())
        c["cell_reactions_catalysed"] += int(rxc[self.cat >= 0].sum())
        c["cell_reactions_endothermic"] += int(rxc[self.de < 0].sum())
        ain = int(np.asarray(ev["atoms_in"]).sum())
        c["source_atom_units_in"] += ain
        c["ticks_with_source_emission"] += int(ain > 0)
        mass = sn["cell_matter"].astype(np.int64) @ self.mass
        heavy = (mass >= cfg.solid_mass) & (sn["cell_terrain"] != TERRAIN_ROCK)
        nh = int(heavy.sum())
        c["heavy_cell_ticks"] += nh
        c["ticks_with_heavy_cells"] += int(nh > 0)
        c["energy_cap_agent_ticks"] += int(((sn["agent_energy"] == cfg.agent_energy_cap) & (sn["agent_alive"] == 1)
                                            ).sum())
        # MOVE attempts blocked by a heavy (non-rock) front cell, and same-tick MOVE conflicts on one front cell
        fronts = []
        for i in np.flatnonzero(live & (acts == A_MOVE)):
            dy, dx = DIRS[int(sp["agent_dir"][i])]
            y, x = int(sp["agent_pos"][i, 0]) + dy, int(sp["agent_pos"][i, 1]) + dx
            if 0 <= y < cfg.height and 0 <= x < cfg.width:
                fronts.append((y, x))
                if ok[i] == 0 and sp["cell_terrain"][y, x] != TERRAIN_ROCK and \
                        int(sp["cell_matter"][y, x].astype(np.int64) @ self.mass) >= cfg.solid_mass:
                    c["move_blocked_by_heavy_cell"] += 1
        c["move_conflicts_same_front_cell"] += len(fronts) - len(set(fronts))
        c["max_cell_heat"] = max(c["max_cell_heat"], int(sn["cell_heat"].max()))
        c["max_cell_matter"] = max(c["max_cell_matter"], int(sn["cell_matter"].max()))


# ---------------------------------------------------------------------- fault injection (checker power controls)
FAULTS = {
    # name: the check(s) that must report it at the injected tick
    "heat_leak": ("energy_balance", "tick_energy_accounting"),
    "atom_creation": ("atom_balance", "tick_atom_accounting"),
    "ledger_forgery": ("energy_balance", "ledger_matches_events"),
    "negative_heat": ("nonnegative",),
    "agent_onto_rock": ("agents_not_on_rock",),
    "agents_share_cell": ("one_alive_agent_per_cell",),
    "move_into_heavy_cell": ("no_move_into_solid",),
    "teleport": ("moves_single_step",),
    "resurrection": ("no_resurrection",),
}


def inject(fault: str, cfg: WorldConfig, params: dict, sp: dict, sn: dict, ev: dict):
    """Return (sn', ev') with ``fault`` applied, or None if the fault is not applicable at this transition
    (e.g. no dead agent to resurrect). Deterministic: picks the first eligible cell/agent."""
    sn = {k: np.array(v, copy=True) for k, v in sn.items()}
    ev = {k: np.array(v, copy=True) for k, v in ev.items()}
    H, W = cfg.height, cfg.width
    terr = sn["cell_terrain"]
    alive = np.flatnonzero(sn["agent_alive"] == 1)
    nonrock = np.argwhere(terr != TERRAIN_ROCK)
    if fault == "heat_leak":
        y, x = nonrock[0]
        sn["cell_heat"][y, x] += 1
    elif fault == "atom_creation":
        y, x = nonrock[0]
        sn["cell_matter"][y, x, 0] += 1
    elif fault == "ledger_forgery":
        sn["ledger_energy_in"] = np.int64(int(sn["ledger_energy_in"]) + 1)
    elif fault == "negative_heat":
        y, x = nonrock[0]
        y2, x2 = nonrock[1]
        h = int(sn["cell_heat"][y, x])
        sn["cell_heat"][y, x] = -1
        sn["cell_heat"][y2, x2] += h + 1
    elif fault == "agent_onto_rock":
        rock = np.argwhere(terr == TERRAIN_ROCK)
        if len(alive) == 0 or len(rock) == 0:
            return None
        sn["agent_pos"][alive[0]] = rock[0]
    elif fault == "agents_share_cell":
        if len(alive) < 2:
            return None
        sn["agent_pos"][alive[1]] = sn["agent_pos"][alive[0]]
    elif fault == "teleport":
        for i in alive:
            y, x = (int(v) for v in sn["agent_pos"][i])
            for ty, tx in ((y + 2, x), (y - 2, x), (y, x + 2), (y, x - 2)):
                if 0 <= ty < H and 0 <= tx < W and terr[ty, tx] != TERRAIN_ROCK and \
                        not any((sn["agent_pos"][j] == (ty, tx)).all() for j in alive if j != i):
                    sn["agent_pos"][i] = (ty, tx)
                    return sn, ev
        return None
    elif fault == "move_into_heavy_cell":
        # an agent alive before and after, facing a heavy (non-rock, mass >= solid_mass) unoccupied cell: forge a
        # successful MOVE into it (state and event record both forged)
        mass = params["species_mass"].astype(np.int64)
        for i in np.flatnonzero((sp["agent_alive"] == 1) & (sn["agent_alive"] == 1)):
            dy, dx = DIRS[int(sp["agent_dir"][i])]
            y, x = int(sp["agent_pos"][i, 0]) + dy, int(sp["agent_pos"][i, 1]) + dx
            if not (0 <= y < H and 0 <= x < W) or terr[y, x] == TERRAIN_ROCK:
                continue
            if not certainly_solid_at_move(cfg, mass, sp, ev, int(i), y, x):
                continue
            if any((sn["agent_pos"][j] == (y, x)).all() for j in alive if j != i):
                continue
            if int(sn["agent_pos"][i, 0]) != int(sp["agent_pos"][i, 0]) or \
                    int(sn["agent_pos"][i, 1]) != int(sp["agent_pos"][i, 1]):
                continue
            sn["agent_pos"][i] = (y, x)
            ev["actions"][i] = A_MOVE
            ev["ok"][i] = 1
            sn["agent_last_action"][i] = A_MOVE
            sn["agent_last_ok"][i] = 1
            return sn, ev
        return None
    elif fault == "resurrection":
        dead = np.flatnonzero((sp["agent_alive"] == 0) & (sn["agent_alive"] == 0))
        if len(dead) == 0:
            return None
        sn["agent_alive"][dead[0]] = 1
    else:
        raise ValueError(f"unknown fault {fault!r}")
    return sn, ev


__all__ = ["TransitionChecker", "certainly_solid_at_move", "ALL_CHECKS", "CONTRACT_CHECKS", "ACCOUNTING_CHECKS", "LIFECYCLE_CHECKS", "FAULTS",
           "inject"]
