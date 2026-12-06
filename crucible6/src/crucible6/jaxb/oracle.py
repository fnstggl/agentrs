"""Contract oracle: an independent, deliberately plain reading of INTERFACE_CONTRACTS 3.1/3.2 used to test jaxb.

This is NOT the reference backend (that is `crucible6.ref`, workstream CD, the semantic source of truth). It exists so
that jaxb can be tested before/alongside ref, and so that two independent readings of the contract can be compared:
any disagreement between this oracle and ref is a contract ambiguity, recorded in docs/status/M.json.

Agents are processed with Python integers in explicit loops in the order the contract states; grid processes use
numpy int64 (cells are independent within each sub-step, so vectorising over cells is exactly the contract's
"for each cell"). Values are checked to fit int32 before they are stored back.

`coverage` (optional dict) counts which contract branches were exercised (deaths, blocked/conflicting moves,
catalysed / endothermic reactions, energy-cap excess ...), so equivalence tests can assert that they covered them.
"""
from __future__ import annotations

import numpy as np

from .. import rng, schema
from ..config import WorldConfig
from .core import SOURCE_MU_TO_ENERGY_LEDGER

ROCK = schema.TERRAIN_ROCK
_I32 = np.iinfo(np.int32)


def _bump(cov, key, n=1):
    if cov is not None and n:
        cov[key] = cov.get(key, 0) + int(n)


def _to_i32(name, a):
    a = np.asarray(a, dtype=np.int64)
    if a.size and (a.min() < _I32.min or a.max() > _I32.max):
        raise OverflowError(f"oracle: {name} leaves int32 range")
    return a.astype(np.int32)


def step(cfg: WorldConfig, params: dict, state: dict, actions, coverage: dict | None = None):
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    K = cfg.chemistry.n_species
    NA = cfg.chemistry.n_atoms
    reac = np.asarray(params["rx_reactants"], dtype=np.int64)
    prod = np.asarray(params["rx_products"], dtype=np.int64)
    R = reac.shape[0]
    act = np.asarray(params["rx_activation"], dtype=np.int64)
    cat = [int(v) for v in params["rx_catalyst"]]
    de = [int(v) for v in params["rx_delta_e"]]
    mass = [int(v) for v in params["species_mass"]]
    comp = np.asarray(params["species_comp"], dtype=np.int64)

    t = int(state["tick"])
    terrain = np.asarray(state["cell_terrain"]).copy()
    matter = np.asarray(state["cell_matter"], dtype=np.int64).copy()
    heat = np.asarray(state["cell_heat"], dtype=np.int64).copy()
    alive = [int(v) for v in state["agent_alive"]]
    pos = [[int(v) for v in row] for row in state["agent_pos"]]
    dirs = [int(v) for v in state["agent_dir"]]
    energy = [int(v) for v in state["agent_energy"]]
    carry = [[int(v) for v in row] for row in state["agent_carry"]]
    last_a = [int(v) for v in state["agent_last_action"]]
    last_ok = [int(v) for v in state["agent_last_ok"]]
    age = [int(v) for v in state["agent_age"]]
    actions = [int(v) for v in np.asarray(actions).reshape(-1)]
    e_start = energy[:]

    # 1. basal upkeep
    for i in range(A):
        if alive[i]:
            c = min(cfg.basal_cost, energy[i])
            energy[i] -= c
            heat[pos[i][0], pos[i][1]] += c

    # 2. agent actions
    def is_solid(y, x):
        return terrain[y, x] == ROCK or sum(int(matter[y, x, k]) * mass[k] for k in range(K)) >= cfg.solid_mass

    def occupant(y, x, me):
        return any(alive[j] and j != me and pos[j][0] == y and pos[j][1] == x for j in range(A))

    order = [int(v) for v in rng.agent_order(np, params["seed"], np.int64(t), A)]
    sig_next = [0] * A
    ok_ev = [0] * A
    rx_agent = [0] * R
    moved_into = set()
    a_react, a_heat, a_emit0 = schema.a_react(cfg), schema.a_heat(cfg), schema.a_emit(cfg, 0)
    for i in order:
        if not alive[i]:
            continue
        a = actions[i]
        cost = schema.action_cost(cfg, a)
        ok = 0
        if energy[i] < cost:
            _bump(coverage, "action_unaffordable")
        else:
            energy[i] -= cost
            y, x = pos[i]
            heat[y, x] += cost
            dy, dx = schema.DIRS[dirs[i]]
            fy, fx = y + dy, x + dx
            inb = 0 <= fy < H and 0 <= fx < W
            if a == schema.A_WAIT:
                ok = 1
            elif a == schema.A_MOVE:
                if not inb:
                    _bump(coverage, "move_out_of_bounds")
                elif is_solid(fy, fx):
                    _bump(coverage, "move_blocked_rock" if terrain[fy, fx] == ROCK else "move_blocked_solid_matter")
                elif occupant(fy, fx, i):
                    _bump(coverage, "move_blocked_occupied")
                    if (fy, fx) in moved_into:
                        _bump(coverage, "move_conflict_same_tick")
                else:
                    pos[i] = [fy, fx]
                    moved_into.add((fy, fx))
                    ok = 1
            elif a == schema.A_TURN_L:
                dirs[i] = (dirs[i] + 3) % 4
                ok = 1
            elif a == schema.A_TURN_R:
                dirs[i] = (dirs[i] + 1) % 4
                ok = 1
            elif 4 <= a < 4 + K:
                k = a - 4
                if inb and terrain[fy, fx] != ROCK:
                    n = min(cfg.grasp_units, int(matter[fy, fx, k]), cfg.carry_cap - sum(carry[i]))
                    if n > 0:
                        matter[fy, fx, k] -= n
                        carry[i][k] += n
                        ok = 1
                        if occupant(fy, fx, i):
                            _bump(coverage, "grasp_from_occupied_cell")
            elif 4 + K <= a < 4 + 2 * K:
                k = a - 4 - K
                if inb and terrain[fy, fx] != ROCK:
                    if occupant(fy, fx, i):
                        _bump(coverage, "release_blocked_occupied")
                    else:
                        n = min(cfg.grasp_units, carry[i][k])
                        if n > 0:
                            was_solid = is_solid(fy, fx)
                            carry[i][k] -= n
                            matter[fy, fx, k] += n
                            ok = 1
                            if not was_solid and is_solid(fy, fx):
                                _bump(coverage, "release_made_cell_solid")
            elif a == a_react:
                for r in range(R):
                    if (all(carry[i][k] >= reac[r, k] for k in range(K))
                            and (cat[r] == -1 or carry[i][cat[r]] >= 1) and energy[i] + de[r] >= 0):
                        for k in range(K):
                            carry[i][k] += int(prod[r, k] - reac[r, k])
                        energy[i] += de[r]
                        rx_agent[r] += 1
                        ok = 1
                        _bump(coverage, "agent_react")
                        _bump(coverage, "agent_react_catalysed", cat[r] != -1)
                        _bump(coverage, "agent_react_endothermic", de[r] < 0)
                        break
                excess = max(0, energy[i] - cfg.agent_energy_cap)
                if excess:
                    _bump(coverage, "agent_energy_cap_excess")
                    energy[i] -= excess
                    heat[y, x] += excess
            elif a == a_heat:
                n = min(cfg.heat_units, energy[i])
                if inb and terrain[fy, fx] != ROCK and n > 0:
                    energy[i] -= n
                    heat[fy, fx] += n
                    ok = 1
            else:
                sig_next[i] = a - a_emit0 + 1
                ok = 1
        last_a[i] = a
        last_ok[i] = ok
        ok_ev[i] = ok

    # 3. signals
    signal = sig_next
    # 4. deaths
    died = [0] * A
    for i in range(A):
        if alive[i] and energy[i] == 0:
            died[i] = 1
            alive[i] = 0
            for k in range(K):
                matter[pos[i][0], pos[i][1], k] += carry[i][k]
                carry[i][k] = 0
    _bump(coverage, "deaths", sum(died))

    # 5. environment processes
    notrock = terrain != ROCK
    sun = np.asarray(params["sun"], dtype=np.int64)
    heat += sun
    energy_in = int(sun.sum())
    atoms_in = np.zeros(NA, dtype=np.int64)
    for s_ in range(len(params["src_species"])):
        y, x, k = int(params["src_y"][s_]), int(params["src_x"][s_]), int(params["src_species"][s_])
        if (t + int(params["src_phase"][s_])) % int(params["src_period"][s_]) == 0:
            if terrain[y, x] != ROCK:
                matter[y, x, k] += 1
                atoms_in += comp[k]
                if SOURCE_MU_TO_ENERGY_LEDGER:          # contract issue CI-1, see core.py
                    energy_in += int(params["species_mu"][k])
                _bump(coverage, "source_emit")
            else:
                _bump(coverage, "source_on_rock_skipped")
    rx_cell = [0] * R
    for r in range(R):
        cond = notrock & np.all(matter >= reac[r], axis=-1) & (heat >= act[r]) & (heat + de[r] >= 0)
        if cat[r] != -1:
            cond &= matter[..., cat[r]] >= 1
        matter += cond[..., None] * (prod[r] - reac[r])
        heat += cond * de[r]
        rx_cell[r] = int(cond.sum())
        _bump(coverage, "cell_react", rx_cell[r])
        _bump(coverage, "cell_react_catalysed", rx_cell[r] if cat[r] != -1 else 0)
        _bump(coverage, "cell_react_endothermic", rx_cell[r] if de[r] < 0 else 0)
    tcond = np.asarray(params["terrain_cond"], dtype=np.int64)
    scond = np.asarray(params["species_cond"], dtype=np.int64)
    gcell = np.minimum(16, tcond[terrain] + (np.minimum(matter, 3) * scond).sum(-1))
    new_heat = heat.copy()
    for (sa, sb) in (((slice(None), slice(0, W - 1)), (slice(None), slice(1, W))),
                     ((slice(0, H - 1), slice(None)), (slice(1, H), slice(None)))):
        d = heat[sa] - heat[sb]
        g = np.minimum(gcell[sa], gcell[sb])
        f = np.sign(d) * ((np.abs(d) * g) >> cfg.cond_shift)
        new_heat[sa] -= f
        new_heat[sb] += f
    heat = new_heat
    mob = np.asarray(params["species_mobility"], dtype=np.int64)
    new_matter = matter.copy()
    for (sa, sb) in (((slice(None), slice(0, W - 1)), (slice(None), slice(1, W))),
                     ((slice(0, H - 1), slice(None)), (slice(1, H), slice(None)))):
        edge = (notrock[sa] & notrock[sb])[..., None]
        for k in range(K):
            if mob[k] <= 0:
                continue
            d = matter[sa][..., k] - matter[sb][..., k]
            f = np.sign(d) * ((np.abs(d) * mob[k]) >> cfg.mobility_shift) * edge[..., 0]
            new_matter[sa + (k,)] -= f
            new_matter[sb + (k,)] += f
    matter = new_matter
    loss = heat >> cfg.rad_shift
    heat = heat - loss
    energy_out = int(loss.sum())

    # 6. bookkeeping
    denergy = [energy[i] - e_start[i] if alive[i] else 0 for i in range(A)]
    age = [age[i] + 1 if alive[i] else age[i] for i in range(A)]
    out = {
        "tick": np.int64(t + 1),
        "cell_terrain": terrain.astype(np.int32),
        "cell_matter": _to_i32("cell_matter", matter),
        "cell_heat": _to_i32("cell_heat", heat),
        "agent_alive": np.asarray(alive, dtype=np.int32),
        "agent_pos": np.asarray(pos, dtype=np.int32).reshape(A, 2),
        "agent_dir": np.asarray(dirs, dtype=np.int32),
        "agent_energy": _to_i32("agent_energy", energy),
        "agent_carry": _to_i32("agent_carry", carry).reshape(A, K),
        "agent_signal": np.asarray(signal, dtype=np.int32),
        "agent_last_action": np.asarray(last_a, dtype=np.int32),
        "agent_last_ok": np.asarray(last_ok, dtype=np.int32),
        "agent_last_denergy": _to_i32("agent_last_denergy", denergy),
        "agent_age": _to_i32("agent_age", age),
        "ledger_energy_in": np.int64(int(state["ledger_energy_in"]) + energy_in),
        "ledger_energy_out": np.int64(int(state["ledger_energy_out"]) + energy_out),
        "ledger_atoms_in": (np.asarray(state["ledger_atoms_in"], dtype=np.int64) + atoms_in).astype(np.int64),
        "ledger_atoms_out": np.asarray(state["ledger_atoms_out"], dtype=np.int64).copy(),
    }
    events = {
        "actions": np.asarray(actions, dtype=np.int32),
        "ok": np.asarray(ok_ev, dtype=np.int32),
        "died": np.asarray(died, dtype=np.int32),
        "rx_cell_count": np.asarray(rx_cell, dtype=np.int32),
        "rx_agent_count": np.asarray(rx_agent, dtype=np.int32),
        "energy_in": np.int64(energy_in),
        "energy_out": np.int64(energy_out),
        "atoms_in": atoms_in,
    }
    return out, events
