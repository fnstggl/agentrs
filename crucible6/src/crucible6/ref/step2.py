"""Reference transition of v2 worlds (INTERFACE_CONTRACTS_v2 section 3 with lead rulings L1-L15).

Order of one tick (v2 3.4): 1 basal; 2 agent actions (v1 actions unchanged except REACT choice (L14); ATTACH,
DETACH (L2), PUSH (L3), ACTIVATE, MARK, EXEC); 3 signals; 4 deaths; 5.1 sunlight; 5.2 sources; 5.3 excitation
(L1 contact conduction, L5 firing cost, L6 per-cell thresholds); 5.4 spontaneous reactions with excitation-coupled
activation, gated by the L15 conditions (amendment v2.1: evaluated once on the snapshot at the start of 5.4, see
ref.conditions); 5.5 heat diffusion; 5.6 sealed mobile matter; 5.7 structural integrity; 5.8 radiation;
6 bookkeeping. The v1 phases are the functions of ``ref.step`` (shared code, so a v2 world with
every toggle off and only v1 action ids reproduces v1, up to the L14 REACT choice).

Readings fixed here (docs/status/CD.json "contract_issues", v2 section):
  * L6: ``species_excitability`` is a separate signed per-species param; the per-cell firing threshold
    ``th(c) = max(1, ex_threshold_base - sum_k species_excitability[k] * min(matter[c, k], 3))`` replaces the
    drafted constant ``ex_threshold``; ``excitable(c)`` keeps the drafted ``exv(c) >= ex_min`` test.
  * L1: contact input is ``+1 * src(n)`` over unbonded edge neighbours n with ``ecv(c) >= econd_min`` and
    ``ecv(n) >= econd_min`` (the draft's ``>=`` kept; the draft's ``ex_threshold`` weight replaced by 1).
  * L5: firing needs ``heat >= ex_energy + 1``; it moves ex_energy into the excitation store and 1 to
    ``ledger_energy_out`` (``events["energy_out"]`` includes it).
  * L2: DETACH credits bond_energy to the agent, then caps (excess heat at the agent's cell).
  * Integrity runs in every v2 world (it is a no-op without bonds, marks or excitation); ``bond_units_broken``
    counts integrity releases only (not DETACH).
  * G1 (proposed L17): a cell reaction's idle activation is ``rx_activation + rx_act_offset`` when params carry
    the v2 offset param (0 otherwise); an excited cell subtracts rx_ex_drop from it.
  * Disabled layers (L12): the action is charged and fails. EXEC fails unless ``vm`` (VM: section 7, see
    ``ref.vm``).
"""
from __future__ import annotations

import numpy as np

from .. import schema
from ..schema import DIRS, EX_FIRE_COST, TERRAIN_ROCK, VM_STATUS
from . import conditions
from .step import (I64, _i32, _World, charge, finish_v1, phase_actions, phase_basal, phase_deaths,
                   phase_diffusion, phase_mobile, phase_radiation, phase_reactions, phase_sunlight_sources, prepare,
                   v1_effect, v1_events)

COND_DIAG = None
"""Admission-side diagnostics (gen.admit sets it to {"tested": int64[R], "held": int64[R]} during its no-agent run):
per reaction, cells where every non-condition test passed, and of those, cells where the condition held."""

V1_KINDS = ("WAIT", "MOVE", "TURN_L", "TURN_R", "GRASP", "RELEASE", "REACT", "APPLY_HEAT", "EMIT")
REL_OFF = (3, 0, 1)            # ATTACH/DETACH rel: 0 left, 1 ahead, 2 right of the front cell


# ---------------------------------------------------------------------------------------------- grid helpers
def sat(matter: np.ndarray) -> np.ndarray:
    return np.minimum(matter, 3)


def degree(bond: np.ndarray) -> np.ndarray:
    """deg(c) = sum of the strengths of c's (up to 4) bonds."""
    d = bond[:, :, 0] + bond[:, :, 1]
    d = d.copy()
    d[:, 1:] += bond[:, :-1, 0]                   # bond owned by the west neighbour
    d[1:, :] += bond[:-1, :, 1]                   # bond owned by the north neighbour
    return d


def bond_toward(bond: np.ndarray) -> np.ndarray:
    """[H, W, 4]: strength of each cell's bond toward DIRS[d] (N, E, S, W); 0 at the border."""
    H, W = bond.shape[:2]
    out = np.zeros((H, W, 4), dtype=I64)
    out[1:, :, 0] = bond[:-1, :, 1]
    out[:, :, 1] = bond[:, :, 0]
    out[:, :, 2] = bond[:, :, 1]
    out[:, 1:, 3] = bond[:, :-1, 0]
    return out


def neighbour(field: np.ndarray, d: int, fill=0) -> np.ndarray:
    """out[c] = field[c + DIRS[d]] (``fill`` where that neighbour is outside the grid)."""
    dy, dx = DIRS[d]
    H, W = field.shape[:2]
    out = np.full_like(field, fill)
    ys_out = slice(max(0, -dy), H - max(0, dy))
    xs_out = slice(max(0, -dx), W - max(0, dx))
    ys_in = slice(max(0, dy), H - max(0, -dy))
    xs_in = slice(max(0, dx), W - max(0, -dx))
    out[ys_out, xs_out] = field[ys_in, xs_in]
    return out


def bond_slot(a: tuple, b: tuple) -> tuple[int, int, int]:
    """(owner y, owner x, channel) of the edge between 4-neighbours a and b (owner = smaller linear index)."""
    (ay, ax), (by, bx) = a, b
    if by == ay and bx == ax + 1:
        return ay, ax, 0
    if by == ay and bx == ax - 1:
        return by, bx, 0
    if bx == ax and by == ay + 1:
        return ay, ax, 1
    if bx == ax and by == ay - 1:
        return by, bx, 1
    raise ValueError((a, b))


def flood(bond: np.ndarray, sy: int, sx: int, n: int) -> np.ndarray:
    """v2 3.5.3 step 2: M_0 = {seed}; M_k = M_{k-1} plus every 4-neighbour joined to it by a bond >= 1; n dilations
    (stopping early at a fixed point gives the same set)."""
    east, south = bond[:, :, 0] > 0, bond[:, :, 1] > 0
    M = np.zeros(east.shape, dtype=bool)
    M[sy, sx] = True
    for _ in range(n):
        D = M.copy()
        D[:, 1:] |= M[:, :-1] & east[:, :-1]      # from the west cell across its east bond
        D[:, :-1] |= M[:, 1:] & east[:, :-1]      # from the east cell across the west cell's east bond
        D[1:, :] |= M[:-1, :] & south[:-1, :]
        D[:-1, :] |= M[1:, :] & south[:-1, :]
        if np.array_equal(D, M):
            break
        M = D
    return M


class _World2(_World):
    """Working state of a v2 tick: v1 fields plus bonds, excitation, marks and the transient stim/origin maps."""

    def __init__(self, cfg, params: dict, s: dict):
        super().__init__(cfg, params, s)
        self.m2 = cfg.m2
        self.bond = s["cell_bond"].astype(I64)
        self.excite = s["cell_excite"].astype(I64)
        self.mark = s["cell_mark"].astype(I64)
        self.record = s["cell_record"].astype(I64) if "cell_record" in s else None    # v4 records (3.5)
        H, W, A = cfg.height, cfg.width, cfg.n_agents
        self.origin = np.arange(H * W, dtype=I64).reshape(H, W)
        self.stim = np.zeros((H, W), dtype=I64)
        self.bond_aff = params["species_bond_aff"].astype(I64)
        self.act_front = np.full((A, 2), -1, dtype=I64)
        self.act_dir = np.full(A, -1, dtype=I64)
        self.push_mass = np.zeros(A, dtype=I64)
        self.vm_steps = np.zeros(A, dtype=I64)
        self.vm_status = np.zeros(A, dtype=I64)
        self.bond_units_made = 0
        self.params = params

    def holds(self, y: int, x: int) -> bool:
        return int(self.matter[y, x].sum()) > 0

    def aff(self, y: int, x: int) -> int:
        return int(sat(self.matter[y, x]) @ self.bond_aff)

    def bond_get(self, a: tuple, b: tuple) -> int:
        oy, ox, ch = bond_slot(a, b)
        return int(self.bond[oy, ox, ch])

    def bond_add(self, a: tuple, b: tuple, delta: int) -> None:
        oy, ox, ch = bond_slot(a, b)
        self.bond[oy, ox, ch] += delta

    def deg(self, y: int, x: int) -> int:
        d = int(self.bond[y, x, 0] + self.bond[y, x, 1])
        if x > 0:
            d += int(self.bond[y, x - 1, 0])
        if y > 0:
            d += int(self.bond[y - 1, x, 1])
        return d

    def occupied_by_any(self, y: int, x: int) -> bool:
        """An alive agent (the actor included) stands on (y, x)."""
        return self.is_occupied(y, x, -1)


# ---------------------------------------------------------------------------------------------- v2 actions (3.5)
def _target_edge(w: _World2, i: int, rel: int) -> tuple[tuple, tuple]:
    d = int(w.dir[i])
    fy, fx = int(w.pos[i, 0]) + DIRS[d][0], int(w.pos[i, 1]) + DIRS[d][1]
    gd = (d + REL_OFF[rel]) % 4
    return (fy, fx), (fy + DIRS[gd][0], fx + DIRS[gd][1])


def _attach(w: _World2, i: int, rel: int) -> int:
    """3.5.1: f, g in bounds, non-ROCK, both hold matter, aff(f) + aff(g) >= bond_threshold, bond < bond_max,
    energy >= bond_energy after charging; then bond += 1 and bond_energy moves from the agent into the bond."""
    m2, p = w.m2, w.params
    f, g = _target_edge(w, i, rel)
    if not (w.in_bounds(*f) and w.in_bounds(*g)):
        return 0
    if w.terrain[f] == TERRAIN_ROCK or w.terrain[g] == TERRAIN_ROCK:
        return 0
    if not (w.holds(*f) and w.holds(*g)):
        return 0
    if w.aff(*f) + w.aff(*g) < int(p["bond_threshold"]):
        return 0
    if w.bond_get(f, g) >= m2.bond_max:
        return 0
    if w.energy[i] < m2.bond_energy:
        return 0
    w.bond_add(f, g, 1)
    w.energy[i] -= m2.bond_energy
    w.bond_units_made += 1
    return 1


def _detach(w: _World2, i: int, rel: int) -> int:
    """3.5.2 + L2: f, g in bounds and bond >= 1; bond -= 1 and its bond_energy goes to the agent (capped: excess is
    heat at the agent's cell)."""
    f, g = _target_edge(w, i, rel)
    if not (w.in_bounds(*f) and w.in_bounds(*g)):
        return 0
    if w.bond_get(f, g) < 1:
        return 0
    w.bond_add(f, g, -1)
    w.energy[i] += w.m2.bond_energy
    w.cap_energy(i)
    return 1


def _push(w: _World2, i: int) -> int:
    """3.5.3 + L3: bounded rigid motion of the front cell's bond-connected component by one cell away from the
    agent."""
    m2 = w.m2
    N = m2.push_max_cells
    y, x = int(w.pos[i, 0]), int(w.pos[i, 1])
    dy, dx = DIRS[int(w.dir[i])]
    fy, fx = y + dy, x + dx
    # 1 seed
    if not w.in_bounds(fy, fx) or w.terrain[fy, fx] == TERRAIN_ROCK:
        return 0
    if not (w.holds(fy, fx) or w.deg(fy, fx) > 0):
        return 0
    # 2 component discovery
    C = flood(w.bond, fy, fx, N)
    cells = [(int(cy), int(cx)) for cy, cx in zip(*np.nonzero(C))]
    if len(cells) > N:
        return 0
    # 3 conditions
    for cy, cx in cells:
        if w.occupied_by_any(cy, cx):
            return 0
        ty, tx = cy + dy, cx + dx
        if not w.in_bounds(ty, tx) or w.terrain[ty, tx] == TERRAIN_ROCK:
            return 0
        if not C[ty, tx]:
            if w.holds(ty, tx) or w.deg(ty, tx) > 0 or w.excite[ty, tx] != 0 or w.occupied_by_any(ty, tx):
                return 0
    mass_c = sum(int(w.matter[c] @ w.mass) for c in cells)
    if mass_c > m2.push_force:
        return 0
    work = 1 + (mass_c >> m2.push_mass_shift)
    if w.energy[i] < work:
        return 0
    # 4 effect: pay the work (heat at the agent's cell), translate every cell of C simultaneously
    w.energy[i] -= work
    w.heat[y, x] += work
    translate(w, cells, dy, dx)
    w.push_mass[i] = mass_c
    return 1


def translate(w: _World2, cells: list, dy: int, dx: int) -> None:
    """Move every cell of a component by (dy, dx) simultaneously: matter, bonds, excitation, marks, the origin map
    and (v4 worlds) records (v2 3.5.3, v3 3.8, v4 3.5)."""
    rec = w.record
    saved = [(c, w.matter[c].copy(), w.bond[c].copy(), int(w.excite[c]), int(w.mark[c]), int(w.origin[c]),
              None if rec is None else rec[c].copy()) for c in cells]
    for c in cells:                                       # vacate (cells also in C + d are refilled below)
        w.matter[c] = 0
        w.bond[c] = 0
        w.excite[c] = 0
        w.mark[c] = 0
        w.origin[c] = -1
        if rec is not None:
            rec[c] = 0
    for (cy, cx), m, b, e, mk, o, rc in saved:
        t = (cy + dy, cx + dx)
        w.matter[t] = m
        w.bond[t] = b
        w.excite[t] = e
        w.mark[t] = mk
        w.origin[t] = o
        if rec is not None:
            rec[t] = rc


def _activate(w: _World2, i: int) -> int:
    """3.5.4: f in bounds, non-ROCK, energy >= spark_energy after charging; the spark goes to heat[f] and the
    stimulus act_stim to stim[f] (consumed by the excitation update this tick)."""
    m2 = w.m2
    fy, fx = int(w.pos[i, 0]) + DIRS[int(w.dir[i])][0], int(w.pos[i, 1]) + DIRS[int(w.dir[i])][1]
    if not w.in_bounds(fy, fx) or w.terrain[fy, fx] == TERRAIN_ROCK:
        return 0
    if w.energy[i] < m2.spark_energy:
        return 0
    w.energy[i] -= m2.spark_energy
    w.heat[fy, fx] += m2.spark_energy
    w.stim[fy, fx] += m2.act_stim
    return 1


def _mark(w: _World2, i: int, v: int) -> int:
    """3.5.5: f in bounds, non-ROCK, holds matter; cell_mark[f] = v (0 erases)."""
    fy, fx = int(w.pos[i, 0]) + DIRS[int(w.dir[i])][0], int(w.pos[i, 1]) + DIRS[int(w.dir[i])][1]
    if not w.in_bounds(fy, fx) or w.terrain[fy, fx] == TERRAIN_ROCK or not w.holds(fy, fx):
        return 0
    w.mark[fy, fx] = v
    return 1


def _agent_action_v2(w: _World2, params: dict, i: int, a: int, signal_next: np.ndarray, rx_agent_count: np.ndarray
                     ) -> int:
    """Step 2 for alive agent i in a v2 world. Returns ok (1/0)."""
    cfg, m2 = w.cfg, w.m2
    kind, arg = schema.decode_action(cfg, a)
    d = int(w.dir[i])
    w.act_front[i] = (int(w.pos[i, 0]) + DIRS[d][0], int(w.pos[i, 1]) + DIRS[d][1])
    w.act_dir[i] = d
    if not charge(w, i, schema.action_cost(cfg, a)):
        return 0                                          # fails uncharged
    if kind in V1_KINDS:
        return v1_effect(w, params, i, kind, arg, signal_next, rx_agent_count, react_rule="specific")   # L14
    if kind == "ATTACH":
        return _attach(w, i, arg) if m2.bonds else 0
    if kind == "DETACH":
        return _detach(w, i, arg) if m2.bonds else 0
    if kind == "PUSH":
        return _push(w, i) if m2.push else 0
    if kind == "ACTIVATE":
        return _activate(w, i) if m2.excitation else 0
    if kind == "MARK":
        return _mark(w, i, arg) if m2.marks else 0
    if kind == "EXEC":
        if not m2.vm:
            return 0
        from .vm import execute
        return execute(w, params, i)
    raise AssertionError(kind)


# ---------------------------------------------------------------------------------------------- v2 phases
def phase_excitation(w: _World2, params: dict) -> int:
    """5.3 (with L1, L5, L6): simultaneous update of cell_excite from the pre-step excitation, the working matter,
    heat after 5.1-5.2, bonds and stim. Returns the number of firings (each radiates EX_FIRE_COST)."""
    m2 = w.m2
    e = w.excite
    s = sat(w.matter)
    exv = s @ params["species_excit"].astype(I64)
    ihv = s @ params["species_inhib"].astype(I64)
    ecv = s @ params["species_econd"].astype(I64)
    xab = s @ params["species_excitability"].astype(I64)
    src = np.where(e == 1, np.where(ihv >= int(params["ih_min"]), -1, 1), 0)
    toward = bond_toward(w.bond)
    inp = w.stim.copy()
    contact = ecv >= int(params["econd_min"])
    for d in range(4):
        src_n = neighbour(src, d, 0)
        inp += toward[:, :, d] * src_n                                    # bonded input, weight = strength
        if m2.contact_conduction:                                         # L1: unbonded contact, weight 1
            inp += ((toward[:, :, d] == 0) & contact & neighbour(contact, d, False)) * src_n
    th = np.maximum(1, int(params["ex_threshold_base"]) - xab)            # L6
    excitable = (w.terrain != TERRAIN_ROCK) & (exv >= int(params["ex_min"]))
    ex_energy = int(params["ex_energy"])
    fire = ((e == 0) & excitable & (w.heat >= ex_energy + EX_FIRE_COST) &
            ((inp >= th) | ((w.heat >= int(params["ex_fire_heat"])) & (inp >= 0))))
    refr = -int(params["ex_refractory"])
    new = np.where(fire, 1,
          np.where(e == 1, refr,
          np.where((e <= 0) & (inp < 0), refr,                           # inhibition re-arms refractoriness
          np.where(e < 0, e + 1, 0))))
    w.heat = w.heat - (ex_energy + EX_FIRE_COST) * fire + ex_energy * (e == 1)
    w.excite = new.astype(I64)
    return int(fire.sum())


def phase_integrity(w: _World2, params: dict) -> int:
    """5.7: bond validity (dissolution) and melting, all from the field after 5.6 and the pre-release heat, releases
    applied at once; then marks and excitation are cleared on cells holding no matter (an excited one returns its
    ex_energy to heat). Returns the bond units released."""
    m2 = w.m2
    hold = w.matter.sum(axis=-1) > 0
    affv = sat(w.matter) @ w.bond_aff
    thr, melt_heat = int(params["bond_threshold"]), int(params["bond_melt_heat"])
    release = np.zeros_like(w.heat)
    broken = 0
    for ch, d in ((0, 1), (1, 2)):                     # channel 0: east neighbour, channel 1: south neighbour
        s = w.bond[:, :, ch]
        hold_b = neighbour(hold, d, False)
        aff_b = neighbour(affv, d, 0)
        heat_b = neighbour(w.heat, d, 0)
        valid = hold & hold_b & (affv + aff_b >= thr)
        brk = (s > 0) & ~valid
        melt = (s > 0) & valid & (np.maximum(w.heat, heat_b) >= melt_heat)
        release += np.where(brk, s * m2.bond_energy, 0) + np.where(melt, m2.bond_energy, 0)
        broken += int(np.where(brk, s, 0).sum()) + int(melt.sum())
        w.bond[:, :, ch] = np.where(brk, 0, np.where(melt, s - 1, s))
    w.heat = w.heat + release
    empty = ~hold
    w.heat = w.heat + np.where(empty & (w.excite == 1), int(params["ex_energy"]), 0)
    w.excite = np.where(empty, 0, w.excite)
    w.mark = np.where(empty, 0, w.mark)
    if w.record is not None:                           # v4 3.3 step 6: records are cleared with their matter
        w.record = np.where(empty[:, :, None], 0, w.record)
    return broken


# ---------------------------------------------------------------------------------------------- the v2 tick
def env_v2(cfg, params: dict, w: "_World2", t: int) -> dict:
    """Steps 5.1-5.8 of a v2 tick on the working state (shared by v2 and v3 worlds)."""
    m2 = cfg.m2
    energy_in, atoms_in = phase_sunlight_sources(w, params, t, cfg.chemistry.n_atoms)   # 5.1, 5.2
    fired = phase_excitation(w, params) if m2.excitation else 0              # 5.3
    ex_drop = params["rx_ex_drop"].astype(I64)
    act_offset = params.get("rx_act_offset")                                 # G1 / proposed L17 (absent: 0)

    def activation(r):                                                       # 5.4 (3.7)
        base = int(params["rx_activation"][r]) + (0 if act_offset is None else int(act_offset[r]))
        if not m2.ex_chem:
            return base
        return np.where(w.excite == 1, max(0, base - int(ex_drop[r])), base)
    cond_all = conditions.snapshot(cfg, params, w.heat, w.excite, w.bond, w.matter)   # L15: once, start of 5.4
    diag = COND_DIAG

    def condition(r, _w, passing):
        if diag is not None:                                                 # admission statistics (m5)
            diag["tested"][r] += int(passing.sum())
            diag["held"][r] += int((passing & cond_all[r]).sum())
        return cond_all[r]
    rx_cell_count = phase_reactions(w, params, activation, None if cond_all is None else condition)
    phase_diffusion(w, params)                                               # 5.5
    phase_mobile(w, params, free=degree(w.bond) == 0)                        # 5.6 sealing
    broken = phase_integrity(w, params)                                      # 5.7
    energy_out = phase_radiation(w) + fired * EX_FIRE_COST                   # 5.8 (+ L5 firing radiation)
    return {"energy_in": energy_in, "atoms_in": atoms_in, "fired": fired, "rx_cell_count": rx_cell_count,
            "broken": broken, "energy_out": energy_out}


def finish_v2(cfg, s: dict, w: "_World2", acts: dict, energy_before, alive_at_start, died, actions, env: dict):
    """Step 6 and the v2 state fields / events (shared by v2 and v3 worlds); returns (base state fields, events)."""
    out = finish_v1(cfg, s, w, acts, energy_before, alive_at_start, env["energy_in"], env["energy_out"],
                    env["atoms_in"])
    out["cell_bond"] = _i32("cell_bond", w.bond)
    out["cell_excite"] = _i32("cell_excite", w.excite)
    out["cell_mark"] = _i32("cell_mark", w.mark)
    out = {name: out[name] for name, _, _ in schema.state_fields(cfg) if name in out}
    ev = v1_events(actions, acts, alive_at_start, died, env["rx_cell_count"], env["energy_in"], env["energy_out"],
                   env["atoms_in"])
    ev.update({
        "act_front": w.act_front.astype(np.int32),
        "act_dir": w.act_dir.astype(np.int32),
        "origin": w.origin.astype(np.int32),
        "ex_fired": np.int32(env["fired"]),
        "bond_units_made": np.int32(w.bond_units_made),
        "bond_units_broken": np.int32(env["broken"]),
        "push_mass": w.push_mass.astype(np.int32),
        "vm_steps": w.vm_steps.astype(np.int32),
        "vm_status": w.vm_status.astype(np.int32),
    })
    return out, ev


def step_v2(cfg, params: dict, state: dict, actions) -> tuple[dict, dict]:
    """One tick of a v2 world (INTERFACE_CONTRACTS_v2 3.4). Pure: returns (state, events); inputs untouched."""
    s, actions = prepare(cfg, params, state, actions, cfg.n_agents)
    t = int(s["tick"])
    w = _World2(cfg, params, s)
    energy_before = w.energy.copy()
    alive_at_start = w.alive.copy()
    phase_basal(w)                                                           # 1
    acts = phase_actions(w, params, s, actions, t, _agent_action_v2)         # 2 (3: signals = signal_next)
    died = phase_deaths(w)                                                   # 4
    env = env_v2(cfg, params, w, t)                                          # 5
    return finish_v2(cfg, s, w, acts, energy_before, alive_at_start, died, actions, env)   # 6


__all__ = ["step_v2", "degree", "bond_toward", "neighbour", "bond_slot", "flood", "VM_STATUS", "schema"]
