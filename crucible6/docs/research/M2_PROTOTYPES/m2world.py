"""M2 prototype world: a single-world numpy implementation of the contract v2 DRAFT tick (throwaway, not src code).

Implements INTERFACE_CONTRACTS_v2_DRAFT.md section 3 literally (v1 phases copied from crucible6.ref.step, v2 phases
added at the stated positions): ATTACH/DETACH, PUSH (bounded flood), ACTIVATE, MARK, excitation (5.3),
excitation-coupled reactions (5.4), sealed mobile flow (5.6), structural integrity (5.7); the v2 energy invariant;
the kernel-side artifact tracker (section 6) and the counterfactual removal probe (section 6.4).
Not implemented here: EXEC/VM (section 7), contact conduction (optional toggle), observations.
"""
from __future__ import annotations

import copy
import os
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "src"))

from crucible6 import rng  # noqa: E402
from ccl import label_np  # noqa: E402

DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))
ROCK = 1
REL_OFF = (3, 0, 1)            # ATTACH/DETACH rel: 0 left, 1 ahead, 2 right (relative to the agent's facing)
I64 = np.int64


@dataclass
class Cfg:
    H: int = 32
    W: int = 40
    A: int = 3
    K: int = 6
    NA: int = 3
    n_symbols: int = 2
    # v1 constants
    solid_mass: int = 400
    rad_shift: int = 6
    cond_shift: int = 7
    mobility_shift: int = 5
    basal_cost: int = 1
    carry_cap: int = 400
    grasp_units: int = 1
    heat_units: int = 8
    agent_energy_cap: int = 1_000_000
    move_cost: int = 2
    turn_cost: int = 1
    grasp_cost: int = 1
    release_cost: int = 1
    react_cost: int = 1
    heat_cost: int = 1
    emit_cost: int = 1
    # M2 (contract v2 section 2)
    bonds: bool = True
    push: bool = True
    excitation: bool = True
    ex_chem: bool = True
    marks: bool = True
    bond_max: int = 4
    bond_energy: int = 4
    push_max_cells: int = 8
    push_force: int = 800
    push_mass_shift: int = 5
    n_marks: int = 4
    spark_energy: int = 4
    act_stim: int = 8
    attach_cost: int = 1
    detach_cost: int = 1
    push_cost: int = 1
    activate_cost: int = 1
    mark_cost: int = 1

    # ---------------------------------------------------------------- action layout (v1 ids, then v2 appended)
    @property
    def v1_n(self):
        return 6 + 2 * self.K + self.n_symbols

    def a_grasp(self, k): return 4 + k
    def a_release(self, k): return 4 + self.K + k
    @property
    def a_react(self): return 4 + 2 * self.K
    @property
    def a_heat(self): return 5 + 2 * self.K
    def a_emit(self, s): return 6 + 2 * self.K + s
    def a_attach(self, rel): return self.v1_n + rel
    def a_detach(self, rel): return self.v1_n + 3 + rel
    @property
    def a_push(self): return self.v1_n + 6
    @property
    def a_activate(self): return self.v1_n + 7
    def a_mark(self, v): return self.v1_n + 8 + v
    @property
    def a_exec(self): return self.v1_n + 9 + self.n_marks
    @property
    def n_actions(self): return self.v1_n + 10 + self.n_marks

    def decode(self, a):
        K, S, b = self.K, self.n_symbols, self.v1_n
        if a == 0: return "WAIT", 0
        if a == 1: return "MOVE", 0
        if a == 2: return "TURN_L", 0
        if a == 3: return "TURN_R", 0
        if 4 <= a < 4 + K: return "GRASP", a - 4
        if 4 + K <= a < 4 + 2 * K: return "RELEASE", a - 4 - K
        if a == self.a_react: return "REACT", 0
        if a == self.a_heat: return "APPLY_HEAT", 0
        if self.a_emit(0) <= a < self.a_emit(0) + S: return "EMIT", a - self.a_emit(0)
        if b <= a < b + 3: return "ATTACH", a - b
        if b + 3 <= a < b + 6: return "DETACH", a - b - 3
        if a == b + 6: return "PUSH", 0
        if a == b + 7: return "ACTIVATE", 0
        if b + 8 <= a <= b + 8 + self.n_marks: return "MARK", a - b - 8
        if a == self.a_exec: return "EXEC", 0
        raise ValueError(a)

    def cost(self, kind):
        return {"WAIT": 0, "MOVE": self.move_cost, "TURN_L": self.turn_cost, "TURN_R": self.turn_cost,
                "GRASP": self.grasp_cost, "RELEASE": self.release_cost, "REACT": self.react_cost,
                "APPLY_HEAT": self.heat_cost, "EMIT": self.emit_cost, "ATTACH": self.attach_cost,
                "DETACH": self.detach_cost, "PUSH": self.push_cost, "ACTIVATE": self.activate_cost,
                "MARK": self.mark_cost, "EXEC": 1}[kind]


# ------------------------------------------------------------------------------------------------- state helpers
def blank_state(cfg: Cfg) -> dict:
    H, W, A, K, NA = cfg.H, cfg.W, cfg.A, cfg.K, cfg.NA
    return {
        "tick": I64(0), "cell_terrain": np.zeros((H, W), np.int32), "cell_matter": np.zeros((H, W, K), np.int32),
        "cell_heat": np.zeros((H, W), np.int32), "agent_alive": np.ones(A, np.int32),
        "agent_pos": np.zeros((A, 2), np.int32), "agent_dir": np.zeros(A, np.int32),
        "agent_energy": np.full(A, 100_000, np.int32), "agent_carry": np.zeros((A, K), np.int32),
        "agent_signal": np.zeros(A, np.int32), "agent_last_action": np.zeros(A, np.int32),
        "agent_last_ok": np.ones(A, np.int32), "agent_last_denergy": np.zeros(A, np.int32),
        "agent_age": np.zeros(A, np.int32), "ledger_energy_in": I64(0), "ledger_energy_out": I64(0),
        "ledger_atoms_in": np.zeros(NA, I64), "ledger_atoms_out": np.zeros(NA, I64),
        # v2 (appended)
        "cell_bond": np.zeros((H, W, 2), np.int32), "cell_excite": np.zeros((H, W), np.int32),
        "cell_mark": np.zeros((H, W), np.int32),
    }


def sat(m):
    return np.minimum(m, 3)


def cell_props(P, m):
    """aff, ex, ih per cell (saturating composition sums, contract 3.2)."""
    s = sat(m).astype(I64)
    return s @ P["species_bond_aff"].astype(I64), s @ P["species_excit"].astype(I64), s @ P["species_inhib"].astype(I64)


def bond_slot(a, b):
    """(owner y, owner x, channel) of the edge between 4-neighbours a and b."""
    (ay, ax), (by, bx) = a, b
    if by == ay and bx == ax + 1: return ay, ax, 0
    if by == ay and bx == ax - 1: return by, bx, 0
    if bx == ax and by == ay + 1: return ay, ax, 1
    if bx == ax and by == ay - 1: return by, bx, 1
    raise ValueError((a, b))


def degree(B):
    d = B[:, :, 0].astype(I64) + B[:, :, 1]
    d[:, 1:] += B[:, :-1, 0]
    d[1:, :] += B[:-1, :, 1]
    return d


def nb_bond(B):
    """[H, W, 4] strength of the bond from each cell towards DIRS[d] (N, E, S, W)."""
    H, W = B.shape[:2]
    out = np.zeros((H, W, 4), I64)
    out[1:, :, 0] = B[:-1, :, 1]
    out[:, :, 1] = B[:, :, 0]
    out[:, :, 2] = B[:, :, 1]
    out[:, 1:, 3] = B[:, :-1, 0]
    return out


def shift(field, d, fill=0):
    """out[y, x] = field[y - dy, x - dx] (content moved by d), fill outside."""
    dy, dx = d
    out = np.full_like(field, fill)
    H, W = field.shape[:2]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = field[ys, xs]
    return out


def flood(B, sy, sx, N):
    """Contract 3.5: M_0 = {seed}; N bond dilations; ok iff |M_N| <= N."""
    be, bs = B[:, :, 0] > 0, B[:, :, 1] > 0
    M = np.zeros(be.shape, bool)
    M[sy, sx] = True
    for _ in range(N):
        D = M.copy()
        D[:, :-1] |= M[:, 1:] & be[:, :-1]
        D[:, 1:] |= M[:, :-1] & be[:, :-1]
        D[:-1, :] |= M[1:, :] & bs[:-1, :]
        D[1:, :] |= M[:-1, :] & bs[:-1, :]
        if np.array_equal(D, M):
            break
        M = D
    return M, int(M.sum()) <= N


# ------------------------------------------------------------------------------------------------- the tick
def step(cfg: Cfg, P: dict, st: dict, actions):
    H, W, A, K = cfg.H, cfg.W, cfg.A, cfg.K
    t = int(st["tick"])
    terrain = st["cell_terrain"]
    m = st["cell_matter"].astype(I64).copy()
    heat = st["cell_heat"].astype(I64).copy()
    alive = st["agent_alive"].astype(I64).copy()
    pos = st["agent_pos"].astype(I64).copy()
    dirs = st["agent_dir"].astype(I64).copy()
    energy = st["agent_energy"].astype(I64).copy()
    carry = st["agent_carry"].astype(I64).copy()
    B = st["cell_bond"].astype(I64).copy()
    ex = st["cell_excite"].astype(I64).copy()
    mark = st["cell_mark"].astype(I64).copy()
    mass = P["species_mass"].astype(I64)
    origin = np.arange(H * W, dtype=I64).reshape(H, W)
    stim = np.zeros((H, W), I64)
    e_before = energy.copy()
    alive0 = alive.copy()
    R = P["rx_reactants"].shape[0]
    ev = {"ok": np.zeros(A, np.int32), "act_front": np.full((A, 2), -1, np.int32), "act_dir": np.full(A, -1, np.int32),
          "rx_cell_count": np.zeros(R, np.int32), "rx_agent_count": np.zeros(R, np.int32), "ex_fired": 0,
          "bond_units_broken": 0, "push_mass": np.zeros(A, np.int32)}

    def inb(y, x): return 0 <= y < H and 0 <= x < W
    def solid(y, x): return terrain[y, x] == ROCK or int(m[y, x] @ mass) >= cfg.solid_mass
    def occupied(y, x, i=-1):
        return any(j != i and alive[j] == 1 and pos[j, 0] == y and pos[j, 1] == x for j in range(A))
    def holds(y, x): return int(m[y, x].sum()) > 0
    def aff(y, x): return int(sat(m[y, x]) @ P["species_bond_aff"])

    # 1 basal
    for i in range(A):
        if alive[i]:
            c = min(cfg.basal_cost, int(energy[i]))
            energy[i] -= c
            heat[pos[i, 0], pos[i, 1]] += c
    # 2 actions
    order = rng.agent_order(np, P["seed"], np.int64(t), A)
    last_a = st["agent_last_action"].astype(I64).copy()
    last_ok = st["agent_last_ok"].astype(I64).copy()
    sig = np.zeros(A, I64)
    for i in (int(j) for j in order):
        if not alive[i]:
            continue
        a = int(actions[i])
        kind, arg = cfg.decode(a)
        cost = cfg.cost(kind)
        ok = 0
        y, x = int(pos[i, 0]), int(pos[i, 1])
        d = int(dirs[i])
        fy, fx = y + DIRS[d][0], x + DIRS[d][1]
        ev["act_front"][i] = (fy, fx)
        ev["act_dir"][i] = d
        if energy[i] >= cost:
            energy[i] -= cost
            heat[y, x] += cost
            if kind == "WAIT":
                ok = 1
            elif kind == "MOVE":
                if inb(fy, fx) and not solid(fy, fx) and not occupied(fy, fx, i):
                    pos[i] = (fy, fx); ok = 1
            elif kind == "TURN_L":
                dirs[i] = (d + 3) % 4; ok = 1
            elif kind == "TURN_R":
                dirs[i] = (d + 1) % 4; ok = 1
            elif kind == "GRASP":
                if inb(fy, fx) and terrain[fy, fx] != ROCK:
                    n = min(cfg.grasp_units, int(m[fy, fx, arg]), cfg.carry_cap - int(carry[i].sum()))
                    if n > 0:
                        m[fy, fx, arg] -= n; carry[i, arg] += n; ok = 1
            elif kind == "RELEASE":
                if inb(fy, fx) and terrain[fy, fx] != ROCK and not occupied(fy, fx, i):
                    n = min(cfg.grasp_units, int(carry[i, arg]))
                    if n > 0:
                        carry[i, arg] -= n; m[fy, fx, arg] += n; ok = 1
            elif kind == "REACT":
                for r in range(R):
                    if not np.all(carry[i] >= P["rx_reactants"][r]): continue
                    c = int(P["rx_catalyst"][r])
                    if c != -1 and carry[i, c] < 1: continue
                    if energy[i] + int(P["rx_delta_e"][r]) < 0: continue
                    carry[i] += P["rx_products"][r].astype(I64) - P["rx_reactants"][r]
                    energy[i] += int(P["rx_delta_e"][r]); ev["rx_agent_count"][r] += 1; ok = 1
                    break
                if energy[i] > cfg.agent_energy_cap:
                    heat[y, x] += energy[i] - cfg.agent_energy_cap; energy[i] = cfg.agent_energy_cap
            elif kind == "APPLY_HEAT":
                n = min(cfg.heat_units, int(energy[i]))
                if inb(fy, fx) and terrain[fy, fx] != ROCK and n > 0:
                    energy[i] -= n; heat[fy, fx] += n; ok = 1
            elif kind == "EMIT":
                sig[i] = arg + 1; ok = 1
            elif kind in ("ATTACH", "DETACH") and cfg.bonds:
                gd = (d + REL_OFF[arg]) % 4
                gy, gx = fy + DIRS[gd][0], fx + DIRS[gd][1]
                if inb(fy, fx) and inb(gy, gx):
                    oy, ox, ch = bond_slot((fy, fx), (gy, gx))
                    s = int(B[oy, ox, ch])
                    if kind == "ATTACH":
                        if (terrain[fy, fx] != ROCK and terrain[gy, gx] != ROCK and holds(fy, fx) and holds(gy, gx)
                                and aff(fy, fx) + aff(gy, gx) >= P["bond_threshold"] and s < cfg.bond_max
                                and energy[i] >= cfg.bond_energy):
                            B[oy, ox, ch] = s + 1; energy[i] -= cfg.bond_energy; ok = 1
                    elif s >= 1:
                        B[oy, ox, ch] = s - 1; heat[oy, ox] += cfg.bond_energy; ok = 1
            elif kind == "PUSH" and cfg.push:
                dy, dx = DIRS[d]
                deg = degree(B)
                if inb(fy, fx) and terrain[fy, fx] != ROCK and (holds(fy, fx) or deg[fy, fx] > 0):
                    C, small = flood(B, fy, fx, cfg.push_max_cells)
                    good = small
                    if good:
                        cy, cx = np.nonzero(C)
                        for (cy_, cx_) in zip(cy, cx):
                            if occupied(cy_, cx_):                   # any alive agent (the pusher included)
                                good = False; break
                            ty, tx = cy_ + dy, cx_ + dx
                            if not inb(ty, tx) or terrain[ty, tx] == ROCK:
                                good = False; break
                            if not C[ty, tx] and (holds(ty, tx) or deg[ty, tx] > 0 or ex[ty, tx] != 0
                                                  or occupied(ty, tx)):
                                good = False; break
                    if good:
                        Mc = int((m[C] @ mass).sum())
                        w = 1 + (Mc >> cfg.push_mass_shift)
                        if Mc <= cfg.push_force and energy[i] >= w:
                            energy[i] -= w; heat[y, x] += w
                            ev["push_mass"][i] = Mc
                            Cd = shift(C, (dy, dx), False)
                            vac = C & ~Cd
                            for name, arr, fill in (("m", m, 0), ("B", B, 0), ("ex", ex, 0), ("mark", mark, 0),
                                                    ("origin", origin, -1)):
                                Cx = C[..., None] if arr.ndim == 3 else C
                                moved = shift(np.where(Cx, arr, fill), (dy, dx), fill)
                                Cdx = Cd[..., None] if arr.ndim == 3 else Cd
                                vx = vac[..., None] if arr.ndim == 3 else vac
                                new = np.where(Cdx, moved, np.where(vx, fill, arr))
                                arr[...] = new
                            ok = 1
            elif kind == "ACTIVATE" and cfg.excitation:
                if inb(fy, fx) and terrain[fy, fx] != ROCK and energy[i] >= cfg.spark_energy:
                    energy[i] -= cfg.spark_energy; heat[fy, fx] += cfg.spark_energy
                    stim[fy, fx] += cfg.act_stim; ok = 1
            elif kind == "MARK" and cfg.marks:
                if inb(fy, fx) and terrain[fy, fx] != ROCK and holds(fy, fx):
                    mark[fy, fx] = arg; ok = 1
        last_a[i] = a
        last_ok[i] = ok
        ev["ok"][i] = ok
    # 3 signals, 4 deaths
    died = np.zeros(A, I64)
    for i in range(A):
        if alive[i] and energy[i] == 0:
            alive[i] = 0; died[i] = 1
            m[pos[i, 0], pos[i, 1]] += carry[i]; carry[i] = 0
    # 5 environment
    not_rock = terrain != ROCK
    heat += P["sun"].astype(I64)                                                     # 5.1
    e_in = int(P["sun"].sum())
    atoms_in = np.zeros(cfg.NA, I64)                                                 # 5.2 sources
    for q in range(P["src_species"].shape[0] if "src_species" in P else 0):
        if (t + int(P["src_phase"][q])) % int(P["src_period"][q]) != 0:
            continue
        sy_, sx_, sk_ = int(P["src_y"][q]), int(P["src_x"][q]), int(P["src_species"][q])
        if terrain[sy_, sx_] == ROCK:
            continue
        m[sy_, sx_, sk_] += 1
        atoms_in += P["species_comp"][sk_]
        e_in += int(P["species_mu"][sk_])
    # 5.3 excitation (simultaneous)
    fired = np.zeros((H, W), bool)
    if cfg.excitation:
        _, exv, ihv = cell_props(P, m)
        src = np.where(ex == 1, np.where(ihv >= P["ih_min"], -1, 1), 0)
        nb = nb_bond(B)
        inp = stim.copy()
        inp += nb[:, :, 0] * shift(src, (1, 0))          # neighbour to the north: its value shifted down
        inp += nb[:, :, 1] * shift(src, (0, -1))
        inp += nb[:, :, 2] * shift(src, (-1, 0))
        inp += nb[:, :, 3] * shift(src, (0, 1))
        excitable = not_rock & (exv >= P["ex_min"])
        trigger = (inp >= P["ex_threshold"]) | ((heat >= P["ex_fire_heat"]) & (inp >= 0))
        fired = (ex == 0) & excitable & trigger & (heat >= P["ex_energy"])
        ending = ex == 1
        new = ex.copy()
        new[ending] = -int(P["ex_refractory"])
        recov = (ex < 0)
        new[recov] = ex[recov] + 1
        inhib = (ex <= 0) & (inp < 0) & ~fired
        new[inhib] = -int(P["ex_refractory"])
        new[fired] = 1
        heat += np.where(ending, int(P["ex_energy"]), 0) - np.where(fired, int(P["ex_energy"]), 0)
        ex = new
        ev["ex_fired"] = int(fired.sum())
    # 5.4 reactions (excitation-coupled activation)
    for r in range(R):
        reac = P["rx_reactants"][r].astype(I64); prod = P["rx_products"][r].astype(I64)
        de = int(P["rx_delta_e"][r]); c = int(P["rx_catalyst"][r])
        act = np.full((H, W), int(P["rx_activation"][r]), I64)
        if cfg.ex_chem:
            act = np.where(ex == 1, np.maximum(0, act - int(P["rx_ex_drop"][r])), act)
        f = not_rock.copy()
        for k in np.flatnonzero(reac):
            f &= m[:, :, k] >= reac[k]
        if c != -1:
            f &= m[:, :, c] >= 1
        f &= (heat >= act) & (heat + de >= 0)
        if f.any():
            m[f] += prod - reac; heat[f] += de
        ev["rx_cell_count"][r] = int(f.sum())
    # 5.5 heat diffusion
    g = np.minimum(16, P["terrain_cond"][terrain] + (P["species_cond"] * np.minimum(m, 3)).sum(-1))
    heat = heat + edge_flows(heat, np.minimum(g[:-1], g[1:]), np.minimum(g[:, :-1], g[:, 1:]), cfg.cond_shift)
    # 5.6 mobile matter: edges between two non-ROCK, unbonded cells (bonded matter is sealed)
    deg = degree(B)
    free = not_rock & (deg == 0)
    fv = (free[:-1] & free[1:]).astype(I64)
    fh = (free[:, :-1] & free[:, 1:]).astype(I64)
    for k in range(K):
        mk = int(P["species_mobility"][k])
        if mk > 0:
            m[:, :, k] = m[:, :, k] + edge_flows(m[:, :, k], fv * mk, fh * mk, cfg.mobility_shift)
    # 5.7 structural integrity (all from the pre-phase field; releases applied at once)
    if cfg.bonds or cfg.marks or cfg.excitation:
        affv, _, _ = cell_props(P, m)
        hold = m.sum(-1) > 0
        rel = np.zeros((H, W), I64)
        for ch, (dy, dx) in ((0, (0, 1)), (1, (1, 0))):
            s = B[:, :, ch]
            hb = shift(hold, (-dy, -dx), False)                      # holds(neighbour)
            ab = shift(affv, (-dy, -dx), 0)
            hn = shift(heat, (-dy, -dx), 0)
            valid = hold & hb & (affv + ab >= P["bond_threshold"])
            brk = (s > 0) & ~valid
            melt = (s > 0) & valid & (np.maximum(heat, hn) >= P["bond_melt_heat"])
            rel += np.where(brk, s * cfg.bond_energy, 0) + np.where(melt, cfg.bond_energy, 0)
            ev["bond_units_broken"] += int(np.where(brk, s, 0).sum() + melt.sum())
            B[:, :, ch] = np.where(brk, 0, np.where(melt, s - 1, s))
        empty = ~hold
        rel += np.where(empty & (ex == 1), int(P["ex_energy"]), 0)
        ex = np.where(empty, 0, ex)
        mark = np.where(empty, 0, mark)
        heat = heat + rel
    # 5.8 radiation
    loss = heat >> cfg.rad_shift
    heat -= loss
    e_out = int(loss.sum())
    # 6 bookkeeping
    out = dict(st)
    out.update({
        "tick": I64(t + 1), "cell_matter": m.astype(np.int32), "cell_heat": heat.astype(np.int32),
        "agent_alive": alive.astype(np.int32), "agent_pos": pos.astype(np.int32), "agent_dir": dirs.astype(np.int32),
        "agent_energy": energy.astype(np.int32), "agent_carry": carry.astype(np.int32), "agent_signal": sig.astype(np.int32),
        "agent_last_action": last_a.astype(np.int32), "agent_last_ok": last_ok.astype(np.int32),
        "agent_last_denergy": np.where(alive0 == 1, energy - e_before, 0).astype(np.int32),
        "agent_age": (st["agent_age"] + (alive == 1)).astype(np.int32),
        "ledger_energy_in": I64(int(st["ledger_energy_in"]) + e_in),
        "ledger_energy_out": I64(int(st["ledger_energy_out"]) + e_out),
        "ledger_atoms_in": (st["ledger_atoms_in"].astype(I64) + atoms_in),
        "cell_bond": B.astype(np.int32), "cell_excite": ex.astype(np.int32), "cell_mark": mark.astype(np.int32),
    })
    ev["origin"] = origin.astype(np.int32)
    ev["actions"] = np.asarray(actions, np.int32)
    ev["died"] = died.astype(np.int32)
    return out, ev


def edge_flows(field, gv, gh, s):
    delta = np.zeros_like(field)
    d = field[:-1, :] - field[1:, :]
    f = np.sign(d) * ((np.abs(d) * gv) >> s)
    delta[:-1, :] -= f; delta[1:, :] += f
    d = field[:, :-1] - field[:, 1:]
    f = np.sign(d) * ((np.abs(d) * gh) >> s)
    delta[:, :-1] -= f; delta[:, 1:] += f
    return delta


# ------------------------------------------------------------------------------------------------- invariants
def total_energy(cfg, P, st):
    mu = P["species_mu"].astype(I64)
    return (int(st["cell_heat"].astype(I64).sum()) + int(st["agent_energy"].astype(I64).sum())
            + int((st["cell_matter"].astype(I64) @ mu).sum()) + int((st["agent_carry"].astype(I64) @ mu).sum())
            + cfg.bond_energy * int(st["cell_bond"].astype(I64).sum())
            + int(P["ex_energy"]) * int((st["cell_excite"] == 1).sum()))


def total_atoms(P, st):
    comp = P["species_comp"].astype(I64)
    return (st["cell_matter"].astype(I64).reshape(-1, comp.shape[0]).sum(0) + st["agent_carry"].astype(I64).sum(0)) @ comp


def check_invariants(cfg, P, s0, s1):
    e_ok = total_energy(cfg, P, s1) == total_energy(cfg, P, s0) + (int(s1["ledger_energy_in"]) - int(s0["ledger_energy_in"])) \
        - (int(s1["ledger_energy_out"]) - int(s0["ledger_energy_out"]))
    a_ok = np.array_equal(total_atoms(P, s1), total_atoms(P, s0) + (s1["ledger_atoms_in"] - s0["ledger_atoms_in"])
                          - (s1["ledger_atoms_out"] - s0["ledger_atoms_out"]))
    B = s1["cell_bond"]
    hold = s1["cell_matter"].sum(-1) > 0
    bonds_ok = bool((B >= 0).all() and (B <= cfg.bond_max).all() and (B[:, -1, 0] == 0).all() and (B[-1, :, 1] == 0).all())
    endpoints = (degree(B.astype(I64)) == 0) | hold
    marks_ok = bool(((s1["cell_mark"] == 0) | hold).all())
    nonneg = all((s1[f] >= 0).all() for f in ("cell_matter", "cell_heat", "agent_energy", "agent_carry"))
    return {"energy_ok": bool(e_ok), "atoms_ok": bool(a_ok), "bonds_ok": bonds_ok and bool(endpoints.all()),
            "marks_ok": marks_ok, "nonneg_ok": bool(nonneg)}


# ------------------------------------------------------------------------------------------------- artifact tracker
class Tracker:
    """Kernel-side artifact identity and lineage (contract v2 section 6). Pure function of (state, events) per tick;
    never read by the world transition and never observed by learners."""

    def __init__(self, cfg: Cfg):
        self.cfg = cfg
        self.art = np.zeros((cfg.H, cfg.W), I64)      # persistent artifact id per cell (0 = none)
        self.part = np.zeros((cfg.H, cfg.W), I64)     # id of the artifact the cell first belonged to (dependency)
        self.next_id = 1
        self.records = []
        self.info = {}                                # id -> dict(builders, users, created, parents, absorbed)

    def labels(self, st):
        B = st["cell_bond"]
        sup = (degree(B.astype(I64)) > 0) | (st["cell_mark"] > 0)
        L, it, conv = label_np(B[:, :, 0] > 0, B[:, :, 1] > 0, sup, self.cfg.H * self.cfg.W)
        assert conv
        return np.where(sup, L, -1)

    def step(self, st, ev, P):
        cfg, t = self.cfg, int(st["tick"]) - 1
        o = ev["origin"].astype(I64)
        prev = np.where(o >= 0, self.art.reshape(-1)[np.clip(o, 0, None)], 0)
        prevpart = np.where(o >= 0, self.part.reshape(-1)[np.clip(o, 0, None)], 0)
        L = self.labels(st)
        comps = sorted(set(L[L >= 0].tolist()))
        # heir of each previous id: the component holding most of its cells (tie: smallest canonical label)
        cnt = {}
        for lab in comps:
            ids, n = np.unique(prev[(L == lab) & (prev > 0)], return_counts=True)
            for p_, n_ in zip(ids.tolist(), n.tolist()):
                cnt.setdefault(p_, []).append((-n_, lab))
        heir = {p_: min(v)[1] for p_, v in cnt.items()}
        new = np.zeros_like(self.art)
        newpart = np.where(L >= 0, prevpart, 0)
        for lab in comps:
            C = L == lab
            present = sorted(set(prev[C & (prev > 0)].tolist()))
            inherit = [p_ for p_ in present if heir[p_] == lab]
            if inherit:
                aid = min(inherit)
                if len(inherit) > 1:
                    self.records.append({"tick": t, "kind": "merge", "id": aid, "absorbed": inherit[1:]})
                    self.info[aid]["absorbed"] += inherit[1:]
                    for q in inherit[1:]:
                        self.info[q]["merged_into"] = aid
            else:
                aid = self.next_id
                self.next_id += 1
                kind = "split" if present else "create"
                self.records.append({"tick": t, "kind": kind, "id": aid, "parents": present})
                self.info[aid] = {"created": t, "parents": present, "builders": {}, "users": {}, "absorbed": [],
                                  "kind": kind}
            new[C] = aid
            newpart[C & (newpart == 0)] = aid
        for p_ in sorted(set(prev[prev > 0].tolist()) - set(heir)):
            self.records.append({"tick": t, "kind": "dissolve", "id": p_})
        self.art, self.part = new, newpart
        # attribution from this tick's successful actions (front cell at action time)
        for i in range(cfg.A):
            if not ev["ok"][i]:
                continue
            kind, arg = cfg.decode(int(ev["actions"][i]))
            fy, fx = (int(v) for v in ev["act_front"][i])
            if not (0 <= fy < cfg.H and 0 <= fx < cfg.W):
                continue
            if kind == "PUSH":                       # the pushed content moved by one cell in act_dir
                dy, dx = DIRS[int(ev["act_dir"][i])]
                fy, fx = fy + dy, fx + dx
            aid = int(self.art[fy, fx])
            if aid == 0:
                continue
            role = "builders" if kind in ("ATTACH", "DETACH", "RELEASE", "GRASP", "MARK") else "users"
            if kind in ("ACTIVATE", "PUSH", "EXEC") or role == "builders":
                self.info[aid][role][i] = self.info[aid][role].get(i, 0) + 1

    def summary(self, st):
        out = {}
        for aid in sorted(set(self.art[self.art > 0].tolist())):
            C = self.art == aid
            inf = self.info[aid]
            out[aid] = {"cells": int(C.sum()), "bond_units": int((st["cell_bond"][C]).sum()),
                        "composition": st["cell_matter"][C].sum(0).tolist(), "created": inf["created"],
                        "kind": inf["kind"], "parents": inf["parents"], "absorbed": inf["absorbed"],
                        "builders": {int(k): v for k, v in inf["builders"].items()},
                        "users": {int(k): v for k, v in inf["users"].items()},
                        "parts": sorted(set(self.part[C].tolist()))}
        return out


# ------------------------------------------------------------------------------------------------- removal probe
def remove(cfg, P, st, F, mode):
    """Contract 6.4: unbond (bonds touching F -> 0, excitation and marks in F cleared; their stored energy goes to the
    explicit probe sink ledger_energy_out) or excise (unbond + matter in F removed to ledger_atoms_out/energy_out)."""
    s = copy.deepcopy(st)
    B = s["cell_bond"].astype(I64)
    Fe = F | shift(F, (0, -1), False)          # east bond of (y,x) touches F if (y,x) or (y,x+1) in F
    Fs = F | shift(F, (-1, 0), False)
    sink = cfg.bond_energy * int(np.where(Fe, B[:, :, 0], 0).sum() + np.where(Fs, B[:, :, 1], 0).sum())
    B[:, :, 0] = np.where(Fe, 0, B[:, :, 0])
    B[:, :, 1] = np.where(Fs, 0, B[:, :, 1])
    sink += int(P["ex_energy"]) * int(((s["cell_excite"] == 1) & F).sum())
    s["cell_excite"] = np.where(F, 0, s["cell_excite"]).astype(np.int32)
    s["cell_mark"] = np.where(F, 0, s["cell_mark"]).astype(np.int32)
    s["cell_bond"] = B.astype(np.int32)
    if mode == "excise":
        mF = s["cell_matter"][F].astype(I64)
        sink += int((mF @ P["species_mu"].astype(I64)).sum())
        s["ledger_atoms_out"] = s["ledger_atoms_out"] + mF.sum(0) @ P["species_comp"].astype(I64)
        s["cell_matter"] = np.where(F[..., None], 0, s["cell_matter"]).astype(np.int32)
    s["ledger_energy_out"] = I64(int(s["ledger_energy_out"]) + sink)
    return s


def probe(cfg, P, st0, F, actions_seq, mode="unbond"):
    """Run factual and counterfactual branches with the same (open-loop) actions; report divergence of the defined
    observables: O1 agents (energy, alive, pos, carry), O2 reaction firings, O3 matter outside F, O4 heat outside F."""
    a, b = copy.deepcopy(st0), remove(cfg, P, st0, F, mode)
    first = {"O1": None, "O2": None, "O3": None, "O4": None}
    tot = {"O2_rx_factual": 0, "O2_rx_counterfactual": 0}
    inv_ok = True
    b0 = b
    for k, acts in enumerate(actions_seq):
        a, ea = step(cfg, P, a, acts)
        b, eb = step(cfg, P, b, acts)
        inv_ok &= all(check_invariants(cfg, P, b0, b).values())
        tot["O2_rx_factual"] += int(ea["rx_cell_count"].sum())
        tot["O2_rx_counterfactual"] += int(eb["rx_cell_count"].sum())
        o1 = any(not np.array_equal(a[f], b[f]) for f in ("agent_energy", "agent_alive", "agent_pos", "agent_carry"))
        o2 = not np.array_equal(ea["rx_cell_count"], eb["rx_cell_count"])
        o3 = not np.array_equal(a["cell_matter"][~F], b["cell_matter"][~F])
        o4 = not np.array_equal(a["cell_heat"][~F], b["cell_heat"][~F])
        for key, flag in (("O1", o1), ("O2", o2), ("O3", o3), ("O4", o4)):
            if flag and first[key] is None:
                first[key] = k
    functional = any(first[k] is not None for k in ("O1", "O2", "O3"))
    return {"mode": mode, "footprint_cells": int(F.sum()), "first_divergence_tick": first, "functional": functional,
            "invariants_ok_counterfactual": bool(inv_ok), **tot,
            "final_carry_factual": a["agent_carry"].tolist(), "final_carry_counterfactual": b["agent_carry"].tolist()}
