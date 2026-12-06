"""Track D (scripted, privileged diagnostics) constructions on the reference backend, contract v2.

Scripted controllers build arrangements with ELEMENTARY ACTIONS ONLY (MOVE, TURN, RELEASE, ATTACH, ACTIVATE, PUSH,
GRASP) and then drive them, reproducing the M2 prototypes (docs/research/M2_PROTOTYPES: excitation_circuits.py,
machine_probe.py) on ``crucible6.ref.step`` with the adopted rulings (L1 contact conduction on, L5 firing cost, L6
per-cell thresholds, L14 REACT). Scripts read the true state (Track D may); they are never evidence of learning.
Every tick checks the v2 invariants. ``World.log`` keeps the per-tick action vectors so other backends can replay
the same episodes (INTERFACE_CONTRACTS_v2 3.11).

Hand-made laws (one hidden-law instance; a generated world draws these): species 0 E excitable conductor
(excit 3, aff 3), 1 I inhibitor (inhib 3, aff 1), 2 X and 3 Y reactants, 4 Z product (mobile 2), 5 G inert glue
(aff 3). Atoms: E = a, I = b, X = c, Y = ac, Z = acc, G = bb. Reaction r0: X + Y -> Z, activation 100 (above the
ambient heat of a sun = 1 world), rx_ex_drop 95 (it runs only in an excited cell), delta_e = 8.
"""
from __future__ import annotations

import copy
from collections import deque

import numpy as np

from ..config import ChemistryBudget
from ..gen import schema2
from ..gen.handmade import tiny_params, tiny_state
from ..gen.schema2 import M2Config, WorldConfigV2
from ..schema import DIRS, TERRAIN_ROCK
from .invariants import invariants
from .step import step
from .step2 import REL_OFF, bond_slot

E, I, X, Y, Z, G = range(6)
WIRE = {E: 1}
INHIB = {E: 1, I: 1}


def proto_world(H: int = 32, W: int = 40, A: int = 3, ex_refractory: int = 2, m2: M2Config | None = None):
    """(cfg, params, state) of the prototype laws: a blank floor world, sun 1 everywhere, agents with large energy."""
    cfg = WorldConfigV2(height=H, width=W, n_agents=A, n_symbols=2, n_sources=0, carry_cap=400,
                        agent_energy_cap=1_000_000, agent_energy_init=100_000,
                        chemistry=ChemistryBudget(n_atoms=3, n_species=6), m2=m2 if m2 is not None else M2Config())
    comp = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 0, 2], [0, 2, 0]]
    params = tiny_params(
        cfg, comp, mu=[10, 8, 12, 30, 34, 20], mass=[1, 1, 2, 3, 5, 4], cond=[1] * 6, mobility=[0, 0, 0, 0, 2, 0],
        reactions=[{"reactants": {X: 1, Y: 1}, "products": {Z: 1}, "activation": 100, "ex_drop": 95}],
        sun=np.ones((H, W), np.int32), terrain_cond=(8, 1, 12), seed=7,
        v2={"species_bond_aff": [3, 1, 0, 0, 0, 3], "species_excit": [3, 0, 0, 0, 0, 0],
            "species_inhib": [0, 3, 0, 0, 0, 0], "species_econd": [0] * 6, "species_excitability": [0] * 6,
            "bond_threshold": 4, "bond_melt_heat": 300, "ex_min": 3, "ih_min": 3, "ex_threshold_base": 2,
            "ex_refractory": ex_refractory, "ex_energy": 2, "ex_fire_heat": 250, "econd_min": 99})
    state = tiny_state(cfg, agents=[{"pos": (0, 0), "dir": 1, "energy": 100_000} for _ in range(A)])
    return cfg, params, state


class World:
    """A reference-backend run with per-tick invariant checks and an action log."""

    def __init__(self, cfg, params, state):
        self.cfg, self.P, self.st = cfg, params, state
        self.s0 = copy.deepcopy(state)
        self.log: list[list[int]] = []
        self.oks: list[list[int]] = []
        self.inv_fail: list = []
        self.n_actions_taken = 0

    def fork(self) -> "World":
        w = copy.copy(self)
        w.st = copy.deepcopy(self.st)
        w.log, w.oks, w.inv_fail = list(self.log), list(self.oks), []
        return w

    def tick(self, actions) -> dict:
        s1, ev = step(self.cfg, self.P, self.st, np.asarray(actions, np.int32))
        rep = invariants(self.cfg, self.P, self.s0, s1)
        if not rep["ok"]:
            self.inv_fail.append((int(s1["tick"]), rep))
        self.st = s1
        self.log.append([int(a) for a in actions])
        self.oks.append(ev["ok"].tolist())
        self.n_actions_taken += sum(1 for a in actions if a != 0)
        return ev

    def run(self, scripts: dict, max_ticks: int = 20000, on_tick=None) -> None:
        """scripts: {agent: generator yielding action ids}; finished scripts WAIT; stops when all finish."""
        gens = dict(scripts)
        for _ in range(max_ticks):
            if not gens:
                return
            acts = [0] * self.cfg.n_agents
            for i in list(gens):
                try:
                    acts[i] = next(gens[i])
                except StopIteration:
                    del gens[i]
            if not gens and not any(acts):
                return
            ev = self.tick(acts)
            if on_tick:
                on_tick(self, ev)
        raise RuntimeError("scripts did not finish")

    def last_ok(self, i: int) -> int:
        return self.oks[-1][i]


# ---------------------------------------------------------------------------------------------- primitives
def passable(w: World, y: int, x: int, i: int) -> bool:
    cfg, st = w.cfg, w.st
    if not (0 <= y < cfg.height and 0 <= x < cfg.width) or st["cell_terrain"][y, x] == TERRAIN_ROCK:
        return False
    if int(st["cell_matter"][y, x].astype(np.int64) @ w.P["species_mass"].astype(np.int64)) >= cfg.solid_mass:
        return False
    return not any(j != i and st["agent_alive"][j] == 1 and tuple(st["agent_pos"][j]) == (y, x)
                   for j in range(cfg.n_agents))


def bfs(w: World, i: int, goals: set):
    start = tuple(int(v) for v in w.st["agent_pos"][i])
    if start in goals:
        return [start]
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        for dy, dx in DIRS:
            n = (c[0] + dy, c[1] + dx)
            if n in prev or not passable(w, n[0], n[1], i):
                continue
            prev[n] = c
            if n in goals:
                path = [n]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1]
            q.append(n)
    return None


def face(w: World, i: int, d: int):
    while int(w.st["agent_dir"][i]) != d:
        cur = int(w.st["agent_dir"][i])
        yield 3 if (d - cur) % 4 == 1 else 2       # TURN_R if one step clockwise, else TURN_L


def goto_face(w: World, i: int, t: tuple, avoid=()):
    """Stand on a free cell adjacent to t (not in avoid), facing t."""
    for _ in range(200):
        goals = {}
        for d, (dy, dx) in enumerate(DIRS):
            p = (t[0] - dy, t[1] - dx)
            if p not in avoid and passable(w, p[0], p[1], i):
                goals[p] = d
        path = bfs(w, i, set(goals))
        if path is None:
            raise RuntimeError(f"agent {i}: no path to face {t}")
        for a, b in zip(path, path[1:]):
            yield from face(w, i, DIRS.index((b[0] - a[0], b[1] - a[1])))
            yield 1                                   # MOVE
            if tuple(int(v) for v in w.st["agent_pos"][i]) != b:
                break                                 # blocked: re-plan
        else:
            p = tuple(int(v) for v in w.st["agent_pos"][i])
            if p in goals:
                yield from face(w, i, goals[p])
                return
    raise RuntimeError("goto_face: too many re-plans")


def place(w: World, i: int, cell: tuple, units: dict):
    yield from goto_face(w, i, cell)
    for k, n in units.items():
        for _ in range(n):
            yield 4 + w.cfg.chemistry.n_species + k    # RELEASE(k)
            if not w.last_ok(i):
                raise RuntimeError(f"RELEASE failed at {cell}")


def bond(w: World, i: int, a: tuple, b: tuple, strength: int):
    yield from goto_face(w, i, a, avoid=(b,))
    d = int(w.st["agent_dir"][i])
    rel = [r for r in range(3) if (a[0] + DIRS[(d + REL_OFF[r]) % 4][0], a[1] + DIRS[(d + REL_OFF[r]) % 4][1]) == b]
    if not rel:
        raise RuntimeError((a, b, d))
    oy, ox, ch = bond_slot(a, b)
    while int(w.st["cell_bond"][oy, ox, ch]) < strength:
        yield schema2.a_attach(w.cfg, rel[0])
        if not w.last_ok(i):
            raise RuntimeError(f"ATTACH failed {a}-{b}")


def build(w: World, i: int, cells: list, bonds: list):
    """cells: [(cell, {species: units})]; bonds: [(a, b, strength)] (all cells placed first)."""
    for c, u in cells:
        yield from place(w, i, c, u)
    for a, b, s in bonds:
        yield from bond(w, i, a, b, s)


def wait(n: int):
    for _ in range(n):
        yield 0


def chain(cells: list, s: int = 2) -> list:
    return [(a, b, s) for a, b in zip(cells, cells[1:])]


def excited_trace(w: World, cells: list, n: int, acts_at: dict | None = None) -> dict:
    """Run n ticks (WAIT unless acts_at[k] gives actions); {cell: [ticks (from 0) at which it is excited]}."""
    tr = {c: [] for c in cells}
    for k in range(n):
        w.tick((acts_at or {}).get(k, [0] * w.cfg.n_agents))
        for c in cells:
            if w.st["cell_excite"][c] == 1:
                tr[c].append(k)
    return tr


# ---------------------------------------------------------------------------------------------- circuits (P2)
def gate_spec(oy: int, ox: int, kind: str) -> dict:
    """Threshold gate: two 5-cell input wires meet a gate cell; AND = weights (1, 1), OR = (2, 2), A-AND-NOT-B =
    (2, 1) with B's last cell inhibitory."""
    A = [(oy, ox + k) for k in range(5)]
    Bw = [(oy + 2, ox + k) for k in range(5)]
    Gc = (oy + 1, ox + 4)
    out = [(oy + 1, ox + 5 + k) for k in range(3)]
    cells = [(c, WIRE) for c in A + Bw[:-1] + [Gc] + out]
    cells.append((Bw[-1], INHIB if kind == "ANDNOT" else WIRE))
    s_a, s_b = {"AND": (1, 1), "OR": (2, 2), "ANDNOT": (2, 1)}[kind]
    bonds = chain(A) + chain(Bw) + [(A[-1], Gc, s_a), (Bw[-1], Gc, s_b), (Gc, out[0], 2)] + chain(out)
    return {"cells": cells, "bonds": bonds, "padA": A[0], "padB": Bw[0], "out": out[-1]}


def latch_spec(oy: int, ox: int) -> dict:
    """Set/reset latch: a 2x2 excitation ring, a directional set circuit and a two-inhibitor reset."""
    A, B, C, D = (oy + 2, ox + 5), (oy + 2, ox + 6), (oy + 3, ox + 6), (oy + 3, ox + 5)
    Y1, Y2, Zc, Xc = (oy + 1, ox + 5), (oy + 2, ox + 4), (oy + 1, ox + 4), (oy + 3, ox + 4)
    setw = [(oy + 1, ox + k) for k in range(4)] + [Zc]
    IB, IC, M, N = (oy + 2, ox + 7), (oy + 3, ox + 7), (oy + 3, ox + 8), (oy + 2, ox + 8)
    resw = [(oy + 3, ox + 11), (oy + 3, ox + 10), (oy + 3, ox + 9), M]
    tap = [D, (oy + 4, ox + 5), (oy + 5, ox + 5), (oy + 6, ox + 5)]
    wire_cells = [A, B, C, D, Y1, Y2] + setw + [N] + resw + tap[1:]
    cells = [(c, WIRE) for c in dict.fromkeys(wire_cells)] + [(c, INHIB) for c in (Xc, IB, IC)]
    bonds = (chain([A, B, C, D, A]) + chain(setw) + [(Zc, Y1, 2), (Zc, Y2, 2), (Y1, A, 1), (Y2, A, 1),
             (Y2, Xc, 2), (Xc, D, 1)] + chain(resw) + [(M, IC, 2), (M, N, 2), (N, IB, 2), (IB, B, 1), (IC, C, 1)]
             + chain(tap))
    return {"cells": cells, "bonds": bonds, "set": setw[0], "reset": resw[0], "out": tap[-1], "ring": [A, B, C, D]}


def build_circuits(ex_refractory: int = 2):
    """Agent 0 builds a 10-cell wire, AND, OR and A-AND-NOT-B gates and the latch from loose matter it carries.
    Returns (built World, specs)."""
    cfg, P, st = proto_world(32, 40, 3, ex_refractory)
    st["agent_pos"][:] = [(0, 0), (31, 0), (31, 39)]
    st["agent_dir"][:] = [1, 0, 0]
    st["agent_carry"][0, E] = 300
    st["agent_carry"][0, I] = 40
    w = World(cfg, P, st)
    w.run({0: wait(5)})                                # sunlight warms every cell above ex_energy + 1
    wire = [(2, 2 + k) for k in range(10)]
    gates = {"AND": gate_spec(6, 2, "AND"), "OR": gate_spec(11, 2, "OR"), "ANDNOT": gate_spec(16, 2, "ANDNOT")}
    latch = latch_spec(22, 3)
    specs = [([(c, WIRE) for c in wire], chain(wire))] + [(g["cells"], g["bonds"]) for g in gates.values()] + \
        [(latch["cells"], latch["bonds"])]

    def builder():
        for cells, bonds in specs:
            yield from build(w, 0, cells, bonds)
        yield from goto_face(w, 0, (0, 30))           # park away from the circuits
    w.run({0: builder()})
    return w, {"wire": wire, "gates": gates, "latch": latch}


def wire_test(built: World, wire: list) -> dict:
    wt = built.fork()
    wt.run({0: goto_face(wt, 0, wire[0])})
    tr = excited_trace(wt, wire, 30, {0: [schema2.a_activate(wt.cfg), 0, 0]})
    return {"excited_ticks": tr,
            "one_cell_per_tick": all(tr[c] == [k] for k, c in enumerate(wire)),
            "single_pulse": all(len(v) == 1 for v in tr.values()), "invariant_failures": len(wt.inv_fail)}


def gate_table(built: World, g: dict) -> dict:
    gw = built.fork()
    gw.run({0: goto_face(gw, 0, g["padA"], avoid=(g["padB"],)), 1: goto_face(gw, 1, g["padB"], avoid=(g["padA"],))})
    act = schema2.a_activate(gw.cfg)
    table, fails = {}, 0
    for a in (0, 1):
        for b in (0, 1):
            f = gw.fork()
            tr = excited_trace(f, [g["out"]], 15, {0: [act if a else 0, act if b else 0, 0]})
            table[f"{a}{b}"] = int(bool(tr[g["out"]]))
            fails += len(f.inv_fail)
    return {"table": table, "invariant_failures": fails}


GATE_EXPECT = {"AND": {"00": 0, "01": 0, "10": 0, "11": 1}, "OR": {"00": 0, "01": 1, "10": 1, "11": 1},
               "ANDNOT": {"00": 0, "01": 0, "10": 1, "11": 0}}


def latch_test(built: World, latch: dict, ex_refractory: int) -> dict:
    """SET at ticks 10 and 80, RESET at 50 and 120; plus RESET at each of 8 ring phases after a SET."""
    lw = built.fork()
    lw.P = dict(lw.P, ex_refractory=np.int32(ex_refractory))
    lw.run({0: goto_face(lw, 0, latch["set"]), 1: goto_face(lw, 1, latch["reset"])})
    base = lw.fork()
    act = schema2.a_activate(lw.cfg)
    SET, RESET = [act, 0, 0], [0, act, 0]
    tr = excited_trace(lw, [latch["out"]] + latch["ring"], 150, {10: SET, 50: RESET, 80: SET, 120: RESET})
    out = tr[latch["out"]]

    def win(lo, hi):
        return [t for t in out if lo <= t < hi]
    excited_trace(base, [], 30, {0: SET})
    phases = {}
    for off in range(8):
        f = base.fork()
        tr2 = excited_trace(f, latch["ring"], 40, {off: RESET})
        phases[off] = sum(len([t for t in v if t > off + 8]) for v in tr2.values()) == 0
    res = {"before_set": len(win(0, 10)), "after_set": len(win(10, 50)), "after_reset": len(win(62, 80)),
           "after_set2": len(win(80, 120)), "after_reset2": len(win(132, 150)), "out_excited_ticks": out,
           "reset_kills_ring_at_all_8_offsets": all(phases.values()), "invariant_failures": len(lw.inv_fail)}
    res["latch_works"] = (res["before_set"] == 0 and res["after_set"] >= 5 and res["after_reset"] == 0 and
                          res["after_set2"] >= 5 and res["after_reset2"] == 0 and
                          res["reset_kills_ring_at_all_8_offsets"])
    return res


# ---------------------------------------------------------------------------------------------- machine (P3)
def build_machine():
    """Agent 0 builds a 7-cell wire; agent 1 builds a 2-cell chamber (E, X, Y) and bonds it to the wire's end;
    agent 0 builds a 2x2 inert pile and tries three pushes (free, into an obstacle, the 9-cell machine). Returns
    (World positioned for the experiment, info)."""
    cfg, P, st = proto_world(24, 32, 2)
    st["agent_pos"][:] = [(1, 1), (22, 1)]
    st["agent_dir"][:] = [1, 1]
    st["agent_carry"][0, [E, G, X]] = [40, 20, 4]
    st["agent_carry"][1, [E, X, Y]] = [10, 20, 20]
    w = World(cfg, P, st)
    w.run({0: wait(5)})
    wire = [(5, 3 + k) for k in range(7)]
    C1, C2 = (5, 10), (5, 11)
    pile = [(14, 20), (14, 21), (15, 20), (15, 21)]
    w.run({0: build(w, 0, [(c, WIRE) for c in wire], chain(wire))})
    chamber = {E: 1, X: 6, Y: 6}
    w.run({1: build(w, 1, [(C1, chamber), (C2, chamber)], [(C1, C2, 2)])})
    w.run({1: bond(w, 1, wire[-1], C1, 2)})
    w.run({0: build(w, 0, [(c, {G: 2}) for c in pile],
                    [(pile[0], pile[1], 1), (pile[2], pile[3], 1), (pile[0], pile[2], 1), (pile[1], pile[3], 1)])})
    pushes = {}

    def push_from(stand, d):
        tgt = (stand[0] + DIRS[d][0], stand[1] + DIRS[d][1])
        avoid = tuple((tgt[0] + dy, tgt[1] + dx) for dy, dx in DIRS if (tgt[0] + dy, tgt[1] + dx) != stand)

        def g():
            yield from goto_face(w, 0, tgt, avoid=avoid)
            assert tuple(int(v) for v in w.st["agent_pos"][0]) == stand
            yield schema2.a_push(cfg)
        return g()
    e_before = int(w.st["agent_energy"][0])
    w.run({0: push_from((14, 19), 1)})
    pushes["pile_east"] = {"ok": w.last_ok(0), "pile_cells": sorted(map(tuple, np.argwhere(
        w.st["cell_matter"][:, :, G] > 0).tolist())), "work_energy": e_before - int(w.st["agent_energy"][0])}
    w.run({0: place(w, 0, (14, 23), {X: 1})})
    w.run({0: push_from((14, 20), 1)})
    pushes["pile_into_obstacle"] = {"ok": w.last_ok(0)}
    w.run({0: push_from((5, 2), 1)})
    pushes["machine_too_large"] = {"ok": w.last_ok(0)}
    w.run({0: goto_face(w, 0, wire[0], avoid=((4, 3), (6, 3))), 1: goto_face(w, 1, C2, avoid=((6, 11), (5, 12)))})
    return w, {"wire": wire, "chamber": [C1, C2], "pile": pile, "pushes": pushes}


def machine_sequence(cfg, n: int = 70) -> list:
    """Open loop: agent 0 activates the wire pad every 4 ticks for 40 ticks; agent 1 then grasps Z 10 times."""
    seq = []
    for k in range(n):
        a0 = schema2.a_activate(cfg) if (k < 40 and k % 4 == 0) else 0
        a1 = 4 + Z if 45 <= k < 55 else 0
        seq.append([a0, a1])
    return seq


def unbond(cfg, params, state, footprint: np.ndarray) -> dict:
    """Removal (contract v2 6.4 'unbond', for diagnostics): every bond with an endpoint in the footprint is set to 0
    and excitation / marks in it cleared; the stored energy goes to ledger_energy_out (explicit probe sink)."""
    s = copy.deepcopy(state)
    B = s["cell_bond"].astype(np.int64)
    F = footprint
    Fe = F.copy()
    Fe[:, :-1] |= F[:, 1:]
    Fs = F.copy()
    Fs[:-1, :] |= F[1:, :]
    sink = schema2.m2_of(cfg).bond_energy * int(np.where(Fe, B[:, :, 0], 0).sum() + np.where(Fs, B[:, :, 1], 0).sum())
    B[:, :, 0] = np.where(Fe, 0, B[:, :, 0])
    B[:, :, 1] = np.where(Fs, 0, B[:, :, 1])
    sink += int(params["ex_energy"]) * int(((s["cell_excite"] == 1) & F).sum())
    s["cell_excite"] = np.where(F, 0, s["cell_excite"]).astype(np.int32)
    s["cell_mark"] = np.where(F, 0, s["cell_mark"]).astype(np.int32)
    s["cell_bond"] = B.astype(np.int32)
    s["ledger_energy_out"] = np.int64(int(s["ledger_energy_out"]) + sink)
    return s
