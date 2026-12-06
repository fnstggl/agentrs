"""M2 prototype 2: grounded computation is CONSTRUCTIBLE from the contract v2 draft rules (Track D evidence only).

A scripted controller (Track D) builds, with elementary actions only (MOVE/TURN/RELEASE/ATTACH), a wire, three
threshold gates (AND, OR, A-AND-NOT-B) and a set/reset latch (a 2x2 excitation ring with a directional set circuit
and a two-inhibitor reset), then drives the inputs with ACTIVATE and records the outputs. Every tick checks the v2
energy/atom/bond invariants. This shows the rules admit these functions; it says nothing about learnability.

    cd crucible6 && CUDA_VISIBLE_DEVICES="" taskset -c 104-111 PYTHONPATH=src \
        /workspace/venvs/crucible/bin/python docs/research/M2_PROTOTYPES/excitation_circuits.py
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import m2world as mw
import protoworld as pw
import trackd as td

HERE = os.path.dirname(os.path.abspath(__file__))
E, I = pw.E, pw.I


def gate_spec(oy, ox, kind):
    A = [(oy, ox + k) for k in range(5)]
    Bw = [(oy + 2, ox + k) for k in range(5)]
    G = (oy + 1, ox + 4)
    out = [(oy + 1, ox + 5 + k) for k in range(3)]
    cells = [(c, pw.WIRE) for c in A + Bw[:-1] + [G] + out]
    cells.append((Bw[-1], pw.INHIB if kind == "ANDNOT" else pw.WIRE))
    s_a, s_b = {"AND": (1, 1), "OR": (2, 2), "ANDNOT": (2, 1)}[kind]
    bonds = pw.chain(A) + pw.chain(Bw) + [(A[-1], G, s_a), (Bw[-1], G, s_b), (G, out[0], 2)] + pw.chain(out)
    return {"cells": cells, "bonds": bonds, "padA": A[0], "padB": Bw[0], "out": out[-1]}


def latch_spec(oy, ox):
    A, B, C, D = (oy + 2, ox + 5), (oy + 2, ox + 6), (oy + 3, ox + 6), (oy + 3, ox + 5)
    Y1, Y2, Zc, Xc = (oy + 1, ox + 5), (oy + 2, ox + 4), (oy + 1, ox + 4), (oy + 3, ox + 4)
    setw = [(oy + 1, ox + k) for k in range(4)] + [Zc]
    IB, IC, M, N = (oy + 2, ox + 7), (oy + 3, ox + 7), (oy + 3, ox + 8), (oy + 2, ox + 8)
    resw = [(oy + 3, ox + 11), (oy + 3, ox + 10), (oy + 3, ox + 9), M]
    tap = [D, (oy + 4, ox + 5), (oy + 5, ox + 5), (oy + 6, ox + 5)]
    wire_cells = [A, B, C, D, Y1, Y2] + setw + [N] + resw + tap[1:]
    cells = [(c, pw.WIRE) for c in dict.fromkeys(wire_cells)] + [(c, pw.INHIB) for c in (Xc, IB, IC)]
    bonds = (pw.chain([A, B, C, D, A]) + pw.chain(setw) + [(Zc, Y1, 2), (Zc, Y2, 2), (Y1, A, 1), (Y2, A, 1),
             (Y2, Xc, 2), (Xc, D, 1)] + pw.chain(resw) + [(M, IC, 2), (M, N, 2), (N, IB, 2), (IB, B, 1), (IC, C, 1)]
             + pw.chain(tap))
    return {"cells": cells, "bonds": bonds, "set": setw[0], "reset": resw[0], "out": tap[-1], "ring": [A, B, C, D]}


def excited_trace(w, cells, n, acts_at=None):
    """Run n ticks (WAIT unless acts_at[k] gives actions); return {cell: [ticks excited]} (tick index from 0)."""
    tr = {c: [] for c in cells}
    for k in range(n):
        acts = (acts_at or {}).get(k, [0] * w.cfg.A)
        w.tick(acts)
        for c in cells:
            if w.st["cell_excite"][c] == 1:
                tr[c].append(k)
    return tr


def main():
    t_start = time.time()
    cfg = mw.Cfg(H=32, W=40, A=3)
    P = pw.params(cfg)
    st = mw.blank_state(cfg)
    st["agent_pos"][:] = [(0, 0), (31, 0), (31, 39)]
    st["agent_dir"][:] = [1, 0, 0]
    st["agent_carry"][0, E] = 300
    st["agent_carry"][0, I] = 40
    w = td.World(cfg, P, st)
    # warm up: sunlight brings every cell above ex_energy before any excitation is needed
    w.run({0: td.wait(5)})

    wire = [(2, 2 + k) for k in range(10)]
    gates = {"AND": gate_spec(6, 2, "AND"), "OR": gate_spec(11, 2, "OR"), "ANDNOT": gate_spec(16, 2, "ANDNOT")}
    latch = latch_spec(22, 3)
    specs = [([(c, pw.WIRE) for c in wire], pw.chain(wire))] + [(g["cells"], g["bonds"]) for g in gates.values()] + \
        [(latch["cells"], latch["bonds"])]

    def builder():
        for cells, bonds in specs:
            yield from td.build(w, 0, cells, bonds)
        yield from td.goto_face(w, 0, (0, 30))          # park away from the circuits
    t0 = int(w.st["tick"])
    e0 = int(w.st["agent_energy"][0])
    w.run({0: builder()})
    built = {"ticks": int(w.st["tick"]) - t0, "elementary_actions": w.n_actions_taken,
             "builder_energy_spent": e0 - int(w.st["agent_energy"][0]),
             "cells": int((w.st["cell_matter"].sum(-1) > 0).sum()), "bond_units": int(w.st["cell_bond"].sum()),
             "artifacts": len(w.tracker.summary(w.st)), "invariant_failures": len(w.inv_fail)}
    res = {"build": built, "params": {k: (v if np.isscalar(v) else None) for k, v in P.items() if np.isscalar(v)}}
    S_built = w.fork()

    # ---------------------------------------------------------------- T1 wire
    wt = S_built.fork()
    wt.run({0: td.goto_face(wt, 0, wire[0])})
    tr = excited_trace(wt, wire, 30, {0: [cfg.a_activate, 0, 0]})
    res["wire"] = {"excited_ticks": {str(c): v for c, v in tr.items()},
                   "speed_cells_per_tick": 1.0 if all(tr[c] == [k] for k, c in enumerate(wire)) else None,
                   "single_pulse_unidirectional": all(len(v) == 1 for v in tr.values()),
                   "invariant_failures": len(wt.inv_fail)}

    # ---------------------------------------------------------------- T2 gates (two agents fire inputs together)
    res["gates"] = {}
    for name, g in gates.items():
        gw = S_built.fork()
        gw.run({0: td.goto_face(gw, 0, g["padA"], avoid=(g["padB"],)),
                1: td.goto_face(gw, 1, g["padB"], avoid=(g["padA"],))})
        table = {}
        for a in (0, 1):
            for b in (0, 1):
                f = gw.fork()
                acts = [cfg.a_activate if a else 0, cfg.a_activate if b else 0, 0]
                tr = excited_trace(f, [g["out"]], 15, {0: acts})
                table[f"{a}{b}"] = int(bool(tr[g["out"]]))
                assert not f.inv_fail
        expect = {"AND": {"00": 0, "01": 0, "10": 0, "11": 1}, "OR": {"00": 0, "01": 1, "10": 1, "11": 1},
                  "ANDNOT": {"00": 0, "01": 0, "10": 1, "11": 0}}[name]
        res["gates"][name] = {"truth_table_out": table, "expected": expect, "correct": table == expect}

    # ---------------------------------------------------------------- T3 latch
    def latch_run(Pr, label):
        lw = S_built.fork()
        lw.P = Pr
        lw.run({0: td.goto_face(lw, 0, latch["set"]), 1: td.goto_face(lw, 1, latch["reset"])})
        S_L = lw.fork()
        SET, RESET = [cfg.a_activate, 0, 0], [0, cfg.a_activate, 0]
        sched = {10: SET, 50: RESET, 80: SET, 120: RESET}
        tr = excited_trace(lw, [latch["out"]] + latch["ring"], 150, sched)
        out = tr[latch["out"]]
        win = lambda lo, hi: [t for t in out if lo <= t < hi]
        summary = {"out_pulses_before_set_0_10": len(win(0, 10)), "out_pulses_after_set_10_50": len(win(10, 50)),
                   "out_pulses_after_reset_62_80": len(win(62, 80)), "out_pulses_after_set_80_120": len(win(80, 120)),
                   "out_pulses_after_reset_132_150": len(win(132, 150)),
                   "out_excited_ticks": out, "set_at": [10, 80], "reset_at": [50, 120],
                   "period": (int(np.diff(win(15, 50)).min()) if len(win(15, 50)) > 1 else None),
                   "invariant_failures": len(lw.inv_fail)}
        # reset at every ring phase: set, wait, then reset at offsets 0..7 in separate forks
        phases = {}
        base = S_L.fork()
        excited_trace(base, [], 30, {0: SET})
        for off in range(8):
            f = base.fork()
            tr2 = excited_trace(f, latch["ring"], 40, {off: RESET})
            alive_after = sum(len([t for t in v if t > off + 8]) for v in tr2.values())
            phases[off] = alive_after == 0
        summary["reset_kills_ring_at_all_8_offsets"] = all(phases.values())
        summary["reset_by_offset"] = phases
        works = (summary["out_pulses_before_set_0_10"] == 0 and summary["out_pulses_after_set_10_50"] >= 5
                 and summary["out_pulses_after_reset_62_80"] == 0 and summary["out_pulses_after_set_80_120"] >= 5
                 and summary["out_pulses_after_reset_132_150"] == 0 and summary["reset_kills_ring_at_all_8_offsets"])
        summary["latch_works"] = works
        return summary

    res["latch"] = {}
    for r in (1, 2, 3):
        res["latch"][f"ex_refractory_{r}"] = latch_run(pw.params(cfg, ex_refractory=r), r)
    res["notes"] = ("Latch geometry (2x2 ring + directional set + two-inhibitor reset) was designed for refractory "
                    "period 2; other periods are run on the SAME built structure to show that the working geometry "
                    "depends on a hidden, discoverable law (the ring must satisfy L >= r + 2 and the reset must cover "
                    "the ring's recovery window).")
    res["artifacts_after_build"] = {str(k): {kk: vv for kk, vv in v.items() if kk in ("cells", "bond_units", "builders",
                                                                                         "kind")}
                                    for k, v in w.tracker.summary(w.st).items()}
    res["wall_s"] = round(time.time() - t_start, 1)
    print(json.dumps(res, indent=1, default=str))
    with open(os.path.join(HERE, "excitation_results.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
