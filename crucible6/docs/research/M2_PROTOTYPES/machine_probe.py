"""M2 prototype 3: a hand-built machine converts matter when activated, and removing it changes downstream state.

Track D controllers, elementary actions only:
  * agent 0 builds a 7-cell excitable wire (E3: the kernel tracker gives it an id and lineage);
  * agent 1 builds a 2-cell reaction chamber (E, X, Y) and bonds it to the wire's end (E4: incorporation, no
    simulator change; the tracker records a merge, the older id survives, builders {0, 1});
  * agent 0 builds an inert bonded pile (control) and PUSHes it (rigid motion; id survives via the origin map),
    then tries two pushes that must fail (collision; component larger than push_max_cells).
From the checkpoint S0 the same open-loop action sequence (agent 0 activates the wire pad every 4 ticks, agent 1
later grasps the product Z) runs in a factual branch and in counterfactual branches produced by the removal probe
(contract v2 6.4): composite, wire part, chamber part, inert pile, null removal; unbond and excise modes (E5).

    cd crucible6 && CUDA_VISIBLE_DEVICES="" taskset -c 104-111 PYTHONPATH=src \
        /workspace/venvs/crucible/bin/python docs/research/M2_PROTOTYPES/machine_probe.py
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
E, I, X, Y, Z, G = range(6)


def main():
    t_start = time.time()
    cfg = mw.Cfg(H=24, W=32, A=2)
    P = pw.params(cfg)
    st = mw.blank_state(cfg)
    st["agent_pos"][:] = [(1, 1), (22, 1)]
    st["agent_dir"][:] = [1, 1]
    st["agent_carry"][0, E] = 40
    st["agent_carry"][0, G] = 20
    st["agent_carry"][0, X] = 4
    st["agent_carry"][1, E] = 10
    st["agent_carry"][1, X] = 20
    st["agent_carry"][1, Y] = 20
    w = td.World(cfg, P, st)
    w.run({0: td.wait(5)})
    res = {}

    wire = [(5, 3 + k) for k in range(7)]
    C1, C2 = (5, 10), (5, 11)
    pile = [(14, 20), (14, 21), (15, 20), (15, 21)]

    # E3: agent 0 builds the wire
    w.run({0: td.build(w, 0, [(c, pw.WIRE) for c in wire], pw.chain(wire))})
    wire_id = int(w.tracker.art[wire[0]])
    res["E3_wire"] = {"id": wire_id, "record": [r for r in w.tracker.records if r["id"] == wire_id],
                      "summary": w.tracker.summary(w.st)[wire_id]}
    # agent 1 builds the chamber, then incorporates it into the wire
    chamber_units = {E: 1, X: 6, Y: 6}
    w.run({1: td.build(w, 1, [(C1, chamber_units), (C2, chamber_units)], [(C1, C2, 2)])})
    chamber_id = int(w.tracker.art[C1])
    w.run({1: td.bond(w, 1, wire[-1], C1, 2)})
    comp_id = int(w.tracker.art[C1])
    res["E4_incorporation"] = {"wire_id": wire_id, "chamber_id": chamber_id, "composite_id": comp_id,
                               "older_id_survives": comp_id == min(wire_id, chamber_id),
                               "merge_records": [r for r in w.tracker.records if r["kind"] == "merge"],
                               "composite": w.tracker.summary(w.st)[comp_id]}
    # control pile + pushes
    pile_cells = [(c, {G: 2}) for c in pile]
    pile_bonds = [(pile[0], pile[1], 1), (pile[2], pile[3], 1), (pile[0], pile[2], 1), (pile[1], pile[3], 1)]
    w.run({0: td.build(w, 0, pile_cells, pile_bonds)})
    pile_id = int(w.tracker.art[pile[0]])
    pushes = {}

    def push_from(stand, d):
        """Stand exactly on `stand`, face d, PUSH (the other neighbours of the target are excluded)."""
        tgt = (stand[0] + mw.DIRS[d][0], stand[1] + mw.DIRS[d][1])
        avoid = tuple((tgt[0] + dy, tgt[1] + dx) for dy, dx in mw.DIRS if (tgt[0] + dy, tgt[1] + dx) != stand)

        def g():
            yield from td.goto_face(w, 0, tgt, avoid=avoid)
            assert tuple(int(v) for v in w.st["agent_pos"][0]) == stand
            yield w.cfg.a_push
        return g()
    e_before = int(w.st["agent_energy"][0])
    w.run({0: push_from((14, 19), 1)})                       # push the 2x2 pile east by one cell
    pushes["pile_east"] = {"ok": w.log[-1][1][0], "pile_now_at": [list(map(int, c)) for c in np.argwhere(
        w.st["cell_matter"][:, :, G] > 0)], "id_after": int(w.tracker.art[14, 21]), "id_before": pile_id,
        "work_energy": e_before - int(w.st["agent_energy"][0])}
    # obstacle: a loose X unit right of the pile, then push again (must fail: collision)
    w.run({0: td.place(w, 0, (14, 23), {X: 1})})
    w.run({0: push_from((14, 20), 1)})
    pushes["pile_into_obstacle"] = {"ok": w.log[-1][1][0]}
    # the composite machine has 9 cells > push_max_cells = 8: pushing its pad must fail
    w.run({0: push_from((5, 2), 1)})
    pushes["machine_too_large"] = {"ok": w.log[-1][1][0], "machine_cells": 9, "push_max_cells": cfg.push_max_cells}
    res["push"] = pushes
    gy, gx = np.argwhere(w.st["cell_matter"][:, :, G] > 0)[0]
    pile_id = int(w.tracker.art[gy, gx])
    assert pile_id > 0

    # positions for the experiment: agent 0 faces the pad from the west, agent 1 faces C2 from the north
    w.run({0: td.goto_face(w, 0, wire[0], avoid=((4, 3), (6, 3))), 1: td.goto_face(w, 1, C2, avoid=((6, 11), (5, 12)))})
    S0 = w.fork()
    res["invariant_failures_construction"] = len(w.inv_fail)
    res["construction_ticks"] = int(w.st["tick"])

    # open-loop action sequence: activate every 4 ticks for 40 ticks, then agent 1 grasps Z 10 times
    N = 70
    seq = []
    for k in range(N):
        a0 = cfg.a_activate if (k < 40 and k % 4 == 0) else 0
        a1 = cfg.a_grasp(Z) if 45 <= k < 55 else 0
        seq.append([a0, a1])
    # factual run with the tracker (shows users/activation attribution)
    fw = S0.fork()
    rx_f = 0
    for acts in seq:
        rx_f += int(fw.tick(acts)["rx_cell_count"][0])
    res["factual"] = {"reactions_r0": rx_f,
                      "Z_in_chamber": int(fw.st["cell_matter"][C1][Z] + fw.st["cell_matter"][C2][Z]),
                      "agent1_carry_Z": int(fw.st["agent_carry"][1][Z]),
                      "X_left": int(fw.st["cell_matter"][C1][X] + fw.st["cell_matter"][C2][X]),
                      "composite_users": w.tracker.summary(w.st)[comp_id]["users"],
                      "composite_users_after_run": fw.tracker.summary(fw.st)[comp_id]["users"],
                      "invariant_failures": len(fw.inv_fail)}
    # a no-agent control: same S0, nobody acts: the chamber stays idle (activation 100 > ambient heat)
    idle = S0.fork()
    for _ in range(N):
        idle.tick([0, 0])
    res["idle_control"] = {"Z_in_chamber": int(idle.st["cell_matter"][C1][Z] + idle.st["cell_matter"][C2][Z]),
                           "max_heat_chamber": int(max(idle.st["cell_heat"][C1], idle.st["cell_heat"][C2]))}

    # removal probes (contract 6.4)
    tr = S0.tracker
    F_comp = tr.art == comp_id
    F_wire = (tr.part == wire_id) & F_comp
    F_chamber = (tr.part == chamber_id) & F_comp
    F_pile = tr.art == pile_id
    F_null = np.zeros_like(F_comp)
    probes = {}
    for name, F, mode in (("composite_unbond", F_comp, "unbond"), ("wire_part_unbond", F_wire, "unbond"),
                          ("chamber_part_unbond", F_chamber, "unbond"), ("inert_pile_unbond", F_pile, "unbond"),
                          ("null_removal", F_null, "unbond"), ("composite_excise", F_comp, "excise"),
                          ("inert_pile_excise", F_pile, "excise")):
        probes[name] = mw.probe(cfg, P, S0.st, F, seq, mode)
    res["probes"] = probes
    res["E5_pass"] = (probes["composite_unbond"]["functional"] and not probes["inert_pile_unbond"]["functional"]
                      and not probes["null_removal"]["functional"])
    res["dependency"] = {"composite_parts": tr.summary(S0.st)[comp_id]["parts"],
                         "wire_part_functional_in_composite": probes["wire_part_unbond"]["functional"],
                         "chamber_part_functional_in_composite": probes["chamber_part_unbond"]["functional"],
                         "dependency_depth": 1 if (probes["wire_part_unbond"]["functional"]
                                                   and probes["chamber_part_unbond"]["functional"]) else 0}
    res["tracker_records"] = tr.records
    res["wall_s"] = round(time.time() - t_start, 1)
    print(json.dumps(res, indent=1, default=str))
    with open(os.path.join(HERE, "machine_results.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
