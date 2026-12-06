"""Track D construction scenario for acceptance E3 / E4 / E5 (INTERFACE_CONTRACTS_v2 8; MASTER_SPEC 19).

TRACK D: scripted controllers with privileged knowledge. The result shows that the world PERMITS construction of
functional artifacts from elementary interactions; it is never evidence that a learner invents anything.

Timeline (two agents, elementary action ids only, no state edit after setup):
  E3   agent 1 gathers loose matter and builds a 2-cell reaction chamber (bonded). Checkpoint S_E3: the chamber
       alone is probed (agent 1 ACTIVATEs its first cell periodically; open loop; unbond) with null and placebo
       controls. Agent 0 builds a 7-cell excitable wire from loose matter (probed alone, reported).
  E4   agent 1 ATTACHes the wire's end to the chamber: the tracker records a merge (the older id survives, the
       other is absorbed) -- one artifact incorporated into a more complex one, with no simulator change (the
       simulator source hashes are recorded before and after).
  ctl  agent 0 builds an inert bonded 2x2 pile (the matched inert placebo), PUSHes it (id kept through the origin
       map), then two pushes that must fail (collision; component larger than push_max_cells).
  E5   checkpoint S0: open-loop sequence (agent 0 ACTIVATEs the wire pad every `period` ticks, agent 1 later
       GRASPs the product from the chamber). Removal probes (unbond; excise reported): composite, wire part,
       chamber part, inert pile, loose-matter placebo, null removal; and an idle control (no activation).
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from .. import lineage as lin
from .. import probe as pr
from ..tracker import footprint
from .design import MachineDesign, MachineLayout
from .driver import TRACK, TrackDWorld
from .primitives import (activate_schedule, bond_cells, build, chain, goto_face, place_cells, push_from,
                         stand_face, wait)

SIM_SOURCES = ("ref/step.py", "ref/step2.py", "ref/conditions.py", "ref/invariants.py", "gen/schema2.py",
               "gen/handmade.py")


def simulator_hashes() -> dict:
    root = Path(__file__).resolve().parents[2]
    out = {}
    for rel in SIM_SOURCES:
        p = root / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    return out


def _structural(records, ids=None):
    keep = ("tick", "kind", "id", "parents", "absorbed", "agents", "size", "bond_units", "composition",
            "shape_hash")
    return [{k: r.get(k) for k in keep} for r in records
            if r["kind"] in ("create", "merge", "split", "dissolve", "acquire")
            and (ids is None or r["id"] in ids or set(r.get("absorbed", [])) & set(ids))]


def _count_actions(w, spec) -> dict:
    out = {}
    for acts, oks in zip(w.actions_log, w.ok_log):
        for a, ok in zip(acts, oks):
            kind = spec.decode(a)[0]
            d = out.setdefault(kind, [0, 0])
            d[0] += 1
            d[1] += int(ok)
    return {k: {"issued": v[0], "ok": v[1]} for k, v in sorted(out.items())}


def run_machine_scenario(backend, state, design: MachineDesign, layout: MachineLayout | None = None,
                         supply: dict | None = None, horizon: int = 64, n_act: int = 10,
                         harvest: tuple = (45, 55), max_ticks: int = 6000, idle_must_be_zero: bool = True) -> dict:
    t_start = time.time()
    layout = layout or MachineLayout()
    sp = backend.spec
    s_bonds0 = int(np.asarray(state["cell_bond"]).sum())
    s_marks0 = int((np.asarray(state["cell_mark"]) > 0).sum())
    hashes_before = simulator_hashes()
    w = TrackDWorld(backend, state)
    prefer = [c for v in (supply or {}).values() for c in (v if isinstance(v, list) else [v])]
    sites = layout.wire + layout.chamber + layout.pile
    s = design.bond_strength
    period = design.period
    res: dict = {"track": TRACK, "backend": backend.describe(), "design": design.to_json(),
                 "layout": layout.to_json(), "horizon": horizon,
                 "setup": {"bonds": s_bonds0, "marks": s_marks0, "artifacts": len(w.ts.live_ids())},
                 "idle_must_be_zero": idle_must_be_zero}

    # ------------------------------------------------------------------ E3: chamber from loose matter (agent 1)
    C1, C2 = layout.chamber
    chamber_cells = [(C1, design.chamber_units), (C2, design.chamber_units)]
    w.run({1: build(w, 1, chamber_cells, [(C1, C2, s)], protected=sites, prefer=prefer)}, max_ticks)
    chamber_id = w.art_at(C1)
    w.run({1: stand_face(w, 1, layout.chamber_stand, 2)}, max_ticks)
    S_E3 = w.fork()
    seq_e3 = np.zeros((horizon, sp.A), np.int32)
    seq_e3[:, 1] = list(activate_schedule(sp, horizon, period, n_act))
    F_ch = footprint(w.ts, chamber_id)
    e3_probe = pr.probe_with_controls(backend, S_E3.state, F_ch, seq_e3, horizon, "unbond")
    res["E3"] = {"chamber_id": chamber_id, "tick_built": int(S_E3.state["tick"]),
                 "create_record": next((r for r in _structural(w.records, [chamber_id]) if r["kind"] == "create"),
                                       None),
                 "builders": dict(w.ts.info[chamber_id].builders) if chamber_id else {},
                 "probe_chamber_alone": pr.compact(e3_probe)}

    # agent 0 builds the wire from loose matter
    wire_cells = [(c, design.wire_units) for c in layout.wire]
    w.run({0: build(w, 0, wire_cells, chain(layout.wire, s), protected=sites, prefer=prefer)}, max_ticks)
    wire_id = w.art_at(layout.wire[0])
    w.run({0: stand_face(w, 0, layout.pad_stand, 1)}, max_ticks)
    S_wire = w.fork()
    seq_w = np.zeros((horizon, sp.A), np.int32)
    seq_w[:, 0] = list(activate_schedule(sp, horizon, period, n_act))
    wire_probe = pr.run_branches(backend, S_wire.state, footprint(w.ts, wire_id), "unbond", horizon, seq_w)
    res["E3"].update({"wire_id": wire_id, "wire_create_record": next(
        (r for r in _structural(w.records, [wire_id]) if r["kind"] == "create"), None),
        "wire_builders": dict(w.ts.info[wire_id].builders) if wire_id else {},
        "probe_wire_alone": pr.compact(wire_probe)})

    # ------------------------------------------------------------------ E4: incorporation (agent 1)
    n_rec = len(w.records)
    w.run({1: bond_cells(w, 1, layout.wire[-1], C1, s)}, max_ticks)
    comp_id = w.art_at(C1)
    merges = [r for r in w.records[n_rec:] if r["kind"] == "merge"]
    res["E4"] = {"composite_id": comp_id, "merge_records": _structural(merges),
                 "older_id_survives": comp_id == min(chamber_id, wire_id) and comp_id == w.art_at(layout.wire[0]),
                 "absorbed": sorted(set(sum((m["absorbed"] for m in merges), []))),
                 "incorporating_agents": sorted(set(int(a) for m in merges for a in m["agents"])),
                 "composite_parts": sorted(int(v) for v in np.unique(w.ts.part[w.ts.art == comp_id]) if v > 0)}

    # ------------------------------------------------------------------ inert placebo pile + PUSH (agent 0)
    pile_id_now = None
    if design.inert_units is not None:
        pile = layout.pile
        pile_bonds = [(pile[0], pile[1], 1), (pile[2], pile[3], 1), (pile[0], pile[2], 1), (pile[1], pile[3], 1)]
        w.run({0: build(w, 0, [(c, design.inert_units) for c in pile], pile_bonds, protected=sites,
                        prefer=prefer)}, max_ticks)
        pile_id = w.art_at(pile[0])
        pushes = {}
        e_before = int(w.state["agent_energy"][0])
        w.run({0: push_from(w, 0, (pile[0][0], pile[0][1] - 1), 1, walk_avoid=set(pile))}, max_ticks)
        pushes["pile_east"] = {"ok": w.ok_log[-1][0], "id_before": pile_id,
                               "id_after": w.art_at((pile[0][0], pile[0][1] + 1)),
                               "push_mass": int(np.asarray(w.last_events["push_mass"])[0]),
                               "energy_spent": e_before - int(w.state["agent_energy"][0])}
        moved = [(c[0], c[1] + 1) for c in pile] if pushes["pile_east"]["ok"] else list(pile)
        obstacle = (moved[1][0], moved[1][1] + 1)
        k_obs = next(iter(design.inert_units))
        w.run({0: place_cells(w, 0, [(obstacle, {k_obs: 1})], protected=set(sites) | set(moved), prefer=prefer)},
              max_ticks)
        w.run({0: push_from(w, 0, (moved[0][0], moved[0][1] - 1), 1, walk_avoid=set(moved))}, max_ticks)
        pushes["pile_into_obstacle"] = {"ok": w.ok_log[-1][0]}
        pile_id_now = w.art_at(moved[0])
    else:
        pushes = {"skipped": "no inert bondable material in this world"}
    n_comp = int((w.ts.art == comp_id).sum())
    w.run({0: push_from(w, 0, layout.pad_stand, 1)}, max_ticks)
    pushes["composite_too_large"] = {"ok": w.ok_log[-1][0], "composite_cells": n_comp,
                                     "push_max_cells": int(sp.push_max_cells)}
    res["push"] = pushes

    # ------------------------------------------------------------------ E5: positions, checkpoint S0, probes
    w.run({0: stand_face(w, 0, layout.pad_stand, 1), 1: stand_face(w, 1, layout.harvest_stand, 2)}, max_ticks)
    S0 = w.fork()
    seq = np.zeros((horizon, sp.A), np.int32)
    seq[:, 0] = list(activate_schedule(sp, horizon, period, n_act))
    for k in range(*harvest):
        if k < horizon:
            seq[k, 1] = sp.a_grasp(design.product)
    ts0 = S0.ts
    F_comp = footprint(ts0, comp_id)
    F_wire = footprint(ts0, comp_id, part=wire_id)
    F_chamber = footprint(ts0, comp_id, part=chamber_id, exact_part=True)
    F_pile = footprint(ts0, pile_id_now) if pile_id_now else None
    main = pr.probe_with_controls(backend, S0.state, F_comp, seq, horizon, "unbond", placebo=F_pile,
                                  placebo_kind="inert_artifact" if F_pile is not None else "loose_matter")
    probes = {
        "composite_unbond": pr.compact(main),
        "composite_excise": pr.compact(pr.run_branches(backend, S0.state, F_comp, "excise", horizon, seq)),
        "composite_relocate": pr.compact(pr.run_branches(backend, S0.state, F_comp, "relocate", horizon, seq)),
        "wire_part_unbond": pr.compact(pr.run_branches(backend, S0.state, F_wire, "unbond", horizon, seq)),
        "chamber_part_unbond": pr.compact(pr.run_branches(backend, S0.state, F_chamber, "unbond", horizon, seq)),
        "inert_pile_excise": (pr.compact(pr.run_branches(backend, S0.state, F_pile, "excise", horizon, seq))
                              if F_pile is not None else None),
        "loose_matter_placebo_unbond": pr.compact(pr.run_branches(
            backend, S0.state, pr.loose_matter_placebo(S0.state, F_comp), "unbond", horizon, seq)),
        "loose_matter_placebo_excise": pr.compact(pr.run_branches(
            backend, S0.state, pr.loose_matter_placebo(S0.state, F_comp), "excise", horizon, seq)),
    }
    # factual run with tracking (users of the composite) and the idle control
    fw = S0.fork()
    for k in range(horizon):
        fw.tick(seq[k])
    idle = S0.fork()
    idle_rx = 0
    for k in range(horizon):
        idle_rx += int(np.asarray(idle.tick(np.zeros(sp.A, np.int32))["rx_cell_count"])[design.reaction])
    deps = lin.evaluate_dependencies(backend, S0.state, ts0, seq, horizon)
    all_records = fw.records
    res["E5"] = {
        "checkpoint_tick": int(S0.state["tick"]), "verdict": main["verdict"], "probes": probes,
        "main_probe_sink": main["test"]["probe_sink"],
        "factual": {"reactions": main["test"]["effects"]["reactions_factual"],
                    "product_in_chamber": int(sum(int(fw.state["cell_matter"][c][design.product])
                                                  for c in layout.chamber)),
                    "agent1_carry_product": int(fw.state["agent_carry"][1][design.product]),
                    "composite_users": dict(fw.ts.info[comp_id].users),
                    "invariant_failures": len(fw.inv_failures)},
        "idle_control": {"reactions": idle_rx, "invariant_failures": len(idle.inv_failures)},
        "dependency": {"edges": deps["edges"], "functional": {f"{a}->{b}": v for (a, b), v in
                                                               deps["functional"].items()},
                       "depth": deps["depth"], "reports": deps["reports"]},
    }
    res["lineage"] = {
        "structural_records": _structural(all_records),
        "summary_at_S0": {str(k): v for k, v in S0.tracker.summary(ts0, S0.state).items()},
        "reuse": lin.reuse_summary(all_records),
    }
    res["construction"] = {"ticks": int(S0.state["tick"]) - int(state["tick"]), "actions": _count_actions(w, sp),
                           "invariant_failures": w.inv_failures[:5], "n_invariant_failures": len(w.inv_failures),
                           "state_edits_after_setup": len(w.state_edits)}
    res["simulator_hashes"] = {"before": hashes_before, "after": simulator_hashes()}
    res["wall_s"] = round(time.time() - t_start, 1)
    res["checks"] = evaluate_criteria(res)
    return res


def evaluate_criteria(res: dict) -> dict:
    """The proposed E3/E4/E5 numeric criteria (docs/status/F.json "proposed_criteria"), evaluated on one run."""
    e3, e4, e5 = res["E3"], res["E4"], res["E5"]
    p3 = e3["probe_chamber_alone"]
    c = {}
    c["E3.setup_has_no_artifact"] = res["setup"]["bonds"] == 0 and res["setup"]["marks"] == 0 and \
        res["setup"]["artifacts"] == 0
    c["E3.actions_only"] = res["construction"]["state_edits_after_setup"] == 0
    c["E3.create_with_builder"] = bool(e3["create_record"]) and bool(e3["builders"]) and \
        bool(e3["wire_create_record"]) and bool(e3["wire_builders"])
    c["E3.chamber_functional"] = p3["verdict"] == "functional"
    c["E3.invariants_exact"] = res["construction"]["n_invariant_failures"] == 0 and \
        all(v for v in p3["test"]["invariants"].values())
    c["E4.one_merge_older_id"] = len(e4["merge_records"]) == 1 and bool(e4["older_id_survives"]) and \
        len(e4["absorbed"]) == 1
    c["E4.parts_recorded"] = sorted(e4["composite_parts"]) == sorted({e3["chamber_id"], e3["wire_id"]})
    c["E4.no_simulator_change"] = res["simulator_hashes"]["before"] == res["simulator_hashes"]["after"]
    c["E4.dependency_functional_depth1"] = max(e5["dependency"]["depth"].values() or [0]) >= 1
    main = e5["probes"]["composite_unbond"]
    c["E5.composite_functional"] = main["verdict"] == "functional" and \
        main["test"]["first_divergence"]["O2"] is not None
    r = int(res["design"]["reaction"])
    rx = main["test"]["reactions_per_rx"]                  # target reaction only (worlds may run other chemistry)
    c["E5.effect_size"] = (rx[0][r] - rx[1][r]) >= 4
    c["E5.null_zero"] = all(v is None for v in main["null"]["first_divergence"].values())
    c["E5.inert_placebo_zero"] = (not main["placebo"]["functional"]) if main["placebo"]["kind"] == \
        "inert_artifact" else None
    c["E5.loose_placebo_zero"] = not e5["probes"]["loose_matter_placebo_unbond"]["functional"]
    c["E5.idle_control_zero"] = e5["idle_control"]["reactions"] == 0 if res.get("idle_must_be_zero", True) else \
        e5["idle_control"]["reactions"] <= rx[0][r] - 4
    c["E5.invariants_exact"] = all(all(v for v in p.get("invariants", p.get("test", {}).get("invariants", {})).values())
                                   for p in [main["test"], main["null"], main["placebo"]]) and \
        e5["factual"]["invariant_failures"] == 0
    c["all"] = all(v for v in c.values() if v is not None)
    return c
