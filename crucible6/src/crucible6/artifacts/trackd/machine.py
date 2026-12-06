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
SIM_SOURCES_V2 = SIM_SOURCES + ("config.py", "schema.py")      # E5/v2: the lead's schema now carries M2Config


def simulator_hashes(sources=SIM_SOURCES) -> dict:
    root = Path(__file__).resolve().parents[2]
    out = {}
    for rel in sources:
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
                         harvest: tuple = (45, 55), max_ticks: int = 6000, idle_must_be_zero: bool = True,
                         procedure: str = "E5/v1") -> dict:
    """``procedure="E5/v1"``: the registered v1 procedure (unchanged). ``"E5/v2"``: additionally builds the matched
    inert placebo strip FIRST (agent 0, before any other construction) and runs the E5/v2 probes (``res["E5v2"]``;
    docs/status/F.json section "E5/v2")."""
    if procedure not in ("E5/v1", "E5/v2", "E5/v3", "E5/v4"):
        raise ValueError(procedure)
    v2 = procedure == "E5/v2"
    v4 = procedure == "E5/v4"
    v3 = procedure == "E5/v3" or v4                         # v4 = v3's D6-21 test + heat-safe field + preconditions
    t_start = time.time()
    layout = layout or MachineLayout()
    sp = backend.spec
    s_bonds0 = int(np.asarray(state["cell_bond"]).sum())
    s_marks0 = int((np.asarray(state["cell_mark"]) > 0).sum())
    hashes_before = simulator_hashes()
    w = TrackDWorld(backend, state)
    prefer = [c for v in (supply or {}).values() for c in (v if isinstance(v, list) else [v])]
    sites = layout.wire + layout.chamber + layout.pile + (layout.placebo_strip if v2 else []) + \
        (layout.inert_region if v3 else [])
    s = design.bond_strength
    period = design.period
    res: dict = {"track": TRACK, "backend": backend.describe(), "design": design.to_json(),
                 "layout": layout.to_json(), "horizon": horizon,
                 "setup": {"bonds": s_bonds0, "marks": s_marks0, "artifacts": len(w.ts.live_ids())},
                 "idle_must_be_zero": idle_must_be_zero, "procedure": procedure}
    if v2 or v3:
        hashes_before_v2 = simulator_hashes(SIM_SOURCES_V2)
    if v3:                                                  # matched-placebo field FIRST (D6-21): two bonded inert
        if design.inert_units is None:                      # rows south of the machine, same bond strength
            raise ValueError("E5/v3+ needs an inert bondable material (no design.inert_units)")
        zone = heat_zone(layout) if v4 else ()              # E5/v4: never stand/walk on the machine row or next to
        if v4:                                              # the chamber sites (action heat stays off the machine)
            w.watch_cells = list(layout.chamber)
            heat0 = [int(w.state["cell_heat"][c]) for c in layout.chamber]
        region_ids = []
        for row_cells in layout.inert_region_rows:          # near row first, standing on the far row beyond it
            w.run({0: build(w, 0, [(c, design.inert_units) for c in row_cells], chain(row_cells, s),
                            protected=sites, prefer=prefer, zone=zone)}, max_ticks)
            region_ids.append(w.art_at(row_cells[0]))
        w.run({0: stand_face(w, 0, layout.pad_stand, 1, walk_avoid=zone)}, max_ticks)   # park off every build site
        if v4:
            field_heat_max = max([h for _, h in w.watch_log] + [max(heat0)])
            t_field_end = int(w.state["tick"])
    if v2:
        strip = layout.placebo_strip
        strip_id = None
        if design.inert_units is not None:              # matched inert placebo: bonded strip, same cell count and
            w.run({0: build(w, 0, [(c, design.inert_units) for c in strip], chain(strip, s), protected=sites,
                            prefer=prefer)}, max_ticks)  # the composite's bond strength, adjacent to the machine
            strip_id = w.art_at(strip[0])
            w.run({0: stand_face(w, 0, layout.pad_stand, 1)}, max_ticks)   # park off every build site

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
    if v2:
        e5v2_chamber = _e5v2_chamber_alone(backend, S_E3, F_ch, layout, strip_id, seq_e3, horizon)
    if v3:
        e5v3_chamber = _e5v3_test(backend, S_E3, F_ch, layout, region_ids, seq_e3, horizon, design,
                                  [_mask([layout.chamber[1]], F_ch)], modes=("excise",), diag_modes=("unbond",))
    if v4:
        reac_E3 = _reactants_held(S_E3.state, layout, design, backend.params)
        fill_heat_max = max(h for t, h in w.watch_log if t > t_field_end) if any(
            t > t_field_end for t, _ in w.watch_log) else None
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
    if v3:
        comp = _e5v3_test(backend, S0, F_comp, layout, region_ids, seq, horizon, design, [F_wire],
                          modes=("excise", "unbond"), diag_modes=("relocate",))
        loose = pr.loose_matter_placebo(S0.state, F_comp)
        key = "E5v4" if v4 else "E5v3"
        res[key] = {"procedure": procedure, "K": E5V3_K, "margin": E5V3_MARGIN, "d_max": E5V3_DMAX,
                       "outcome": "target_reactions", "target_reaction": int(design.reaction),
                       "region": {"rows": layout.inert_region_rows, "artifact_ids": [int(i) for i in region_ids],
                                  "live": [bool((S0.ts.art == i).any()) for i in region_ids],
                                  "builders": [dict(S0.ts.info[i].builders) if i in S0.ts.info else {}
                                               for i in region_ids]},
                       "composite": comp, "chamber_alone": e5v3_chamber,
                       "idle_control": {"target_reactions": idle_rx, "invariant_failures": len(idle.inv_failures)},
                       "factual_invariant_failures": len(fw.inv_failures),
                       "reported": {"null_excise": pr.compact(pr.run_branches(
                           backend, S0.state, np.zeros_like(F_comp), "excise", horizon, seq)),
                           "loose_matter_excise": {"n": int(loose.sum()), **pr.compact(pr.run_branches(
                               backend, S0.state, loose, "excise", horizon, seq))}}}
        if v4:
            act = gated_activation(backend.params, int(design.reaction))
            res[key]["preconditions"] = {
                "min_effect": E5V4_MIN_EFFECT, "gated_activation": act,
                "chamber_reactants_E3": reac_E3, "chamber_reactants_S0": _reactants_held(S0.state, layout, design,
                                                                                      backend.params),
                "factual_target_E3": int(e5v3_chamber["excise"]["test"]["totals"][0]),
                "factual_target_S0": int(comp["excise"]["test"]["totals"][0]),
                "chamber_site_heat_at_setup": heat0, "field_heat_max": int(field_heat_max),
                "fill_heat_max": fill_heat_max,
                "construction_heat_max_until_S0": int(max(h for _, h in w.watch_log)) if w.watch_log else None,
                "zone_cells": [list(c) for c in sorted(zone)]}
    if v2:
        res["E5v2"] = _e5v2_composite(backend, S0, F_comp, F_wire, layout, strip_id, design, seq, horizon)
        res["E5v2"]["chamber_alone"] = e5v2_chamber
        res["E5v2"]["idle_control"] = {"target_reactions": idle_rx, "invariant_failures": len(idle.inv_failures)}
        res["E5v2"]["factual_invariant_failures"] = len(fw.inv_failures)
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
    if v2 or v3:
        res["simulator_hashes_v2"] = {"before": hashes_before_v2, "after": simulator_hashes(SIM_SOURCES_V2)}
    res["wall_s"] = round(time.time() - t_start, 1)
    res["checks"] = evaluate_criteria(res)
    return res


# ====================================================================== E5/v4 (docs/status/F.json "E5/v4")
E5V4_MIN_EFFECT = 4    # registered minimum effect: the factual branch must fire >= 4 target reactions per test


def heat_zone(layout) -> set:
    """Cells the field-building agent never stands on or walks through: the machine row (wire + chamber sites) and
    every cell within Chebyshev distance 1 of a chamber site (action costs dissipate as heat at the agent's cell)."""
    z = {tuple(c) for c in layout.wire + layout.chamber}
    for cy, cx in layout.chamber:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                z.add((cy + dy, cx + dx))
    return z


def gated_activation(params, r: int) -> int:
    """the target reaction's ambient activation (plus the stored G1 offset rx_act_offset when present)."""
    a = int(np.asarray(params["rx_activation"])[r])
    if "rx_act_offset" in params:
        a += int(np.asarray(params["rx_act_offset"])[r])
    return a


def _reactants_held(state, layout, design, params) -> dict:
    """units of the target reaction's reactants (and catalyst) held by the chamber cells vs the design's full load."""
    r = int(design.reaction)
    keys = {int(k) for k in np.flatnonzero(np.asarray(params["rx_reactants"])[r])}
    cat = int(np.asarray(params["rx_catalyst"])[r])
    if cat >= 0:
        keys.add(cat)
    out = {}
    for k in sorted(keys):
        out[str(k)] = {"held": int(sum(int(state["cell_matter"][c][k]) for c in layout.chamber)),
                       "design": int(design.chamber_units.get(k, 0)) * len(layout.chamber)}
    return out


# ====================================================================== E5/v3 (docs/status/F.json "E5/v3"; D6-21)
E5V3_K = 10            # matched placebo removals per test (D6-21: K >= 8)
E5V3_MARGIN = 2        # preregistered margin in target-reaction firings (justification: F.json "E5/v3")
E5V3_DMAX = 2          # placebo cells within Chebyshev distance 2 of the tested artifact


def _e5v3_test(backend, W, F, layout, region_ids, seq, horizon, design, pcs, modes, diag_modes) -> dict:
    """One D6-21 test of footprint F at checkpoint world W: K matched placebo windows from the inert field, the
    placebo-distribution verdict per mode (gating modes), per-tick diagnostics of the test in ``diag_modes``."""
    region = np.isin(W.ts.art, np.asarray([i for i in region_ids if i], np.int64))
    placebos = pr.matched_placebo_windows(W.state, F, region, E5V3_K, E5V3_DMAX)
    out = {"cells": _cells(F), "n": int(F.sum()), "internal_bonds": pr._internal_bonds(W.state, F),
           "placebo_cells": [_cells(P) for P in placebos], "positive_control_cells": [_cells(P) for P in pcs]}
    for mode in modes:
        out[mode] = pr.placebo_distribution_test(backend, W.state, F, placebos, seq, horizon, mode=mode,
                                                 outcome="target_reactions", reaction=int(design.reaction),
                                                 species=int(design.product), margin=E5V3_MARGIN,
                                                 positive_controls=pcs if mode == "excise" else None)
    out["diagnostics"] = {m: pr.compact(pr.run_branches(backend, W.state, F, m, horizon, seq)) for m in diag_modes}
    return out


# ====================================================================== E5/v2 probes (docs/status/F.json "E5/v2")
def _cells(F) -> list:
    return [[int(y), int(x)] for y, x in zip(*np.nonzero(F))]


def _mask(cells, like) -> np.ndarray:
    M = np.zeros_like(like, dtype=bool)
    for c in cells:
        M[tuple(c)] = True
    return M


def _placebo_mask(w, layout, strip_id, F_test, n_cells):
    """Matched inert placebo footprint: the strip cells 4-adjacent below the test footprint (bonded inert strip), or,
    without an inert bondable material, ``n_cells`` loose cells that cannot react, nearest the footprint."""
    if strip_id is not None:
        cols = sorted({int(x) for _, x in zip(*np.nonzero(F_test))})
        M = np.zeros_like(F_test, dtype=bool)
        for c in layout.placebo_strip:
            if c[1] in cols:
                M[c] = True
        return M, "inert_bonded_strip"
    return pr.inert_loose_placebo(w.be, w.state, F_test, n_cells), "inert_loose_matter"


def _e5v2_chamber_alone(backend, S_E3, F_ch, layout, strip_id, seq, horizon) -> dict:
    P_ch, kind = _placebo_mask(S_E3, layout, strip_id, F_ch, int(F_ch.sum()))
    pc = _mask([layout.chamber[1]], F_ch)                   # positive control: excise C2 (inside the footprint)
    run = lambda F, mode: pr.compact(pr.run_branches(backend, S_E3.state, F, mode, horizon, seq))  # noqa: E731
    return {"cells": _cells(F_ch), "n": int(F_ch.sum()), "placebo_kind": kind, "placebo_cells": _cells(P_ch),
            "placebo_n": int(P_ch.sum()), "positive_control_cells": _cells(pc),
            "excise": run(F_ch, "excise"), "placebo_excise": run(P_ch, "excise"),
            "positive_control_excise": run(pc, "excise"),
            "reported": {"unbond": run(F_ch, "unbond"), "placebo_unbond": run(P_ch, "unbond"),
                         "null": run(np.zeros_like(F_ch), "excise")}}


def _e5v2_composite(backend, S0, F_comp, F_wire, layout, strip_id, design, seq, horizon) -> dict:
    P, kind = _placebo_mask(S0, layout, strip_id, F_comp, int(F_comp.sum()))
    run = lambda F, mode: pr.compact(pr.run_branches(backend, S0.state, F, mode, horizon, seq))  # noqa: E731
    ts = S0.ts
    strip_info = None
    if strip_id is not None:
        Fs = ts.art == strip_id
        strip_info = {"artifact_id": int(strip_id), "artifact_cells": _cells(Fs), "live": bool(Fs.any()),
                      **{k: v for k, v in S0.tracker.summary(ts, S0.state).get(strip_id, {}).items()
                         if k in ("size", "bond_units", "composition", "builders")}}
    loose = pr.loose_matter_placebo(S0.state, F_comp)
    return {"procedure": "E5/v2", "target_reaction": int(design.reaction),
            "composite": {"cells": _cells(F_comp), "n": int(F_comp.sum()),
                          "bond_units": int(np.asarray(S0.state["cell_bond"])[F_comp].sum())},
            "placebo": {"kind": kind, "cells": _cells(P), "n": int(P.sum()), "strip": strip_info},
            "positive_control": {"cells": _cells(F_wire), "n": int(F_wire.sum()), "what": "wire part of the composite"},
            "excise": run(F_comp, "excise"), "unbond": run(F_comp, "unbond"),
            "placebo_excise": run(P, "excise"), "placebo_unbond": run(P, "unbond"),
            "positive_control_excise": run(F_wire, "excise"),
            "reported": {"null_excise": run(np.zeros_like(F_comp), "excise"),
                         "null_unbond": run(np.zeros_like(F_comp), "unbond"),
                         "loose_matter_unbond": {"n": int(loose.sum()), **run(loose, "unbond")},
                         "loose_matter_excise": {"n": int(loose.sum()), **run(loose, "excise")},
                         "relocate": run(F_comp, "relocate")}}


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
