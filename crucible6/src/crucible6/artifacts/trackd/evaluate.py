"""E5/v2 evaluator (docs/status/F.json section "E5/v2"): procedure ASSERTIONS that invalidate a run, gating CRITERIA,
and the pass rule. It reads only the procedure's raw per-variant result (``res`` from run_machine_scenario with
procedure="E5/v2"), so it can be re-run from archived output.

    a = assertions(res)            # {name: bool}; any False -> the run is INVALID (never a pass)
    c = criteria(res)              # {E5v2.k: bool}
    v = verdict({variant: res})    # PASS / FAIL / INVALID with per-criterion counts
"""
from __future__ import annotations

NONE = None
RULE_MIN = 6
FUNC_OBS = ("O1", "O2", "O3")


class ProcedureInvalid(AssertionError):
    pass


def _diverges(rep) -> bool:
    return any(rep["first_divergence"][o] is not None for o in FUNC_OBS)


def _target_delta(rep, r) -> int:
    f, c = rep["reactions_per_rx"]
    return int(f[r]) - int(c[r])


def _inv(rep) -> bool:
    return all(bool(v) for k, v in rep.get("invariants", {}).items() if k in ("factual", "counterfactual"))


def _inv3(rep) -> bool:
    """E5/v3: both branches must have been checked and be exact (a missing record fails)."""
    inv = rep.get("invariants", {})
    return all(inv.get(k) is True for k in ("factual", "counterfactual"))


def _adjacent(cells_a, cells_b) -> bool:
    """every cell of a is 4-adjacent to some cell of b."""
    B = {tuple(c) for c in cells_b}
    return all(any((c[0] + dy, c[1] + dx) in B for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))) for c in cells_a)


def assertions(res: dict) -> dict:
    e = res["E5v2"]
    ch = e["chamber_alone"]
    comp, plc, pc = e["composite"], e["placebo"], e["positive_control"]
    a = {}
    a["A1.placebo_size_equals_composite"] = plc["n"] == comp["n"] == len(plc["cells"]) == len(comp["cells"]) and \
        e["placebo_excise"]["footprint_cells"] == comp["n"] == e["excise"]["footprint_cells"] and \
        e["placebo_unbond"]["footprint_cells"] == comp["n"]
    a["A2.placebo_size_equals_chamber"] = ch["placebo_n"] == ch["n"] == len(ch["placebo_cells"]) and \
        ch["placebo_excise"]["footprint_cells"] == ch["n"] == ch["excise"]["footprint_cells"]
    a["A3.placebo_disjoint"] = not ({tuple(c) for c in plc["cells"]} & {tuple(c) for c in comp["cells"]}) and \
        not ({tuple(c) for c in ch["placebo_cells"]} & {tuple(c) for c in ch["cells"]})
    a["A4.placebo_in_activity"] = _adjacent(plc["cells"], comp["cells"]) and _adjacent(ch["placebo_cells"], ch["cells"])
    a["A5.placebo_nontrivial"] = e["placebo_excise"]["probe_sink_energy"] > 0 and \
        e["placebo_unbond"]["probe_sink_energy"] > 0 and ch["placebo_excise"]["probe_sink_energy"] > 0
    if plc["kind"] == "inert_bonded_strip":
        st = plc["strip"] or {}
        a["A6.placebo_is_one_bonded_inert_artifact"] = bool(st.get("live")) and \
            {tuple(c) for c in plc["cells"]} <= {tuple(c) for c in st.get("artifact_cells", [])} and \
            sorted(map(tuple, st.get("artifact_cells", []))) == sorted(map(tuple, plc["cells"]))
    else:
        a["A6.placebo_is_one_bonded_inert_artifact"] = False          # designed worlds must use the bonded strip
    a["A7.positive_control_inside_test"] = 0 < pc["n"] < comp["n"] and \
        {tuple(c) for c in pc["cells"]} <= {tuple(c) for c in comp["cells"]} and \
        0 < len(ch["positive_control_cells"]) < ch["n"] and \
        {tuple(c) for c in ch["positive_control_cells"]} <= {tuple(c) for c in ch["cells"]}
    return a


def criteria(res: dict) -> dict:
    e = res["E5v2"]
    ch = e["chamber_alone"]
    r = int(e["target_reaction"])
    rch = int(res["design"]["reaction"])
    c = {}
    c["E5v2.1"] = _diverges(e["excise"]) and e["excise"]["first_divergence"]["O2"] is not None and \
        _target_delta(e["excise"], r) >= 4
    c["E5v2.2"] = _diverges(e["unbond"]) and _target_delta(e["unbond"], r) >= 4
    c["E5v2.3"] = not _diverges(e["placebo_excise"])
    c["E5v2.4"] = not _diverges(e["placebo_unbond"])
    c["E5v2.5"] = _diverges(e["positive_control_excise"])
    c["E5v2.6"] = _diverges(ch["excise"]) and _target_delta(ch["excise"], rch) >= 4
    c["E5v2.7"] = (not _diverges(ch["placebo_excise"])) and _diverges(ch["positive_control_excise"])
    c["E5v2.8"] = e["idle_control"]["target_reactions"] == 0
    reps = [e[k] for k in ("excise", "unbond", "placebo_excise", "placebo_unbond", "positive_control_excise")] + \
        [ch[k] for k in ("excise", "placebo_excise", "positive_control_excise")] + \
        list(e["reported"].values()) + list(ch["reported"].values())
    c["E5v2.9"] = all(_inv(x) for x in reps) and e["factual_invariant_failures"] == 0 and \
        e["idle_control"]["invariant_failures"] == 0 and res["construction"]["n_invariant_failures"] == 0
    return c


def verdict(results: dict) -> dict:
    """results: {variant: res}. INVALID if any assertion fails in any variant; else PASS iff every criterion holds
    in >= RULE_MIN variants."""
    per_a = {v: assertions(r) for v, r in results.items()}
    per_c = {v: criteria(r) for v, r in results.items()}
    failed = {v: [k for k, ok in a.items() if not ok] for v, a in per_a.items() if not all(a.values())}
    names = sorted(next(iter(per_c.values()))) if per_c else []
    counts = {k: sum(1 for c in per_c.values() if c[k]) for k in names}
    if failed:
        overall = "INVALID"
    else:
        overall = "PASS" if all(counts[k] >= RULE_MIN for k in names) else "FAIL"
    return {"procedure": "E5/v2", "verdict": overall, "rule": f"no assertion fails; every criterion in >= {RULE_MIN} "
            f"of {len(results)} designed variants", "assertion_failures": failed,
            "criteria_counts": {k: f"{counts[k]}/{len(results)}" for k in names},
            "per_variant": {v: {"assertions": per_a[v], "criteria": per_c[v]} for v in results}}


# ====================================================================== E5/v3 (D6-21 placebo-distribution test)
V3_K, V3_MARGIN, V3_DMAX, V3_HORIZON = 10, 2, 2, 64


def _cheb(a, cells) -> int:
    return min(max(abs(a[0] - c[0]), abs(a[1] - c[1])) for c in cells)


def _v3_test_assertions(t: dict, region_cells: set, tag: str, modes) -> dict:
    a = {}
    test = {tuple(c) for c in t["cells"]}
    pl = [{tuple(c) for c in P} for P in t["placebo_cells"]]
    a[f"{tag}.K_exact"] = len(pl) == V3_K and len({frozenset(P) for P in pl}) == V3_K
    a[f"{tag}.placebo_size_equal"] = all(len(P) == len(test) for P in pl) and all(
        p["cells"] == t["n"] for m in modes for p in t[m]["placebos"]) and all(t[m]["test"]["cells"] == t["n"]
                                                                              for m in modes)
    a[f"{tag}.placebo_bonds_matched"] = all(p["internal_bonds"] == t["internal_bonds"] for m in modes
                                            for p in t[m]["placebos"]) and len(t["internal_bonds"]) > 0
    a[f"{tag}.placebo_disjoint"] = all(not (P & test) for P in pl)
    a[f"{tag}.placebo_in_neighbourhood"] = all(_cheb(c, test) <= V3_DMAX for P in pl for c in P)
    a[f"{tag}.placebo_in_inert_field"] = all(P <= region_cells for P in pl)
    a[f"{tag}.placebo_nontrivial"] = all(p["probe_sink_energy"] > 0 for m in modes for p in t[m]["placebos"])
    pcs = [{tuple(c) for c in P} for P in t["positive_control_cells"]]
    a[f"{tag}.positive_controls_inside_test"] = bool(pcs) and all(0 < len(P) < len(test) and P <= test for P in pcs)
    a[f"{tag}.registered_parameters"] = all(t[m]["K"] == V3_K and t[m]["margin"] == V3_MARGIN and
                                            t[m]["horizon"] == V3_HORIZON and t[m]["outcome"] == "target_reactions"
                                            for m in modes)
    return a


def assertions_v3(res: dict) -> dict:
    e = res["E5v3"]
    region = {tuple(c) for row in e["region"]["rows"] for c in row}
    a = {"region.built_by_track_d": all(e["region"]["live"]) and all(bool(b) for b in e["region"]["builders"])
         and len(e["region"]["artifact_ids"]) == 2}
    a.update(_v3_test_assertions(e["composite"], region, "composite", ("excise", "unbond")))
    a.update(_v3_test_assertions(e["chamber_alone"], region, "chamber", ("excise",)))
    return a


def _branch_reps_v3(e) -> list:
    out = []
    for t, modes in ((e["composite"], ("excise", "unbond")), (e["chamber_alone"], ("excise",))):
        for m in modes:
            out += [t[m]["test"]] + t[m]["placebos"] + t[m]["positive_controls"]
        out += list(t["diagnostics"].values())
    out += list(e["reported"].values())
    return out


def criteria_v3(res: dict) -> dict:
    e = res["E5v3"]
    comp, ch = e["composite"], e["chamber_alone"]
    c = {}
    c["E5v3.1"] = bool(comp["excise"]["functional"])
    c["E5v3.2"] = bool(comp["unbond"]["functional"])
    c["E5v3.3"] = bool(comp["excise"]["positive_controls"]) and all(p["exceeds_placebo_bound"]
                                                                    for p in comp["excise"]["positive_controls"])
    c["E5v3.4"] = bool(ch["excise"]["functional"])
    c["E5v3.5"] = bool(ch["excise"]["positive_controls"]) and all(p["exceeds_placebo_bound"]
                                                                  for p in ch["excise"]["positive_controls"])
    c["E5v3.6"] = e["idle_control"]["target_reactions"] == 0
    c["E5v3.7"] = all(_inv3(x) for x in _branch_reps_v3(e)) and e["factual_invariant_failures"] == 0 and \
        e["idle_control"]["invariant_failures"] == 0 and res["construction"]["n_invariant_failures"] == 0
    return c


def verdict_v3(results: dict) -> dict:
    per_a = {v: assertions_v3(r) for v, r in results.items()}
    per_c = {v: criteria_v3(r) for v, r in results.items()}
    failed = {v: [k for k, ok in a.items() if not ok] for v, a in per_a.items() if not all(a.values())}
    names = sorted(next(iter(per_c.values()))) if per_c else []
    counts = {k: sum(1 for c in per_c.values() if c[k]) for k in names}
    overall = "INVALID" if failed else ("PASS" if all(counts[k] >= RULE_MIN for k in names) else "FAIL")
    return {"procedure": "E5/v3", "verdict": overall, "rule": f"no assertion fails; every criterion in >= {RULE_MIN} "
            f"of {len(results)} designed variants", "assertion_failures": failed,
            "criteria_counts": {k: f"{counts[k]}/{len(results)}" for k in names},
            "per_variant": {v: {"assertions": per_a[v], "criteria": per_c[v]} for v in results}}


# ====================================================================== E5/v4 (D6-21 test + preconditions)
V4_MIN_EFFECT = 4


def preconditions_v4(e: dict) -> dict:
    """E5/v4 PRECONDITIONS (run INVALID if any fails): functional capacity present at every test checkpoint, a factual
    effect floor, and no pre-heating of the chamber sites by the placebo field's construction."""
    p = e["preconditions"]
    full = lambda d: bool(d) and all(v["held"] == v["design"] and v["design"] > 0 for v in d.values())  # noqa: E731
    return {"P1.chamber_reactants_intact_at_E3": full(p["chamber_reactants_E3"]),
            "P1.chamber_reactants_intact_at_S0": full(p["chamber_reactants_S0"]),
            "P2.factual_effect_floor_E3": p["factual_target_E3"] >= V4_MIN_EFFECT and p["min_effect"] == V4_MIN_EFFECT,
            "P2.factual_effect_floor_S0": p["factual_target_S0"] >= V4_MIN_EFFECT,
            "P3.field_did_not_preheat_chamber": p["field_heat_max"] < p["gated_activation"]}


def assertions_v4(res: dict) -> dict:
    e = res["E5v4"]
    region = {tuple(c) for row in e["region"]["rows"] for c in row}
    a = {"region.built_by_track_d": all(e["region"]["live"]) and all(bool(b) for b in e["region"]["builders"])
         and len(e["region"]["artifact_ids"]) == 2}
    a.update(_v3_test_assertions(e["composite"], region, "composite", ("excise", "unbond")))
    a.update(_v3_test_assertions(e["chamber_alone"], region, "chamber", ("excise",)))
    a.update(preconditions_v4(e))
    return a


def criteria_v4(res: dict) -> dict:
    c3 = criteria_v3({"E5v3": res["E5v4"], "construction": res["construction"]})
    return {k.replace("E5v3", "E5v4"): v for k, v in c3.items()}


def verdict_v4(results: dict) -> dict:
    per_a = {v: assertions_v4(r) for v, r in results.items()}
    per_c = {v: criteria_v4(r) for v, r in results.items()}
    failed = {v: [k for k, ok in a.items() if not ok] for v, a in per_a.items() if not all(a.values())}
    names = sorted(next(iter(per_c.values()))) if per_c else []
    counts = {k: sum(1 for c in per_c.values() if c[k]) for k in names}
    overall = "INVALID" if failed else ("PASS" if all(counts[k] >= RULE_MIN for k in names) else "FAIL")
    return {"procedure": "E5/v4", "verdict": overall, "rule": f"no structural or precondition assertion fails; every "
            f"criterion in >= {RULE_MIN} of {len(results)} designed variants", "assertion_failures": failed,
            "criteria_counts": {k: f"{counts[k]}/{len(results)}" for k in names},
            "per_variant": {v: {"assertions": per_a[v], "criteria": per_c[v]} for v in results}}
