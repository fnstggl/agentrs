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
