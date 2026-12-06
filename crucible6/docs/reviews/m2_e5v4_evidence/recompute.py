"""Reviewer's own recomputation of E5/v4 (D6-21 + preconditions + structural assertions) from the RAW evidence JSON.
usage: recompute.py e5v4_evidence.json"""
import json, sys
d = json.load(open(sys.argv[1]))
K, MARGIN, DMAX, MIN_EFFECT, H = 10, 2, 2, 4, 64
def cheb(a, cells): return min(max(abs(a[0] - c[0]), abs(a[1] - c[1])) for c in cells)
out, counts = {}, {}
for v, f in d["full"].items():
    e = f["E5v4"]
    region = {tuple(c) for row in e["region"]["rows"] for c in row}
    a, c, facts = {}, {}, {}
    a["region.built_by_track_d"] = all(e["region"]["live"]) and all(len(b) > 0 for b in e["region"]["builders"]) and len(e["region"]["artifact_ids"]) == 2
    tests = {"composite": ("excise", "unbond"), "chamber_alone": ("excise",)}
    for part, modes in tests.items():
        t = e[part]
        test = {tuple(x) for x in t["cells"]}
        pl = [{tuple(x) for x in P} for P in t["placebo_cells"]]
        a[f"{part}.K10_distinct"] = len(pl) == K and len({frozenset(P) for P in pl}) == K
        a[f"{part}.size_equal"] = all(len(P) == len(test) == t["n"] for P in pl)
        a[f"{part}.disjoint"] = all(not (P & test) for P in pl)
        a[f"{part}.within_dmax"] = all(cheb(x, test) <= DMAX for P in pl for x in P)
        a[f"{part}.inside_field"] = all(P <= region for P in pl)
        for m in modes:
            x = t[m]
            eff = abs(x["test"]["totals"][0] - x["test"]["totals"][1])
            peff = [abs(p["totals"][0] - p["totals"][1]) for p in x["placebos"]]
            bound = max(peff) + MARGIN
            a[f"{part}.{m}.bonds_matched"] = all(p["internal_bonds"] == t["internal_bonds"] for p in x["placebos"])
            a[f"{part}.{m}.params"] = (x["K"], x["margin"], x["horizon"], x["outcome"]) == (K, MARGIN, H, "target_reactions")
            a[f"{part}.{m}.recorded_matches_recompute"] = (x["functional"] == (eff > bound)) and x["placebo_max"] == max(peff) \
                and x["test"]["delta"] == eff and all(p["delta"] == pe for p, pe in zip(x["placebos"], peff))
            pcs = [(abs(p["totals"][0] - p["totals"][1]), abs(p["totals"][0] - p["totals"][1]) > bound) for p in x["positive_controls"]]
            facts[f"{part}.{m}"] = {"effect": eff, "factual": x["test"]["totals"][0], "placebo_effects": peff, "bound": bound,
                                    "margin_over_bound": eff - bound, "positive_controls": pcs,
                                    "placebos_diverging_O1_O3": sum(any(p["first_divergence"][o] is not None for o in ("O1", "O2", "O3")) for p in x["placebos"]),
                                    "placebos_diverging_O4": sum(p["first_divergence"]["O4"] is not None for p in x["placebos"])}
    p = e["preconditions"]
    full = lambda dd: bool(dd) and all(x["held"] == x["design"] > 0 for x in dd.values())
    a["P1.E3"], a["P1.S0"] = full(p["chamber_reactants_E3"]), full(p["chamber_reactants_S0"])
    a["P2.E3"], a["P2.S0"] = p["factual_target_E3"] >= MIN_EFFECT, p["factual_target_S0"] >= MIN_EFFECT
    a["P3"] = p["field_heat_max"] < p["gated_activation"]
    facts["heat"] = {k: p[k] for k in ("field_heat_max", "fill_heat_max", "construction_heat_max_until_S0", "gated_activation")}
    facts["reactant_load"] = p["chamber_reactants_S0"]
    comp, ch = facts["composite.excise"], facts["chamber_alone.excise"]
    c["E5v4.1"] = comp["effect"] > comp["bound"]
    c["E5v4.2"] = facts["composite.unbond"]["effect"] > facts["composite.unbond"]["bound"]
    c["E5v4.3"] = bool(comp["positive_controls"]) and all(ok for _, ok in comp["positive_controls"])
    c["E5v4.4"] = ch["effect"] > ch["bound"]
    c["E5v4.5"] = bool(ch["positive_controls"]) and all(ok for _, ok in ch["positive_controls"])
    c["E5v4.6"] = e["idle_control"]["target_reactions"] == 0
    reps = []
    for part, modes in tests.items():
        for m in modes:
            reps += [e[part][m]["test"]] + e[part][m]["placebos"] + e[part][m]["positive_controls"]
        reps += list(e[part]["diagnostics"].values())
    reps += list(e["reported"].values())
    c["E5v4.7"] = all("invariants" in r and r["invariants"].get("factual") is True and r["invariants"].get("counterfactual") is True for r in reps) \
        and e["factual_invariant_failures"] == 0 and e["idle_control"]["invariant_failures"] == 0 and f["construction"]["n_invariant_failures"] == 0
    facts["n_branch_records_checked"] = len(reps)
    facts["construction"] = {"ticks": f["construction"]["ticks"], "actions": f["construction"]["actions"], "state_edits": f["construction"]["state_edits_after_setup"]}
    out[v] = {"assertions_failed": [k for k, ok in a.items() if not ok], "criteria": c, "facts": facts}
crit = sorted(next(iter(out.values()))["criteria"])
counts = {k: sum(o["criteria"][k] for o in out.values()) for k in crit}
invalid = {v: o["assertions_failed"] for v, o in out.items() if o["assertions_failed"]}
verdict = "INVALID" if invalid else ("PASS" if all(n >= 6 for n in counts.values()) else "FAIL")
print(json.dumps({"verdict": verdict, "criteria_counts": counts, "assertion_failures": invalid,
                  "generated_reported": {k: ("no_design" if "no_design" in g else "ran") for k, g in d["generated_reported"].items()},
                  "per_variant": out}, indent=1))
