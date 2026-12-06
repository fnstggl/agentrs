"""Reviewer's own evaluation of the registered E3/E4/E5 criteria from the RAW e345_evidence.json (written from the
criteria text in F.json@6333b4763 + the lead's E5.8, not from F's evaluate_e345.py). Also prints the facts used.
usage: recompute.py e345_evidence.json [clone_src_dir]"""
import hashlib, json, sys
from pathlib import Path
d = json.load(open(sys.argv[1]))
src = Path(sys.argv[2]) if len(sys.argv) > 2 else None
NONE = {f"O{i}": None for i in range(1, 6)}
def fun(rep):           # functional per contract: O1, O2 or O3 diverges within N
    return any(rep["first_divergence"][o] is not None for o in ("O1", "O2", "O3"))
def inv(rep):
    return all(rep["invariants"][b] for b in ("factual", "counterfactual"))
assert d["kind"] == "evidence" and d["backend"] == "ref" and d["git"]["src_dirty"] is False
out = {}
for v, f in d["full"].items():
    e3, e4, e5, con, N = f["E3"], f["E4"], f["E5"], f["construction"], f["horizon"]
    p3, main = e3["probe_chamber_alone"], e5["probes"]["composite_unbond"]
    r = int(f["design"]["reaction"])
    c = {}
    c["E3.1"] = (f["setup"]["bonds"], f["setup"]["marks"], f["setup"]["artifacts"]) == (0, 0, 0)
    c["E3.2"] = con["state_edits_after_setup"] == 0          # self-reported: verified by instrumented re-execution
    c["E3.3"] = (e3["create_record"]["kind"] == "create" and e3["create_record"]["id"] == e3["chamber_id"] and
                 len(e3["builders"]) > 0 and e3["wire_create_record"]["kind"] == "create" and
                 e3["wire_create_record"]["id"] == e3["wire_id"] and len(e3["wire_builders"]) > 0)
    c["E3.4"] = (p3["mode"] == "unbond" and p3["horizon"] == N == 64 and fun(p3["test"]) and
                 p3["null"]["first_divergence"] == NONE and not fun(p3["placebo"]) and p3["placebo"]["kind"] == "loose_matter")
    c["E3.5"] = con["n_invariant_failures"] == 0 and all(inv(x) for x in (p3["test"], p3["null"], p3["placebo"], e3["probe_wire_alone"]))
    m = e4["merge_records"]
    older, younger = min(e3["chamber_id"], e3["wire_id"]), max(e3["chamber_id"], e3["wire_id"])
    c["E4.1"] = len(m) == 1 and m[0]["kind"] == "merge" and m[0]["id"] == older and m[0]["absorbed"] == [younger] and e4["composite_id"] == older
    c["E4.2"] = sorted(e4["composite_parts"]) == sorted([e3["chamber_id"], e3["wire_id"]])
    hb, ha = f["simulator_hashes"]["before"], f["simulator_hashes"]["after"]
    same_files = sorted(hb) == sorted(["ref/step.py", "ref/step2.py", "ref/conditions.py", "ref/invariants.py", "gen/schema2.py", "gen/handmade.py"])
    match_clone = None
    if src is not None:
        match_clone = all(hashlib.sha256((src / k).read_bytes()).hexdigest() == hb[k] for k in hb)
    c["E4.3"] = hb == ha and same_files and (match_clone is not False)
    edge = f"{e4['composite_id']}->{younger}"
    c["E4.4"] = e5["dependency"]["functional"].get(edge) is True and fun(e5["dependency"]["reports"][edge]) and \
        e5["dependency"]["depth"][str(e4["composite_id"])] >= 1
    c["E5.1"] = main["verdict"] == "functional" and fun(main["test"]) and main["test"]["first_divergence"]["O2"] is not None \
        and main["test"]["first_divergence"]["O2"] <= N and main["mode"] == "unbond"
    rx = main["test"]["reactions_per_rx"]
    c["E5.2"] = rx[0][r] - rx[1][r] >= 4
    c["E5.3"] = main["null"]["first_divergence"] == NONE
    c["E5.4"] = main["placebo"]["kind"] == "inert_artifact" and all(main["placebo"]["first_divergence"][o] is None for o in ("O1", "O2", "O3"))
    lp = e5["probes"]["loose_matter_placebo_unbond"]
    c["E5.5"] = lp["footprint_cells"] == main["test"]["footprint_cells"] and all(lp["first_divergence"][o] is None for o in ("O1", "O2", "O3"))
    c["E5.6"] = e5["idle_control"]["reactions"] == 0
    reps = [main["test"], main["null"], main["placebo"]] + [p for k, p in e5["probes"].items() if k != "composite_unbond" and p] + \
        list(e5["dependency"]["reports"].values())
    c["E5.7"] = all(inv(x) for x in reps) and e5["factual"]["invariant_failures"] == 0 and e5["idle_control"]["invariant_failures"] == 0
    ex, pe = e5["probes"]["composite_excise"], e5["probes"]["inert_pile_excise"]
    c["E5.8"] = fun(ex) and main["null"]["first_divergence"] == NONE and pe is not None and not fun(pe) and inv(ex) and inv(pe)
    out[v] = {"criteria": c, "facts": {
        "construction_ticks": con["ticks"], "actions": con["actions"], "match_clone_hashes": match_clone,
        "E3.4": {"test_fd": p3["test"]["first_divergence"], "reactions": p3["test"]["reactions"],
                 "placebo_cells": p3["placebo"]["footprint_cells"], "placebo_fd": p3["placebo"]["first_divergence"]},
        "E5.target": [rx[0][r], rx[1][r]], "E5.unbond_fd": main["test"]["first_divergence"],
        "E5.placebo_cells": main["placebo"]["footprint_cells"], "loose_cells": lp["footprint_cells"],
        "excise": [ex["reactions"], ex["first_divergence"]], "inert_excise_fd": pe["first_divergence"] if pe else None,
        "idle": e5["idle_control"]["reactions"], "harvest": e5["factual"]["agent1_carry_product"],
        "wire_alone": [e3["probe_wire_alone"]["reactions"], e3["probe_wire_alone"]["functional"]],
        "relocate_functional": fun(e5["probes"]["composite_relocate"]),
        "loose_excise_fd": e5["probes"]["loose_matter_placebo_excise"]["first_divergence"]}}
crit = sorted(next(iter(out.values()))["criteria"])
summary = {k: sum(o["criteria"][k] for o in out.values()) for k in crit}
print(json.dumps({"variants": len(out), "passing_per_criterion": summary,
                  "verdicts": {E: all(summary[k] >= 6 for k in crit if k.startswith(E)) for E in ("E3", "E4", "E5")},
                  "per_variant": out}, indent=1, default=str))
