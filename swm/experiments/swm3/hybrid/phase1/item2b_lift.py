"""Item 2b: would PARAMETERISED parts have covered more of the stream? ($0, sandbox, prequential)

Every learned predicate/action is anti-unified with itself by literal lifting (enum_lib.lift_literals: int literals
1..9 inside comparisons become keyword parameters with domain 'colour', at most 2 per part, default = the original
value, so the lifted part contains the original as one parameter setting). For each stream task the library snapshot
it actually saw (replay_calibration.json) is enumerated twice -- original and lifted -- uncapped:
  - selection coverage: some (segmenter, predicate, params, negation) reproduces the changed-object sets on the main
    demos ('main') and also on all 7 alternative demo sets ('robust');
  - action coverage: some (segmenter, action, params) reproduces every output from the exact changed-object sets
    (oracle selection) on main ('main') and on all alternative sets ('robust');
  - chance fits: main matches that fail an alternative set.
No test output is used for any coverage number; a final column scores the robust lifted rules on the test queries
(by hash, on the host) for tasks where both a robust selection and a robust action exist.
"""
from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ThreadPoolExecutor

from enum_lib import enumerate_task, lifted_library, py_hash
from p1common import OUT, alts, jsonl, lib_entries, save, sel, tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--final", action="store_true", help="final library for every task (not prequential)")
    a = ap.parse_args()
    T, S, A = tasks(), sel(), alts()
    final = lib_entries("lib_pe_online.json")
    lifted, lrep = lifted_library(final)
    byo = {e["name"]: e for e in final}
    byl = {e["name"]: e for e in lifted}
    snaps = json.loads((OUT / "replay_calibration.json").read_text())["snapshots"]
    pe = {r["tid"]: r for r in jsonl("pe_online.jsonl")}
    ids = S["stream"][: a.n] if a.n else S["stream"]

    def one(t):
        p = S["stream"].index(t)
        names = [e["name"] for e in final] if a.final else snaps[p // 10]["names"]
        res = {"tid": t, "pos": p, "path": pe[t]["path"]}
        for tag, by in (("orig", byo), ("lift", byl)):
            ents = [by[n] for n in names]
            r = enumerate_task(ents, T[t]["train"], alts=A[t], mode="match+oracle", maxm=800, pdom=100, adom=100)
            if "error" in r:
                res[tag] = {"error": r["error"][:100]}
                continue
            res[tag] = {"sel_main": len(r["matches"]) > 0, "sel_robust": any(all(m["alt"]) for m in r["matches"]),
                        "n_match": r["n_match"], "chance_fits": sum(not all(m["alt"]) for m in r["matches"]),
                        "act_main": len(r["oracle"]) > 0, "act_robust": any(all(o["alt"]) for o in r["oracle"]),
                        "robust_preds": sorted({m["pred"] for m in r["matches"] if all(m["alt"])}),
                        "robust_acts": sorted({o["act"] for o in r["oracle"] if all(o["alt"])}),
                        "pp_nondefault": any(any(int(k[2:]) != v for k, v in m["pp"].items()) for m in r["matches"] if all(m["alt"])),
                        "act_nondefault": any(any(int(k[2:]) != v for k, v in o["ap"].items()) for o in r["oracle"] if all(o["alt"]))}
            # score robust rules on tests (lifted / original), only where both halves are robust
            if res[tag]["sel_robust"] and res[tag]["act_robust"]:
                ents2 = ents
                rr = enumerate_task(ents2, T[t]["train"], alts=A[t], tests=[x for x, _ in T[t]["test"]], mode="match+rule",
                                    preds=res[tag]["robust_preds"], acts=res[tag]["robust_acts"], maxm=200, maxr=200, pdom=100, adom=100)
                if "error" not in rr:
                    yh = [py_hash(y) for _, y in T[t]["test"]]
                    rob = [x for x in rr["rules"] if all(x["alt"])]
                    res[tag]["rule_robust"] = bool(rob)
                    res[tag]["rule_robust_right"] = [sum(h == y for h, y in zip(x["test_hash"], yh)) for x in rob][:20]
        return res
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(one, ids))
    out = {"lift_report": lrep, "tasks": len(rows), "prequential": not a.final}
    for tag in ("orig", "lift"):
        rs = [r[tag] for r in rows if "error" not in r[tag]]
        out[tag] = {k: sum(bool(x.get(k)) for x in rs) for k in ("sel_main", "sel_robust", "act_main", "act_robust", "rule_robust")}
        out[tag]["chance_fits_total"] = sum(x["chance_fits"] for x in rs)
        out[tag]["matches_total"] = sum(x["n_match"] for x in rs)
        out[tag]["errors"] = len(rows) - len(rs)
        rr = [x for x in rs if x.get("rule_robust")]
        out[tag]["rule_robust_all_right_any"] = sum(any(v == 10 for v in x["rule_robust_right"]) for x in rr)
        out[tag]["rule_robust_all_rules_all_right"] = sum(all(v == 10 for v in x["rule_robust_right"]) for x in rr)
    ok = [r for r in rows if "error" not in r["orig"] and "error" not in r["lift"]]
    out["gain"] = {k: sum(r["lift"].get(k, False) and not r["orig"].get(k, False) for r in ok)
                   for k in ("sel_main", "sel_robust", "act_main", "act_robust", "rule_robust")}
    out["gain_on_fallback_tasks"] = {k: sum(r["lift"].get(k, False) and not r["orig"].get(k, False) and r["path"] == "full" for r in ok)
                                     for k in ("sel_robust", "act_robust", "rule_robust")}
    out["lifted_robust_selection_needs_nondefault_param"] = sum(bool(r["lift"].get("pp_nondefault")) for r in ok)
    out["lifted_robust_action_needs_nondefault_param"] = sum(bool(r["lift"].get("act_nondefault")) for r in ok)
    save(f"item2b_lift{'_final' if a.final else ''}.json", {"summary": out, "rows": rows})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
