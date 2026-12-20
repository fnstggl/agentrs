"""Item 6b: search caps and first-found choice as the part library GROWS beyond the 70 entries of the stream ($0).

A union of every typed part ever learned on ConceptARC-100 (part engine lib_pe_online.json + the abstraction
libraries lib_fit_grouped2.json and lib_pertask.json, names suffixed per source, parameter domains kept) is
subsampled (seeded) to 25/50/75/100% of its predicates and actions; segmenters are kept. On each DECOMPOSABLE stream
task (item 1), uncapped enumeration (enum_lib) gives: main-demo selection matches (PROBE's test), how many of them also
hold on all 7 alternative demo sets (robustness), full rules among the first 30 matches, and for those rules their
test-query correctness (hash comparison on the host). The engine's own choice is emulated in PROBE order: the first
rule found among the first 4 matches (decompose.py:58-61, 226-229; ACT returns its first success, line 75).
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from enum_lib import enumerate_task, py_hash
from item1_representation import analyse
from p1common import alts, lib_entries, save, sel, tasks

BASE = {"objects_by_colour_4", "objects_by_colour_8", "objects_multicolour"}


def suffixed(entries: list[dict], sfx: str) -> list[dict]:
    names = [e["name"] for e in entries if e["name"] not in BASE]
    out = []
    for e in entries:
        if e["name"] in BASE:
            continue
        e = json.loads(json.dumps(e))
        for n in sorted(names, key=len, reverse=True):
            e["code"] = re.sub(rf"\b{n}\b", n + sfx, e["code"])
        e["name"] += sfx
        e["deps"] = [d + sfx if d not in BASE else d for d in e.get("deps", [])]
        out.append(e)
    return out


def union() -> list[dict]:
    pe = lib_entries("lib_pe_online.json")
    u = [e for e in pe]
    u += suffixed(lib_entries("lib_fit_grouped2.json"), "_fg")
    u += suffixed(lib_entries("lib_pertask.json"), "_pt")
    return u


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    T, S, A = tasks(), sel(), alts()
    U = union()
    kinds = collections.Counter(e["kind"] for e in U)
    preds = [e["name"] for e in U if e["kind"] == "predicate" and not e.get("retired")]
    acts = [e["name"] for e in U if e["kind"] == "action" and not e.get("retired")]
    segs = [e["name"] for e in U if e["kind"] == "objects" and not e.get("retired")]
    rng = random.Random(0)
    perm_p, perm_a = preds[:], acts[:]
    rng.shuffle(perm_p)
    rng.shuffle(perm_a)
    ids = [t for t in S["stream"] if not analyse(t)["never"]]
    ids = ids[: a.n] if a.n else ids

    def one(job):
        t, f = job
        P = [p for p in preds if p in set(perm_p[: round(f * len(preds))])]  # keep library order
        Ac = [x for x in acts if x in set(perm_a[: round(f * len(acts))])]
        tests = [x for x, _ in T[t]["test"]]
        yh = [py_hash(y) for _, y in T[t]["test"]]
        r = enumerate_task(U, T[t]["train"], alts=A[t], tests=tests, mode="match+rule", preds=P, acts=Ac,
                           maxm=30, maxr=300, pdom=40, adom=20, call_s=400, segs=segs)
        if "error" in r:
            return t, f, {"error": r["error"][:100]}
        # the matches beyond 30 are only counted; rules come from the first 30 matches
        r2 = enumerate_task(U, T[t]["train"], alts=A[t], mode="match", preds=P, acts=[], maxm=2000, pdom=40, call_s=400, segs=segs)
        allm = r2.get("matches", [])
        mkey = [(m["seg"], m["pred"], m["ppi"], m["neg"]) for m in r["matches"]]
        rules = []
        for x in r["rules"]:
            mi = mkey.index((x["seg"], x["pred"], x["ppi"], x["neg"]))
            rules.append({"mi": mi, "right": sum(h == y for h, y in zip(x["test_hash"], yh)), "sig": "".join(x["test_hash"]),
                          "robust": all(x["alt"])})
        first = next((x for x in rules if x["mi"] < 4), None)
        return t, f, {"n_match": r2.get("n_match", r["n_match"]), "n_match_robust": sum(all(m["alt"]) for m in allm),
                      "n_rule": len(rules), "first_right": first["right"] if first else None,
                      "best_right": max((x["right"] for x in rules), default=None),
                      "robust_rule_right": [x["right"] for x in rules if x["robust"]][:50],
                      "distinct_predictions": len({x["sig"] for x in rules}),
                      "n_pred": len(P), "n_act": len(Ac)}
    jobs = [(t, f) for f in a.fracs for t in ids]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(one, jobs))
    out = {"union_kinds": dict(kinds), "active": {"seg": len(segs), "pred": len(preds), "act": len(acts)}, "tasks": len(ids), "by_frac": {}}
    for f in a.fracs:
        rs = [r for t, ff, r in res if ff == f and "error" not in r]
        withr = [r for r in rs if r["n_rule"]]
        chosen = [r for r in withr if r["first_right"] is not None]
        out["by_frac"][str(f)] = {
            "n_pred": rs[0]["n_pred"] if rs else None, "n_act": rs[0]["n_act"] if rs else None, "errors": sum(1 for t, ff, r in res if ff == f and "error" in r),
            "mean_matches": round(sum(r["n_match"] for r in rs) / max(1, len(rs)), 2),
            "tasks_matches_gt6": sum(r["n_match"] > 6 for r in rs),
            "matches_total": sum(r["n_match"] for r in rs), "matches_robust": sum(r["n_match_robust"] for r in rs),
            "chance_fit_share": round(1 - sum(r["n_match_robust"] for r in rs) / max(1, sum(r["n_match"] for r in rs)), 3),
            "tasks_with_rule": len(withr),
            "tasks_engine_would_choose": len(chosen),
            "engine_choice_all_right": sum(r["first_right"] == 10 for r in chosen),
            "best_all_right": sum(r["best_right"] == 10 for r in withr),
            "choice_worse_than_best": sum(r["first_right"] < r["best_right"] for r in chosen),
            "tasks_>1_distinct_prediction": sum(r["distinct_predictions"] > 1 for r in withr),
            "robust_rules_tasks": sum(bool(r["robust_rule_right"]) for r in withr),
            "robust_rules_all_right_any": sum(any(v == 10 for v in r["robust_rule_right"]) for r in withr),
            "robust_rules_some_wrong": sum(any(v < 10 for v in r["robust_rule_right"]) for r in withr)}
    save("item6b_scale.json", {"summary": out, "rows": [[t, f, r] for t, f, r in res]})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
