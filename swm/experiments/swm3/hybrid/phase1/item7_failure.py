"""Item 7 (LEARNING FROM FAILURE): what happens to failed attempts in the part engine's online stream ($0).

Every narrow (low-effort) call of pe_online is matched to its task (exact demo rendering in the prompt) and its
answer is re-verified offline exactly as the engine did (decompose._narrow_pred / _narrow_action checks, sandbox).
Per task: narrow calls, USD, verified answers, outcome (record path) -> how much spend produced nothing that was kept.
Also: full-effort fallback calls of tasks that ended unverified (their near-misses are discarded), and truncated
replies (finish = max_tokens).
"""
from __future__ import annotations

import collections
import json
import re

from p1common import CA, jsonl, lib_entries, run_programs, save, tasks

from swm2.cl.library import Library
from swm2.cl.objrule import COMBINATORS, base_library
from swm2.cl.solve import render

PY = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)


def main() -> None:
    T = tasks()
    recs = {r["tid"]: r for r in jsonl("pe_online.jsonl")}
    key = {render(T[t]["train"][0][0]) + "|" + render(T[t]["train"][0][1]): t for t in recs}
    assert len(key) == len(recs)
    lib = Library([dict(e) for e in lib_entries("lib_pe_online.json")])
    base = base_library()
    low = [json.loads(x) for x in (CA / "ca100_pe_online_low" / "calls.jsonl").read_text().splitlines()]
    per = collections.defaultdict(lambda: {"calls": 0, "usd": 0.0, "pred_q": 0, "act_q": 0, "verified": 0, "trunc": 0,
                                           "verified_names": set(), "asked_names": set()})
    unmatched = 0
    for r in low:
        u = r["messages"][0]["content"]
        m = re.search(r"Example 1 input \(\d+x\d+\):\n(.*?)\nExample 1 output \(\d+x\d+\):\n((?:[0-9]+\n?)+)", u, re.S)
        tid = key.get(m.group(1) + "|" + m.group(2).rstrip("\n")) if m else None
        if tid is None:
            unmatched += 1
            continue
        p = per[tid]
        p["calls"] += 1
        p["usd"] += r["usage"]["usd"]
        p["trunc"] += r["finish"] == "max_tokens"
        name = re.search(r"def (\w+)\(", u).group(1)
        p["asked_names"].add(name)
        is_pred = name.startswith("pred_")
        if len(r["messages"]) == 1:
            p["pred_q" if is_pred else "act_q"] += 1
        blocks = PY.findall(r["reply"] or "")
        code = next((b for b in blocks if f"def {name}" in b), None)
        if code is None:
            continue
        pairs = T[tid]["train"]
        seg = re.search(r"Segment each input with (\w+)\(grid\)", u).group(1)
        if is_pred:
            src = base.source([seg]) + "\n\n" + code + (
                f"\n\ndef transform(grid_pair):\n    x, y = grid_pair\n    objs = {seg}(x)\n"
                f"    ch = [i for i, o in enumerate(objs) if any(y[r][c] != v for r, c, v in o)]\n"
                f"    sel = [i for i, o in enumerate(objs) if {name}(o, objs, x)]\n    return [[1 if sel == ch else 0]]")
            res = run_programs([src], [[x, y] for x, y in pairs])[0]
            ok = all(e is None and g == [[1]] for g, e in res)
        else:
            mm = re.search(r"the objects for which (\w+)\(obj, objs, grid(.*?)\) is (True|False)", u)
            pred, neg = mm.group(1), mm.group(3) == "False"
            if pred not in lib.entries:
                continue
            src = (lib.source([seg, pred]) + "\n\n" + COMBINATORS + "\n\n" + code +
                   f"\n\ndef transform(grid):\n    return apply_rule(grid, {seg}, {pred}, {name}, {{}}, {{}}, {{}}, {neg})")
            res = run_programs([src], [x for x, _ in pairs])[0]
            ok = all(e is None and g == y for (g, e), (_, y) in zip(res, pairs))
        if ok:
            p["verified"] += 1
            p["verified_names"].add(name)
    rows = {}
    for t, p in per.items():
        r = recs[t]
        kept = [n for n in p["verified_names"] if n in lib.entries]
        rows[t] = {"path": r["path"], "calls": p["calls"], "usd": round(p["usd"], 6), "verified_answers": p["verified"],
                   "pred_questions": p["pred_q"], "act_questions": p["act_q"], "truncated": p["trunc"],
                   "asked": sorted(p["asked_names"]), "verified_names": sorted(p["verified_names"]), "kept_parts": kept,
                   "right": sum(r["right"])}
    succ = {t: v for t, v in rows.items() if v["path"] != "full"}
    fail = {t: v for t, v in rows.items() if v["path"] == "full"}
    out = {"low_calls": len(low), "unmatched": unmatched, "tasks_with_narrow_calls": len(rows),
           "narrow_success_tasks": len(succ), "narrow_failed_tasks": len(fail),
           "usd_narrow_total": round(sum(v["usd"] for v in rows.values()), 4),
           "usd_narrow_on_failed_tasks": round(sum(v["usd"] for v in fail.values()), 4),
           "calls_narrow_on_failed_tasks": sum(v["calls"] for v in fail.values()),
           "failed_tasks_with_a_verified_answer": sum(v["verified_answers"] > 0 for v in fail.values()),
           "failed_tasks_whose_verified_answer_was_kept(pred admitted)": sum(bool(v["kept_parts"]) for v in fail.values()),
           "failed_tasks_verified_action_discarded(agree gate)": sum(any(n.startswith("act_") for n in v["verified_names"]) and
                                                                    not any(n.startswith("act_") and n in lib.entries for n in v["verified_names"])
                                                                    for v in fail.values()),
           "failed_tasks_nothing_verified": sum(v["verified_answers"] == 0 for v in fail.values()),
           "low_calls_truncated": sum(v["truncated"] for v in rows.values()),
           "failed_task_fallback_right_mean": round(sum(v["right"] for v in fail.values()) / max(1, len(fail)), 2)}
    full = jsonl("pe_online.jsonl")
    unver = [r for r in full if r["path"] == "full" and not r["verified"]]
    out["fallback_unverified_tasks"] = len(unver)
    out["fallback_unverified_usd"] = round(sum(r["usd"] for r in unver), 4)
    out["all_usd"] = round(sum(r["usd"] for r in full), 4)
    save("item7_failure.json", {"summary": out, "rows": rows})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
