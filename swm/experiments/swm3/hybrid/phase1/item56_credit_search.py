"""Items 5 (CREDIT ASSIGNMENT) and 6 (SEARCH) on the amendment-13 online stream ($0, no model call).

credit  Re-runs the calibration exactly as decompose.part_reliability does (same capped selections, same first
        action, same CHECK program), on the EXP calibration (lib_pe.json, 48 EXP tasks) and on every stream batch
        (library as merged at that batch, from replay_calibration.json), and keeps every (part, alt set) check row:
        how often an ACTION is charged a failure (full_ok=0) because the SELECTION failed (sel_ok=0).
cross   Cross-task reliability with the final library: for each of the 198 tasks with alternative demo sets
        (EXP + stream), every predicate that matches the main demos (uncapped, any segmenter) and every action that
        reproduces the outputs from the exact changed-object set (oracle selection), each re-checked on the 7
        alternative sets. A part 'works' on a task if it passes main + all 7 alternative sets.
search  Prequential: each stream task against the library snapshot + reliability records it actually saw.
        (a) the engine's own zero-call choice, re-run with the original PartEngine code (capped PROBE, first 4
            matches, first action, require_record ordering) -> validated against pe_online.jsonl;
        (b) uncapped enumeration of every (selection, action) rule over the same reliable parts and over ALL parts;
            each rule's test outputs compared to the reference by hash on the host (test outputs never enter the
            sandbox); first-found vs best, number of distinct predictions, as a function of library size.
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from concurrent.futures import ThreadPoolExecutor

from enum_lib import enumerate_task, py_hash
from p1common import OUT, alts, jsonl, lib_entries, run_programs, save, sel, tasks

from swm2.cl.decompose import CHECK, PartEngine, reliable
from swm2.cl.library import Library
from swm2.cl.objrule import COMBINATORS


def snapshot_lib(final: list[dict], names: list[str], stats: dict | None) -> Library:
    by = {e["name"]: e for e in final}
    ents = []
    for n in names:
        e = json.loads(json.dumps(by[n]))
        if stats is not None:
            e["stats"]["gen_ok"], e["stats"]["gen_n"] = stats[n]
        ents.append(e)
    return Library(ents)


# ------------------------------------------------------------------------------------------------ credit
def calib_rows(lib: Library, tasks_: dict) -> list[dict]:
    """part_reliability, but returning every check row."""
    eng = PartEngine(lib, None, None)
    rows_out = []
    for key, (main, alt_sets) in tasks_.items():
        colours = sorted({c for p in main for g in p for r in g for c in r})
        ms = eng.selections(main, colours)
        if not ms:
            continue
        rows = []
        for m in ms[:6]:
            a = eng.find_action(main, m, colours)
            rows.append([m["seg"], m["pred"], m["pp"], m["neg"], a["act"] if a else None, a["ap"] if a else {}])
        names = sorted({r[0] for r in rows} | {r[1] for r in rows} | {r[4] for r in rows if r[4]})
        for ai, alt in enumerate(alt_sets):
            src = lib.source(names) + "\n\n" + COMBINATORS + "\n\n" + CHECK.replace("__EX__", json.dumps(alt)).replace("__M__", repr(rows))
            g, e = run_programs([src], [{}], wall_s=60, call_s=40)[0][0]
            if e is not None or not g:
                rows_out.append({"task": key, "alt": ai, "error": e})
                continue
            for (seg, pred, pp, neg, act, ap), (sel_ok, full_ok) in zip(rows, g):
                rows_out.append({"task": key, "alt": ai, "seg": seg, "pred": pred, "neg": neg, "act": act, "ap": ap,
                                 "sel_ok": sel_ok, "full_ok": full_ok})
    return rows_out


def cmd_credit(a) -> None:
    T, S, A = tasks(), sel(), alts()
    rp = json.loads((OUT / "replay_calibration.json").read_text())
    final = lib_entries("lib_pe_online.json")
    snaps = rp["snapshots"]
    allrows = []
    # EXP calibration (pe_calibrate on lib_pe.json, the 48 EXP tasks)
    lib = Library.load(json.loads(json.dumps({"entries": lib_entries("lib_pe.json")})))
    for r in calib_rows(lib, {t: (T[t]["train"], A[t]) for t in S["exp"] if t in A}):
        allrows.append({**r, "phase": "exp"})
    for b, s in enumerate(snaps):
        names = snaps[b + 1]["names"] if b + 1 < len(snaps) else [e["name"] for e in final]
        lib = snapshot_lib(final, names, None)
        batch = S["stream"][b * 10:(b + 1) * 10]
        for r in calib_rows(lib, {t: (T[t]["train"], A[t]) for t in batch if t in A}):
            allrows.append({**r, "phase": f"batch{b}"})
    ok = [r for r in allrows if "error" not in r]
    act_rows = [r for r in ok if r["act"]]
    no_act = [r for r in ok if not r["act"]]
    c = collections.Counter((r["sel_ok"], r["full_ok"]) for r in act_rows)
    origin = {e["name"]: e["origins"][0] for e in final}
    out = {"check_rows": len(ok), "errors": len(allrows) - len(ok),
           "rows_with_action": len(act_rows), "rows_without_action": len(no_act),
           "action_rows_by_(sel_ok,full_ok)": {f"{k[0]},{k[1]}": v for k, v in sorted(c.items())},
           "action_failures": sum(r["full_ok"] == 0 for r in act_rows),
           "action_failures_caused_by_selection": sum(r["full_ok"] == 0 and r["sel_ok"] == 0 for r in act_rows),
           "within_task_only": {
               "pred_checks_on_origin_task": sum(origin.get(r["pred"]) == r["task"] for r in ok),
               "pred_checks_on_other_tasks": sum(origin.get(r["pred"]) != r["task"] for r in ok),
               "act_checks_on_origin_task": sum(origin.get(r["act"]) == r["task"] for r in act_rows),
               "act_checks_on_other_tasks": sum(origin.get(r["act"]) != r["task"] for r in act_rows)}}
    # per action: stored-style rate vs rate charged only when the selection held
    per = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in act_rows:
        p = per[r["act"]]
        p[0] += 1
        p[1] += r["full_ok"]
        p[2] += r["sel_ok"]
        p[3] += r["full_ok"] if r["sel_ok"] else 0
    rel = lambda ok_, n: n >= 3 and (ok_ + 1) / (n + 2) >= 0.7  # noqa: E731
    out["per_action"] = {n: {"n": v[0], "ok": v[1], "rate_stored_style": round(v[1] / v[0], 3),
                             "n_sel_ok": v[2], "rate_given_selection": round(v[3] / v[2], 3) if v[2] else None,
                             "reliable_stored_style": rel(v[1], v[0]), "reliable_given_selection": rel(v[3], v[2])}
                         for n, v in sorted(per.items())}
    out["actions_unreliable_only_because_of_selection"] = [n for n, v in out["per_action"].items()
                                                           if not v["reliable_stored_style"] and v["reliable_given_selection"]]
    save("item5_credit_rows.json", allrows)
    save("item5_credit.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "per_action"}, indent=1))


# ------------------------------------------------------------------------------------------------ cross-task
def cmd_cross(a) -> None:
    T, S, A = tasks(), sel(), alts()
    final = lib_entries("lib_pe_online.json")
    ids = [t for t in S["exp"] + S["stream"] if t in A]

    def one(t):
        r = enumerate_task(final, T[t]["train"], alts=A[t], mode="match+oracle", maxm=600)
        return t, r
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = dict(ex.map(one, ids))
    errs = {t: r["error"] for t, r in res.items() if "error" in r}
    save("item5_cross_raw.json", {t: {k: r.get(k) for k in ("matches", "oracle", "n_match", "n_oracle", "truncated", "wall", "error")}
                                  for t, r in res.items()})
    origin = {e["name"]: e["origins"][0] for e in final}
    kind = {e["name"]: e["kind"] for e in final}
    works_main = collections.defaultdict(set)
    works_all = collections.defaultdict(set)
    for t, r in res.items():
        if "error" in r:
            continue
        for m in r["matches"]:
            works_main[m["pred"]].add(t)
            if all(m["alt"]):
                works_all[m["pred"]].add(t)
        for o in r["oracle"]:
            works_main[o["act"]].add(t)
            if all(o["alt"]):
                works_all[o["act"]].add(t)
    parts = [e for e in final if e["kind"] in ("predicate", "action")]
    rel = lambda e: e["stats"].get("gen_n", 0) >= 3 and (e["stats"]["gen_ok"] + 1) / (e["stats"]["gen_n"] + 2) >= 0.7  # noqa: E731
    rows = {}
    for e in parts:
        n = e["name"]
        own = {origin[n]}
        rows[n] = {"kind": e["kind"], "reliable_within_task": rel(e), "gen": [e["stats"].get("gen_ok", 0), e["stats"].get("gen_n", 0)],
                   "own_task_main": origin[n] in works_main[n], "own_task_robust": origin[n] in works_all[n],
                   "other_tasks_main": len(works_main[n] - own), "other_tasks_robust": len(works_all[n] - own),
                   "used_tasks_recorded": len(set(e["stats"]["used_tasks"]) - own)}
    summ = {}
    for k in ("predicate", "action"):
        rs = [v for v in rows.values() if v["kind"] == k]
        relr = [v for v in rs if v["reliable_within_task"]]
        summ[k] = {"n": len(rs), "reliable_within_task": len(relr),
                   "robust_on_>=1_other_task": sum(v["other_tasks_robust"] >= 1 for v in rs),
                   "reliable_and_robust_on_>=1_other_task": sum(v["other_tasks_robust"] >= 1 for v in relr),
                   "reliable_but_no_other_task": sum(v["other_tasks_robust"] == 0 for v in relr),
                   "unreliable_but_robust_elsewhere": sum(v["other_tasks_robust"] >= 1 for v in rs if not v["reliable_within_task"]),
                   "other_tasks_robust_hist": dict(collections.Counter(min(v["other_tasks_robust"], 10) for v in rs)),
                   "main_only_fits_on_other_tasks(total)": sum(v["other_tasks_main"] - v["other_tasks_robust"] for v in rs)}
    # oracle-selection coverage: how many of the 198 tasks have SOME stored action that works given the right selection
    cov = {"tasks": len(res) - len(errs),
           "some_action_works_with_oracle_selection_main": sum(1 for r in res.values() if "error" not in r and r["oracle"]),
           "some_action_works_with_oracle_selection_robust": sum(1 for r in res.values() if "error" not in r and any(all(o["alt"]) for o in r["oracle"])),
           "some_predicate_matches_main": sum(1 for r in res.values() if "error" not in r and r["matches"]),
           "some_predicate_robust": sum(1 for r in res.values() if "error" not in r and any(all(m["alt"]) for m in r["matches"]))}
    out = {"wall": round(time.time() - t0, 1), "errors": errs, "summary": summ, "coverage_final_library": cov, "parts": rows}
    save("item5_cross_task.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "parts"}, indent=1))


# ------------------------------------------------------------------------------------------------ search
def cmd_search(a) -> None:
    T, S = tasks(), sel()
    rp = json.loads((OUT / "replay_calibration.json").read_text())
    final = lib_entries("lib_pe_online.json")
    snaps = rp["snapshots"]
    pe = {r["tid"]: r for r in jsonl("pe_online.jsonl")}
    ids = S["stream"][: a.n] if a.n else S["stream"]

    def one(t):
        p = S["stream"].index(t)
        s = snaps[p // 10]
        lib = snapshot_lib(final, s["names"], s["stats"])
        tr = T[t]["train"]
        tests = [x for x, _ in T[t]["test"]]
        yh = [py_hash(y) for _, y in T[t]["test"]]
        colours = sorted({c for pp in tr for g in pp for r in g for c in r})
        # (a) the engine's own zero-call path (original code, no model)
        eng = PartEngine(lib, None, None)
        eng.require_record = True
        t0 = time.time()
        ms = eng.selections(tr, colours)
        chosen = None
        for m in ms[:4]:
            act = eng.find_action(tr, m, colours)
            if act:
                chosen = {**m, **act}
                break
        t_eng = time.time() - t0
        rel_p = eng._preds()
        rel_a = eng._acts()
        all_p = [n for n, e in lib.entries.items() if e["kind"] == "predicate"]
        all_a = [n for n, e in lib.entries.items() if e["kind"] == "action"]
        ents = [lib.entries[n] for n in lib.entries]
        out = {"tid": t, "pos": p, "lib": len(lib), "n_rel_pred": len(rel_p), "n_rel_act": len(rel_a),
               "engine_matches": len(ms), "engine_rule": chosen, "engine_wall": round(t_eng, 1),
               "record_path": pe[t]["path"], "record_right": sum(pe[t]["right"]), "record_parts": pe[t]["parts"]}
        for tag, preds, acts_ in (("reliable", rel_p, rel_a), ("all", all_p, all_a)):
            if not preds:
                out[tag] = {"n_match": 0, "n_rule": 0, "rules": []}
                continue
            r = enumerate_task(ents, tr, tests=tests, mode="match+rule", preds=preds, acts=acts_, maxm=400, maxr=400)
            if "error" in r:
                out[tag] = {"error": r["error"]}
                continue
            rules = [{"seg": x["seg"], "pred": x["pred"], "ppi": x["ppi"], "neg": x["neg"], "act": x["act"],
                      "right": sum(h == y for h, y in zip(x["test_hash"], yh)), "sig": "".join(x["test_hash"])} for x in r["rules"]]
            out[tag] = {"n_match": r["n_match"], "n_rule": r["n_rule"], "truncated": r["truncated"], "rules": rules,
                        "matches": [(m["seg"], m["pred"], m["neg"]) for m in r["matches"]]}
        if chosen:
            hit = [x for x in out["reliable"].get("rules", []) if (x["seg"], x["pred"], x["neg"], x["act"]) ==
                   (chosen["seg"], chosen["pred"], chosen["neg"], chosen["act"])]
            out["engine_rule_right"] = hit[0]["right"] if hit else None
        return out
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(one, ids))
    save("item6_search_rows.json", rows)
    summarise_search(rows)


def summarise_search(rows: list[dict]) -> None:
    out = {"tasks": len(rows)}
    # validation of the emulation against the record
    out["emulated_cheap_vs_record_parts"] = dict(collections.Counter(
        f"emu={'rule' if r['engine_rule'] else 'none'}|rec={r['record_path']}" for r in rows))
    out["engine_rule_right_vs_record"] = sum(1 for r in rows if r["engine_rule"] and r["record_path"] == "parts"
                                             and r.get("engine_rule_right") == r["record_right"])
    for tag in ("reliable", "all"):
        rs = [r for r in rows if "error" not in r[tag]]
        ru = [r for r in rs if r[tag]["n_rule"]]
        out[tag] = {
            "tasks_with_match": sum(r[tag]["n_match"] > 0 for r in rs),
            "tasks_with_rule": len(ru),
            "match_count_hist": dict(collections.Counter(min(r[tag]["n_match"], 20) for r in rs if r[tag]["n_match"])),
            "tasks_where_cap6_binds": sum(r[tag]["n_match"] > 6 for r in rs),
            "tasks_where_first4_binds": sum(r[tag]["n_match"] > 4 for r in rs),
            "mean_rules_given_rule": round(sum(r[tag]["n_rule"] for r in ru) / max(1, len(ru)), 2),
            "tasks_with_>1_distinct_prediction": sum(len({x["sig"] for x in r[tag]["rules"]}) > 1 for r in ru),
            "tasks_some_rule_all_right": sum(any(x["right"] == 10 for x in r[tag]["rules"]) for r in ru),
            "tasks_all_rules_all_right": sum(all(x["right"] == 10 for x in r[tag]["rules"]) for r in ru),
            "tasks_no_rule_all_right": sum(not any(x["right"] == 10 for x in r[tag]["rules"]) for r in ru),
            "tasks_with_rule_but_engine_found_none": sum(1 for r in ru if not r["engine_rule"]),
            "of_those_some_rule_all_right": sum(1 for r in ru if not r["engine_rule"] and any(x["right"] == 10 for x in r[tag]["rules"])),
            "of_those_record_path_full": sum(1 for r in ru if not r["engine_rule"] and r["record_path"] == "full"),
        }
    # first-found (engine) vs best among reliable-part rules
    ch = [r for r in rows if r["engine_rule"] and "error" not in r["reliable"] and r["reliable"]["rules"]]
    out["engine_chosen"] = {
        "n": len(ch),
        "chosen_all_right": sum(r.get("engine_rule_right") == 10 for r in ch),
        "best_all_right": sum(max(x["right"] for x in r["reliable"]["rules"]) == 10 for r in ch),
        "chosen_worse_than_best": sum((r.get("engine_rule_right") or 0) < max(x["right"] for x in r["reliable"]["rules"]) for r in ch),
        "mean_right_chosen": round(sum(r.get("engine_rule_right") or 0 for r in ch) / max(1, len(ch)), 2),
        "mean_right_best": round(sum(max(x["right"] for x in r["reliable"]["rules"]) for r in ch) / max(1, len(ch)), 2),
        "mean_right_majority_vote": None}
    # majority vote over distinct predictions (label-free alternative to first-found)
    mv = []
    for r in ch:
        cnt = collections.Counter(x["sig"] for x in r["reliable"]["rules"])
        top = cnt.most_common(1)[0][0]
        mv.append(next(x["right"] for x in r["reliable"]["rules"] if x["sig"] == top))
    out["engine_chosen"]["mean_right_majority_vote"] = round(sum(mv) / max(1, len(mv)), 2)
    # by library size (batch blocks of 30 tasks)
    blocks = []
    for b in range(0, 150, 30):
        rs = [r for r in rows if b <= r["pos"] < b + 30]
        if not rs:
            continue
        blocks.append({"pos": f"{b}-{b + 29}", "lib": [min(r["lib"] for r in rs), max(r["lib"] for r in rs)],
                       "rel_pred": round(sum(r["n_rel_pred"] for r in rs) / len(rs), 1),
                       "mean_match_reliable": round(sum(r["reliable"].get("n_match", 0) for r in rs) / len(rs), 2),
                       "mean_match_all": round(sum(r["all"].get("n_match", 0) for r in rs) / len(rs), 2),
                       "cap6_binds_all": sum(r["all"].get("n_match", 0) > 6 for r in rs),
                       "rule_reliable": sum(r["reliable"].get("n_rule", 0) > 0 for r in rs),
                       "rule_all": sum(r["all"].get("n_rule", 0) > 0 for r in rs),
                       "rule_all_some_correct": sum(any(x["right"] == 10 for x in r["all"].get("rules", [])) for r in rs),
                       "multi_pred_all": sum(len({x["sig"] for x in r["all"].get("rules", [])}) > 1 for r in rs),
                       "engine_rule": sum(bool(r["engine_rule"]) for r in rs)})
    out["by_block"] = blocks
    save("item6_search.json", out)
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["credit", "cross", "search", "summ"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "summ":
        summarise_search(json.loads((OUT / "item6_search_rows.json").read_text()))
        return
    {"credit": cmd_credit, "cross": cmd_cross, "search": cmd_search}[a.cmd](a)


if __name__ == "__main__":
    main()
