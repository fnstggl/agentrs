"""Item 8 (ENGINEERING) checks on the part engine and the amendment-13 driver ($0, no model call).

  sandbox    silent failures: every sandbox call made by PartEngine.selections / find_action (original code,
             run_programs wrapped to record errors and wall time) on the 262 selected tasks with the final library;
             an error there is returned as 'no match' (decompose.py:151, 174).
  concur     the same probe calls serially vs N-way threaded (pe_online ran 10 tasks at once, each with up to 2
             parallel full-generation samples); and the fallback programs' demo+test check (solve.check limits:
             4 s per call) serially vs N-way -> outcome flips caused by load.
  hashseed   part names use abs(hash(key)) % 997 (decompose.py:268, 302): str hashing is randomised per process.
  deps       deps_of / closure: free names of every part (AST) vs its recorded deps; every part loaded from
             lib.source(closure([part])) and exercised on the probe grids (NameError = broken closure).
  stale      reliability records: parts without a record at the end; stored incremental records vs a full
             recalibration (original part_reliability, reset=True, all 198 tasks) vs an uncapped recalibration.
  fallback   cached vs live fallback: prompt contents and cost per call of pe_online's live fallback vs the
             memoryless reference on the same tasks (call logs), paired accuracy/cost.
  leakage    alternative demo sets vs test queries; cross-task identical pairs; task ids / concept names in prompts;
             which code paths read test outputs / generator metadata.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from p1common import CA, OUT, alts, jsonl, lib_entries, run_programs, save, sel, tasks

import swm2.cl.decompose as DEC
from swm2.cl.decompose import PartEngine, part_reliability, reliable
from swm2.cl.library import Library
from swm2.cl.solve import check as solve_check
from swm2.cl.solve import program_of, task_text

LOG: list = []
_orig = DEC.run_programs


def _wrapped(sources, grids, **kw):
    t0 = time.time()
    r = _orig(sources, grids, **kw)
    errs = [e for row in r for _, e in row if e is not None]
    LOG.append({"wall": time.time() - t0, "errors": errs[:3], "n_err": len(errs), "kw": {k: kw.get(k) for k in ("wall_s", "call_s")},
                "kind": "PROBE" if "_PD = " in sources[0] else ("ACT" if "_AD = " in sources[0] else "other")})
    return r


DEC.run_programs = _wrapped  # record every sandbox call the engine makes (no behaviour change)


def final_lib(require: bool = False) -> PartEngine:
    lib = Library([json.loads(json.dumps(e)) for e in lib_entries("lib_pe_online.json")])
    eng = PartEngine(lib, None, None)
    eng.require_record = require
    return eng


def probe_task(eng: PartEngine, t: str) -> dict:
    T = tasks()
    tr = T[t]["train"]
    colours = sorted({c for p in tr for g in p for r in g for c in r})
    t0 = time.time()
    ms = eng.selections(tr, colours)
    acts = [eng.find_action(tr, m, colours) for m in ms[:4]]
    return {"t": t, "matches": [(m["seg"], m["pred"], m["neg"]) for m in ms],
            "acts": [a["act"] if a else None for a in acts], "wall": round(time.time() - t0, 2)}


def cmd_sandbox(a) -> dict:
    S = sel()
    ids = list(dict.fromkeys(S["stream"] + S["exp"] + S["held_B"] + S["held_C"]))
    out = {}
    for req in (False, True):
        LOG.clear()
        eng = final_lib(req)
        rows = [probe_task(eng, t) for t in ids]
        bad = [x for x in LOG if x["n_err"]]
        out[f"require_record={req}"] = {
            "tasks": len(ids), "sandbox_calls": len(LOG), "calls_with_error": len(bad),
            "error_kinds": dict(collections.Counter(e[:40] for x in bad for e in x["errors"])),
            "max_wall_by_kind": {k: round(max([x["wall"] for x in LOG if x["kind"] == k] or [0]), 2) for k in ("PROBE", "ACT")},
            "p95_wall_by_kind": {k: round(sorted([x["wall"] for x in LOG if x["kind"] == k] or [0])[int(.95 * max(1, len([x for x in LOG if x["kind"] == k]))) - 1], 2) for k in ("PROBE", "ACT")},
            "limits": {k: LOG[0]["kw"] if LOG else None for k in ("first",)},
            "tasks_with_match": sum(bool(r["matches"]) for r in rows),
            "tasks_with_rule": sum(any(r["acts"]) for r in rows)}
    print(json.dumps(out, indent=1))
    return out


def cmd_concur(a) -> dict:
    S = sel()
    ids = S["stream"][: a.n]
    out = {}
    eng = final_lib(False)
    LOG.clear()
    t0 = time.time()
    ser = [probe_task(eng, t) for t in ids]
    ser_w = time.time() - t0
    ser_log = list(LOG)
    for w in a.workers:
        LOG.clear()
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=w) as ex:
            par = list(ex.map(lambda t: probe_task(final_lib(False), t), ids))
        par_log = list(LOG)
        flips = [s["t"] for s, p in zip(ser, par) if (s["matches"], s["acts"]) != (p["matches"], p["acts"])]
        out[f"probe_{w}way"] = {"tasks": len(ids), "flips": flips, "serial_total_s": round(ser_w, 1), "parallel_total_s": round(time.time() - t0, 1),
                                "serial_max_call_s": round(max(x["wall"] for x in ser_log), 2),
                                "parallel_max_call_s": round(max(x["wall"] for x in par_log), 2),
                                "parallel_errors": sum(x["n_err"] for x in par_log)}
    # fallback programs: solve.check (default limits: 4 s per call, wall min(120, 6 + 4 * calls)) serial vs N-way
    from item4_fallback import calls_by_task
    T = tasks()
    recs = {r["tid"]: r for r in jsonl("pe_online.jsonl")}
    fb = [t for t, r in recs.items() if r["path"] == "full"]
    by, _ = calls_by_task("ca100_pe_online_full", fb)
    progs = []
    for t in fb:
        for r in by.get(t, []):
            p = program_of(r["reply"])
            if p:
                progs.append((t, p))
    progs = progs[: a.nprog]

    def chk(item):
        t, p = item
        tr = T[t]["train"]
        tests = [x for x, _ in T[t]["test"]]
        t0 = time.time()
        res = solve_check("", p, tr, tests)
        return {"ok": res["ok"], "timeouts": sum(1 for e in res["errs"] if e and "timeout" in e), "wall": time.time() - t0}
    t0 = time.time()
    s_res = [chk(x) for x in progs]
    s_w = time.time() - t0
    for w in a.workers:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=w) as ex:
            p_res = list(ex.map(chk, progs))
        out[f"fallback_check_{w}way"] = {
            "programs": len(progs), "serial_ok": sum(r["ok"] for r in s_res), "parallel_ok": sum(r["ok"] for r in p_res),
            "flips_ok_to_fail": sum(s["ok"] and not p["ok"] for s, p in zip(s_res, p_res)),
            "flips_fail_to_ok": sum(p["ok"] and not s["ok"] for s, p in zip(s_res, p_res)),
            "serial_timeouts": sum(r["timeouts"] for r in s_res), "parallel_timeouts": sum(r["timeouts"] for r in p_res),
            "serial_total_s": round(s_w, 1), "parallel_total_s": round(time.time() - t0, 1),
            "serial_max_check_s": round(max(r["wall"] for r in s_res), 2), "parallel_max_check_s": round(max(r["wall"] for r in p_res), 2)}
    print(json.dumps(out, indent=1))
    return out


def cmd_hashseed(a) -> dict:
    keys = sel()["stream"][:20]
    code = "import json,sys; print(json.dumps([abs(hash(k)) % 997 for k in json.loads(sys.argv[1])]))"
    runs = []
    for seed in ("1", "2", "random"):
        env = {"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": seed} if seed != "random" else {"PATH": "/usr/bin:/bin"}
        runs.append(json.loads(subprocess.run([sys.executable, "-c", code, json.dumps(keys)], capture_output=True, text=True, env=env).stdout))
    # expected name collisions inside one batch: tasks share len(lib) (each starts from the same copy) so names differ
    # only by hash(key) % 997
    p_batch = 1.0
    for i in range(10):
        p_batch *= (997 - i) / 997
    out = {"same_key_differs_across_processes": sum(x != y for x, y in zip(runs[0], runs[1])), "of": len(keys),
           "p_some_collision_in_a_10_task_batch": round(1 - p_batch, 4),
           "p_some_collision_over_15_batches": round(1 - p_batch ** 15, 4),
           "merge_on_collision": "ca100.cmd_pe_online: `if n not in lib.entries` -> the second part is silently dropped",
           "observed_collisions_final_lib": 0}
    names = [e["name"] for e in lib_entries("lib_pe_online.json")]
    out["observed_collisions_final_lib"] = len(names) - len(set(names))
    print(json.dumps(out, indent=1))
    return out


def free_names(code: str, own: str) -> set:
    t = ast.parse(code)
    assigned, loaded = set(), set()
    for n in ast.walk(t):
        if isinstance(n, ast.Name):
            (assigned if isinstance(n.ctx, (ast.Store, ast.Del)) else loaded).add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)):
            if isinstance(n, ast.FunctionDef):
                assigned.add(n.name)
            for arg in n.args.args + n.args.kwonlyargs + n.args.posonlyargs + ([n.args.vararg] if n.args.vararg else []) + ([n.args.kwarg] if n.args.kwarg else []):
                assigned.add(arg.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names:
                assigned.add((al.asname or al.name).split(".")[0])
        elif isinstance(n, ast.comprehension):
            for m in ast.walk(n.target):
                if isinstance(m, ast.Name):
                    assigned.add(m.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            assigned.add(n.name)
    import builtins
    return {x for x in loaded - assigned if not hasattr(builtins, x)} - {own}


def cmd_deps(a) -> dict:
    out = {}
    for lf in ("lib_pe_online.json", "lib_pe_cal.json", "lib_fit_grouped2.json", "lib_pertask.json"):
        ents = lib_entries(lf)
        lib = Library([dict(e) for e in ents])
        names = set(lib.entries)
        rows = {}
        for e in ents:
            fn = free_names(e["code"], e["name"])
            deps = set(e.get("deps", []))
            recomputed = set(lib.deps_of(e["code"], e["name"]))
            rows[e["name"]] = {"free_lib": sorted(fn & names), "free_unknown": sorted(fn - names - {"apply_rule", "select_crop"}),
                               "deps": sorted(deps), "missing_deps": sorted((fn & names) - deps),
                               "spurious_deps": sorted(deps - fn), "stale_deps": sorted(deps ^ recomputed)}
        # load every part from its closure and call it once (sandbox): NameError => broken closure
        from swm2.cl.learn import PROBES
        broken = []
        for e in ents:
            if e["kind"] not in ("predicate", "action", "objects", "stage", "helper"):
                continue
            src = lib.source([e["name"]])
            if e["kind"] == "predicate":
                drv = f"\ndef transform(g):\n    objs = objects_by_colour_4(g)\n    return [[1 if {e['name']}(o, objs, g) else 0 for o in objs] or [0]]"
            elif e["kind"] == "action":
                drv = f"\ndef transform(g):\n    objs = objects_by_colour_4(g)\n    return {e['name']}([r[:] for r in g], objs[0], objs)"
            elif e["kind"] == "objects":
                drv = f"\ndef transform(g):\n    return [[len({e['name']}(g)) % 10]]"
            else:
                continue
            res = run_programs([src + "\n\n" + drv], PROBES, call_s=8.0)[0]
            ne = [err for _, err in res if err and ("NameError" in err or "does not load" in err)]
            if ne:
                broken.append({"part": e["name"], "err": ne[0][:120]})
        out[lf] = {"entries": len(ents), "with_missing_deps": sum(bool(v["missing_deps"]) for v in rows.values()),
                   "with_unknown_free_names": {k: v["free_unknown"] for k, v in rows.items() if v["free_unknown"]},
                   "with_spurious_deps": sum(bool(v["spurious_deps"]) for v in rows.values()),
                   "with_stale_deps": sum(bool(v["stale_deps"]) for v in rows.values()),
                   "parts_depending_on_other_parts": sum(bool(v["free_lib"]) for v in rows.values()),
                   "broken_on_load": broken}
    print(json.dumps(out, indent=1))
    return out


def cmd_stale(a) -> dict:
    T, S, A = tasks(), sel(), alts()
    ents = lib_entries("lib_pe_online.json")
    stored = {e["name"]: (e["stats"].get("gen_ok", 0), e["stats"].get("gen_n", 0)) for e in ents}
    parts = [e["name"] for e in ents if e["kind"] in ("predicate", "action")]
    rel = lambda ok, n: n >= 3 and (ok + 1) / (n + 2) >= 0.7  # noqa: E731
    lib = Library([json.loads(json.dumps(e)) for e in ents])
    ids = [t for t in S["exp"] + S["stream"] if t in A]
    t0 = time.time()
    rep = part_reliability(PartEngine(lib, None, None), {t: (T[t]["train"], A[t]) for t in ids}, reset=True)
    full = {n: (lib.entries[n]["stats"]["gen_ok"], lib.entries[n]["stats"]["gen_n"]) for n in parts}
    out = {"full_recal_report": rep, "wall": round(time.time() - t0, 1),
           "no_record_at_end(gen_n<3)": sum(stored[n][1] < 3 for n in parts),
           "no_record_after_full_recal": sum(full[n][1] < 3 for n in parts),
           "reliable_stored": sum(rel(*stored[n]) for n in parts),
           "reliable_full_recal": sum(rel(*full[n]) for n in parts),
           "status_flips": sorted(n for n in parts if rel(*stored[n]) != rel(*full[n])),
           "record_n_changed": sum(stored[n][1] != full[n][1] for n in parts)}
    # uncapped predicate records from the cross-task enumeration (every match, every alt set)
    p = OUT / "item5_cross_raw.json"
    if p.exists():
        raw = json.loads(p.read_text())
        unc = collections.defaultdict(lambda: [0, 0])
        for t, r in raw.items():
            for m in r.get("matches") or []:
                unc[m["pred"]][0] += sum(m["alt"])
                unc[m["pred"]][1] += len(m["alt"])
        preds = [e["name"] for e in ents if e["kind"] == "predicate"]
        out["uncapped_pred"] = {"reliable_uncapped": sum(rel(*unc[n]) for n in preds),
                                "reliable_stored": sum(rel(*stored[n]) for n in preds),
                                "flips_vs_stored": sorted(n for n in preds if rel(*unc[n]) != rel(*stored[n])),
                                "checks_uncapped": sum(unc[n][1] for n in preds), "checks_stored": sum(stored[n][1] for n in preds)}
    # how long a newly admitted part waits for a usable record (replayed snapshots)
    rp = OUT / "replay_calibration.json"
    if rp.exists():
        snaps = json.loads(rp.read_text())["snapshots"]
        first_seen, first_rel = {}, {}
        for s in snaps:
            for n, (ok, nn) in s["stats"].items():
                first_seen.setdefault(n, s["batch"])
                if rel(ok, nn):
                    first_rel.setdefault(n, s["batch"])
        new = [n for n in parts if first_seen.get(n, 0) > 0]
        out["stream_parts_admitted_before_last_batch"] = len(new)
        out["stream_parts_ever_reliable_during_stream"] = sum(n in first_rel for n in new)
        out["batches_from_admission_to_reliable"] = dict(collections.Counter(first_rel[n] - first_seen[n] for n in new if n in first_rel))
    print(json.dumps(out, indent=1))
    return out


def _price(rows: list) -> tuple[float, float]:
    import numpy as np
    X = np.array([[r["usage"]["prompt"], r["usage"]["completion"]] for r in rows], float)
    y = np.array([r["usage"]["usd"] for r in rows], float)
    a_, b_ = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(a_), float(b_)


def cmd_fallback(a) -> dict:
    T, S = tasks(), sel()
    from item4_fallback import calls_by_task
    recs = {r["tid"]: r for r in jsonl("pe_online.jsonl")}
    ref = {r["tid"]: r for r in jsonl("stream_ref_fresh.jsonl")}
    fb = [t for t, r in recs.items() if r["path"] == "full"]
    by_e, meta_e = calls_by_task("ca100_pe_online_full", fb)
    by_m, meta_m = calls_by_task("ca100_stream_ref_fresh", list(ref))
    pe_rows = [r for t in by_e for r in by_e[t]]
    rf_rows = [r for t in by_m for r in by_m[t]]
    pin, pout = _price(pe_rows + rf_rows)
    both = [t for t in fb if t in ref]
    acc = lambda r: sum(r["right"]) / 10  # noqa: E731
    low = {t: v for t, v in json.loads((OUT / "item7_failure.json").read_text())["rows"].items()} if (OUT / "item7_failure.json").exists() else {}
    out = {"engine_fallback_calls": meta_e, "memoryless_ref_calls": meta_m,
           "price_per_token_fit": {"prompt": pin, "completion": pout},
           "mean_prompt_tokens_engine_fallback": round(sum(r["usage"]["prompt"] for r in pe_rows) / len(pe_rows)),
           "mean_prompt_tokens_memoryless": round(sum(r["usage"]["prompt"] for r in rf_rows) / len(rf_rows)),
           "mean_completion_tokens_engine_fallback": round(sum(r["usage"]["completion"] for r in pe_rows) / len(pe_rows)),
           "mean_completion_tokens_memoryless": round(sum(r["usage"]["completion"] for r in rf_rows) / len(rf_rows)),
           "paired_fallback_tasks_in_ref": len(both)}
    if both:
        pe_full_usd = [sum(r["usage"]["usd"] for r in by_e.get(t, [])) for t in both]
        pe_low_usd = [low.get(t, {}).get("usd", 0.0) for t in both]
        out["paired"] = {
            "engine_usd_total_per_task": round(sum(recs[t]["usd"] for t in both) / len(both), 5),
            "engine_full_part_usd": round(sum(pe_full_usd) / len(both), 5),
            "engine_narrow_part_usd": round(sum(pe_low_usd) / len(both), 5),
            "memoryless_usd": round(sum(ref[t]["usd"] for t in both) / len(both), 5),
            "engine_full_calls": round(sum(len(by_e.get(t, [])) for t in both) / len(both), 2),
            "memoryless_calls": round(sum(ref[t]["calls"] for t in both) / len(both), 2),
            "engine_full_prompt_tokens_per_call": round(sum(r["usage"]["prompt"] for t in both for r in by_e.get(t, [])) / max(1, sum(len(by_e.get(t, [])) for t in both))),
            "memoryless_prompt_tokens_per_call": round(sum(r["usage"]["prompt"] for t in both for r in by_m.get(t, [])) / max(1, sum(len(by_m.get(t, [])) for t in both))),
            "engine_acc": round(sum(acc(recs[t]) for t in both) / len(both), 3),
            "memoryless_acc": round(sum(acc(ref[t]) for t in both) / len(both), 3)}
        extra_prompt = out["paired"]["engine_full_prompt_tokens_per_call"] - out["paired"]["memoryless_prompt_tokens_per_call"]
        out["paired"]["usd_per_task_from_extra_test_inputs_in_prompt"] = round(extra_prompt * pin * out["paired"]["engine_full_calls"], 5)
    print(json.dumps(out, indent=1))
    return out


def cmd_leakage(a) -> dict:
    T, S, A = tasks(), sel(), alts()
    js = lambda g: json.dumps(g, separators=(",", ":"))  # noqa: E731
    out = {}
    alt_test_in = alt_test_pair = alt_main = 0
    n_alt_pairs = 0
    for t, sets in A.items():
        test_in = {js(x) for x, _ in T[t]["test"]}
        test_pair = {js([x, y]) for x, y in T[t]["test"]}
        main = {js([x, y]) for x, y in T[t]["train"]}
        for s in sets:
            for x, y in s:
                n_alt_pairs += 1
                alt_test_in += js(x) in test_in
                alt_test_pair += js([x, y]) in test_pair
                alt_main += js([x, y]) in main
    out["alt_sets"] = {"tasks": len(A), "alt_pairs": n_alt_pairs, "alt_input_equals_a_test_input": alt_test_in,
                       "alt_pair_equals_a_test_pair": alt_test_pair, "alt_pair_equals_a_main_demo": alt_main}
    # cross-task identical grids within the 262 selected tasks (a test pair of one task as a demo of another)
    ids = list(dict.fromkeys(S["exp"] + S["held_B"] + S["held_C"] + S["stream"]))
    demo_pairs = collections.defaultdict(set)
    demo_inputs = collections.defaultdict(set)
    for t in ids:
        for x, y in T[t]["train"]:
            demo_pairs[js([x, y])].add(t)
            demo_inputs[js(x)].add(t)
        for s in A.get(t, []):
            for x, y in s:
                demo_pairs[js([x, y])].add(t + "#alt")
    cross_pair = cross_in = 0
    ex = []
    for t in ids:
        for x, y in T[t]["test"]:
            o = {u for u in demo_pairs.get(js([x, y]), set()) if not u.startswith(t)}
            cross_pair += bool(o)
            if o and len(ex) < 5:
                ex.append([t, sorted(o)[:3]])
            cross_in += bool({u for u in demo_inputs.get(js(x), set()) if u != t})
    out["cross_task"] = {"test_pairs": 10 * len(ids), "test_pair_is_demo_pair_of_another_task": cross_pair,
                         "test_input_is_demo_input_of_another_task": cross_in, "examples": ex,
                         "demo_input_shared_by_2+_tasks": sum(len(v) > 1 for v in demo_inputs.values())}
    # task ids / concept names in any prompt of the part-engine runs
    concepts = sorted({T[t]["concept"] for t in T})
    hits = collections.Counter()
    nprompts = 0
    for d in sorted(CA.glob("ca100_pe*")):
        f = d / "calls.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            txt = " ".join(m["content"] for m in r["messages"])
            nprompts += 1
            for c in concepts:
                if re.search(rf"\b{c}\d*\b", txt):
                    hits[c] += 1
            for k in ("selector", "layout", "concept"):
                if k in txt:
                    hits["word:" + k] += 1
    out["prompts"] = {"scanned": nprompts, "concept_or_metadata_mentions": dict(hits)}
    # code paths that read test outputs or metadata
    src_dir = OUT.parent  # unused; read the code
    import swm2.cl as cl
    from pathlib import Path
    code_hits = {}
    for f in sorted(Path(cl.__file__).parent.glob("*.py")):
        s = f.read_text()
        for pat in ("\"concept\"", "\"selector\"", "\"layout\"", "\"action\"]", "[\"test\"]"):
            if pat in s:
                code_hits.setdefault(f.name, []).append(pat)
    drv = Path(__file__).resolve().parents[2] / "conceptarc" / "ca100.py"
    s = drv.read_text()
    code_hits["ca100.py test-output reads (line numbers)"] = [i + 1 for i, ln in enumerate(s.splitlines()) if re.search(r"for _, y in t\[\"test\"\]|\(_, y\) in zip\(outs, t\[\"test\"\]\)|in t\[\"test\"\]\]", ln) and "x for x, _" not in ln]
    out["code"] = code_hits
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sandbox", "concur", "hashseed", "deps", "stale", "fallback", "leakage", "all"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--nprog", type=int, default=120)
    ap.add_argument("--workers", type=int, nargs="+", default=[8])
    a = ap.parse_args()
    cmds = ["hashseed", "deps", "leakage", "fallback", "sandbox", "stale", "concur"] if a.cmd == "all" else [a.cmd]
    res = {}
    p = OUT / "item8_engineering.json"
    if p.exists():
        res = json.loads(p.read_text())
    for c in cmds:
        res[c] = globals()["cmd_" + c](a)
        save("item8_engineering.json", res)


if __name__ == "__main__":
    main()
