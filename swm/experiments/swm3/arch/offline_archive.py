"""experiments/swm3/arch/offline_archive.py --db-pre DB --db-post DB [--solve] [--ref FILE ...] [--store FILE] [--json OUT] TRACE_GLOB...

OFFLINE go/no-go for the verified solution archive (round 9; ``swm2.clb.archive``) on recorded runs. No executor
call. Three read-outs, counts only:

 (c) SCALAR RULE (zero model calls): for every graded request, the shape of its last successful query's result. For
     wrong answers: the stated value IS the single cell (the system submitting the cell would have been right); the
     stated value stands in a larger result (a hold for a one-cell query could help); for right answers: how many
     would be held (a larger result) -- the price of the rule.
 (a) SOLVER (``--solve``; learner calls only): per run, in stream order, the archive is built as the live system
     would build it -- a right answer contributes its own final query when that returns exactly the accepted value;
     for a wrong answer the solver gets ``ROUNDS`` rounds of up to ``CANDS`` candidates, each run here against the
     database of that stage with the environment's 10 s limit and compared with the stated value, the mismatch
     returned. Counted: solved within k rounds, probes this would have cost live (one batch per round and request,
     split by time, one more after an error), refused candidates. With ``--carry``: at the change, the verified
     queries are re-run on the changed database (survive / broken) and up to CARRY_MAX broken ones are re-derived.
 (b) EXEMPLAR COVERAGE (``--ref``: the benchmark's own question files with reference queries; read here for
     SCORING only, never by the system; needs a store written by (a)): for each request, given the archive as it
     stood before it, do the retrieved worked examples read the same (entity, field) pairs and use the same kinds
     of transformation as the request's reference solution.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sqlite3
import time
from pathlib import Path

from swm2.clb import archive as A
from swm2.clb.repair import SCHEMA_SQL, parse_schema, stated_value
from swm2.clb.semantic import SqlInterface, same_value, sql_idents

IF = SqlInterface()


def run_sql(db: sqlite3.Connection, sql: str, limit_s: float = 10.0) -> tuple[str, float]:
    """The result rendered as the environment renders it (first 50 rows), and the seconds it took."""
    end = time.monotonic() + limit_s
    t0 = time.monotonic()
    db.set_progress_handler(lambda: 1 if time.monotonic() > end else 0, 1000)
    try:
        cur = db.execute(sql.strip().rstrip(";"))
        rows = cur.fetchmany(51)[:50]
        cols = [d[0] for d in cur.description] if cur.description else []
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {'query exceeded 10s timeout' if 'interrupt' in str(e).lower() else e}", time.monotonic() - t0
    finally:
        db.set_progress_handler(None, 0)
    if not rows:
        return "(no results)", time.monotonic() - t0
    srows = [["NULL" if v is None else " ".join(str(v).split()) for v in r] for r in rows]
    return "\n".join([" | ".join(cols), "-+-".join("-" * max(1, len(c)) for c in cols), *(" | ".join(r) for r in srows)]), time.monotonic() - t0


def load(f: str, schedules: tuple[str, ...]) -> list[dict] | None:
    try:
        r = json.load(open(f))
    except Exception:  # noqa: BLE001
        return None
    sched = r.get("schedule")
    sched = str(sched if isinstance(sched, str) else "")
    outs = {o["instance_id"]: o for o in r.get("instance_outcomes") or []}
    if "database" not in f or not outs or (sched and not any(sched.startswith(x) for x in schedules)):
        return None
    order, by = [], {}
    for it in r["interactions"]:
        i = it["query"]["instance_id"]
        if i not in by:
            order.append(i)
        by.setdefault(i, []).append(it)
    out = []
    for n, i in enumerate(order):
        if i not in outs:
            continue
        its = by[i]
        steps = [{"action": it["response"]["action"], "obs": str(it["observation"].get("content") or "")} for it in its
                 if isinstance(it["response"].get("action"), dict)]
        fb = steps[-1]["obs"] if steps else ""
        out.append({"n": n, "request": its[0]["query"]["prompt"], "steps": steps[:-1], "answer": str(list(steps[-1]["action"].values())[-1]) if steps else "",
                    "ok": bool(outs[i]["success"]), "feedback": fb, "sched": sched, "probe": sum(1 for it in its if (it["response"].get("metadata") or {}).get("probe"))})
    return out


def last_query(steps: list[dict]) -> dict | None:
    q = None
    for s in steps:
        at = IF.action_text(s["action"])
        if at and "ERROR" not in s["obs"][:400]:
            q = {"sql": A.clean_sql(at[1]), "obs": s["obs"]}
    return q


def loose(cell: str, want: str) -> bool:
    return same_value(cell, want, rel=0.01)


# ---------------------------------------------------------------------------------------------- (c)
def scalar_part(runs: dict[str, list[dict]]) -> dict:
    c = dict(runs=len(runs), requests=0, right=0, wrong=0, wrong_value_stated=0,
             right_one_cell=0, right_one_cell_is_answer=0, right_larger_result=0, right_no_query=0,
             wrong_one_cell=0, wrong_one_cell_is_stated=0, wrong_larger_result=0, wrong_larger_with_stated=0, wrong_no_query=0,
             wrong_one_cell_not_stated=0)
    for inst in runs.values():
        for x in inst:
            c["requests"] += 1
            q = last_query(x["steps"])
            rows, cols, cells = A.cells_of(q["obs"]) if q else (0, 0, [])
            if x["ok"]:
                c["right"] += 1
                if not q or not cells:
                    c["right_no_query"] += 1
                elif rows == 1 and cols == 1:
                    c["right_one_cell"] += 1
                    c["right_one_cell_is_answer"] += loose(cells[0], x["answer"])
                else:
                    c["right_larger_result"] += 1
                continue
            c["wrong"] += 1
            want = stated_value(x["feedback"])
            if not want:
                continue
            c["wrong_value_stated"] += 1
            if not q or not cells:
                c["wrong_no_query"] += 1
            elif rows == 1 and cols == 1:
                c["wrong_one_cell"] += 1
                if loose(cells[0], want):
                    c["wrong_one_cell_is_stated"] += 1
                else:
                    c["wrong_one_cell_not_stated"] += 1
            else:
                c["wrong_larger_result"] += 1
                c["wrong_larger_with_stated"] += any(loose(v, want) for v in cells)
    return c


# ---------------------------------------------------------------------------------------------- (a)
def run_candidate(db: sqlite3.Connection, sql: str) -> tuple[tuple[int, str] | None, str, float]:
    obs, dt = run_sql(db, A.batch_sql([("c0", sql)]))
    vals, err = A.read_batch(obs, ["c0"])
    return vals.get("c0"), err, dt


def solve_run(inst: list[dict], dbs: dict, schemas: dict, llm, split: int, carry: bool, log) -> tuple[list[dict], dict]:
    """The archive of one recorded run, built in stream order. Returns the tests (private) and counts."""
    tests: list[dict] = []
    ct = dict(wrong_stated=0, solved_r1=0, solved_r2=0, solved_r3=0, unsolved=0, solved_weak=0, solver_calls=0, candidates=0,
              refused=0, errors=0, timeouts=0, probes=0, right=0, right_own_query=0, right_derived=0, right_derived_reproduces=0, cost=0.0,
              change_rerun=0, change_survive=0, change_broken_static=0, change_broken_run=0, carried=0, carried_resolved=0,
              carry_probes=0, carry_calls=0)
    drift = len(inst) > split and "dev" not in inst[0]["sched"]
    reqs = [x["request"] for x in inst]

    def rounds(t: dict, stage: str, examples: list[dict]) -> None:
        for r in range(1, A.ROUNDS + 1):
            ex = [e for _, e in A.rank(t["q"], examples, tests)[:3]]
            try:
                cands, usage = A.solve_call(llm, A.schema_text(schemas[stage]), ex, [t])
            except Exception as e:  # noqa: BLE001
                log(f"solver error {type(e).__name__}: {str(e)[:120]}")
                if type(e).__name__ == "BudgetExceeded":
                    raise
                continue
            ct["carry_calls" if t.get("carried") else "solver_calls"] += 1
            ct["cost"] += usage.cost_usd
            t["rounds"] = r
            secs, err_seen, ran = 0.0, False, 0
            for c in cands.get(t["id"], []):
                if c["sql"] in [y["sql"] for y in t["tries"]]:
                    continue
                ct["candidates"] += 1
                why = A.lint(c["sql"], t["value"], t["q"], schemas[stage])
                if why:
                    ct["refused"] += 1
                    t["tries"].append({"sql": c["sql"], "got": "REFUSED: " + why})
                    continue
                val, err, dt = run_candidate(dbs[stage], c["sql"])
                secs += dt
                ran += 1
                if val is None:
                    ct["timeouts" if "timeout" in err else "errors"] += 1
                    err_seen = True
                    t["tries"].append({"sql": c["sql"], "got": "ERROR: " + err[-200:]})
                    continue
                ok, got = A.verdict_of(val[0], val[1], t["value"])
                t["tries"].append({"sql": c["sql"], "got": got})
                if ok and t["status"] != "solved":
                    t.update(status="solved", sql=c["sql"], weak=A.weak(t["value"]), round=r, reading=c.get("reading", ""))
            if ran:
                ct["carry_probes" if t.get("carried") else "probes"] += max(1, int(secs // A.BATCH_S) + 1) + (1 if err_seen and ran > 1 else 0)
            if t["status"] == "solved":
                return
        t["status"] = "closed"

    for x in inst:
        stage = "post" if drift and x["n"] >= split else "pre"
        if drift and x["n"] == split:                       # the change: re-run what is verified
            gone = ({e.lower() for e in schemas["pre"]} | {c.lower() for f in schemas["pre"].values() for c in f}) - (
                {e.lower() for e in schemas["post"]} | {c.lower() for f in schemas["post"].values() for c in f})
            broken = []
            for t in tests:
                if t["status"] != "solved":
                    continue
                ct["change_rerun"] += 1
                if gone & sql_idents(t["sql"]):
                    ct["change_broken_static"] += 1
                    broken.append((t, "it names what no longer exists"))
                    continue
                val, err, _ = run_candidate(dbs["post"], t["sql"])
                if val is not None and val[0] == 1 and A.agrees(val[1], t["value"]):
                    ct["change_survive"] += 1
                    t["vstage"] = "post"
                else:
                    ct["change_broken_run"] += 1
                    broken.append((t, err or f"it now returns {val[1] if val else 'nothing'}"))
            for k, (t, why) in enumerate(broken):
                t.update(old_sql=t["sql"], sql=None, broke=why, tries=[], rounds=0, status="closed")
                if carry and k < A.CARRY_MAX:
                    ct["carried"] += 1
                    t.update(status="open", carried=True)
                    rounds(t, "post", [e for e in tests if e["status"] == "solved" and e.get("vstage") == "post"])
                    if t["status"] == "solved":
                        ct["carried_resolved"] += 1
                        t.update(vstage="post", avail=split + t["round"])
        q = last_query(x["steps"])
        question = A.question_of(x["request"], [r for r in reqs if r is not x["request"]])
        value = x["answer"] if x["ok"] else stated_value(x["feedback"])
        if not value:
            continue
        t = {"id": x["n"] + 1, "t": x["n"] + 1, "stage": stage, "vstage": stage, "q": question, "value": str(value).strip(),
             "source": "accepted" if x["ok"] else "stated", "status": "open", "sql": None, "tries": [], "rounds": 0, "answer": x["answer"][:80]}
        if x["ok"]:
            ct["right"] += 1
            own = A.own_solution(q["sql"], q["obs"], value) if q else None
            if own is not None:
                ct["right_own_query"] += 1
                t.update(status="solved", sql=own[0], avail=x["n"] + 1, derived=own[1])
                if own[1]:                                   # offline only: does the derived one-cell query reproduce?
                    ct["right_derived"] += 1
                    val, _, _ = run_candidate(dbs[stage], own[0])
                    ct["right_derived_reproduces"] += bool(val is not None and val[0] == 1 and A.agrees(val[1], value))
            else:
                t["status"] = "closed"
            tests.append(t)
            continue
        ct["wrong_stated"] += 1
        t["steps"] = [{"action": s["action"], "obs": s["obs"][:1500]} for s in x["steps"] if IF.action_text(s["action"]) and "ERROR" not in s["obs"][:300]][-4:]
        tests.append(t)
        rounds(t, stage, [e for e in tests if e["status"] == "solved" and e.get("vstage") == stage and e is not t])
        t.pop("steps", None)
        if t["status"] == "solved":
            ct[f"solved_r{t['round']}"] += 1
            ct["solved_weak"] += bool(t.get("weak"))
            t["avail"] = x["n"] + t["round"]
        else:
            ct["unsolved"] += 1
        log(f"  request {x['n'] + 1}: {t['status']} after {t['rounds']} round(s)")
    return tests, ct


# ---------------------------------------------------------------------------------------------- (b)
_TRANSFORMS = {"scale": r"[*/]\s*1(?:0)+(?:\.0)?\b", "epoch": r"unixepoch", "datefn": r"\b(?:strftime|date|datetime|julianday)\s*\(",
               "substr": r"\b(?:substr|instr)\s*\(", "cast": r"\bcast\s*\(", "case_trim": r"\b(?:lower|upper|trim)\s*\(",
               "nulls": r"\bis\s+not\s+null\b|\bcoalesce\s*\(|\bnullif\s*\(", "positive": r">\s*0\b", "distinct": r"\bdistinct\b",
               "replace": r"\breplace\s*\(", "like": r"\blike\b", "round": r"\bround\s*\(", "in_list": r"\bin\s*\("}


def features(sql: str, schema: dict[str, dict[str, str]]) -> tuple[set[str], set[str]]:
    ids = sql_idents(sql)
    ents = {e for e in schema if e.lower() in ids}
    pairs = {f"{e}.{c}" for e in ents for c in schema[e] if c.lower() in ids}
    low = " ".join(sql.lower().split())
    return pairs, {k for k, p in _TRANSFORMS.items() if re.search(p, low)}


def coverage_part(store: dict[str, list[dict]], runs: dict[str, list[dict]], refs: dict[str, str], schemas: dict, split: int, ks=(1, 3, 4, 6, 99)) -> dict:
    out = {str(k): dict(requests=0, with_example=0, pairs_all=0, pairs_and_transforms_all=0, pair_share=0.0,
                        wrong=0, wrong_with_example=0, wrong_pairs_all=0, wrong_pairs_and_transforms_all=0,
                        second_half_of_stage=0, second_half_pairs_and_transforms_all=0) for k in ks}
    solved_same = dict(n=0, pairs_equal=0, transforms_equal=0, both=0)
    missing = 0
    for f, inst in runs.items():
        tests = store.get(f)
        if tests is None:
            continue
        by_t = {t["t"]: t for t in tests}
        for x in inst:
            ref = next((s for qtext, s in refs.items() if qtext in x["request"]), None)
            if ref is None:
                missing += 1
                continue
            stage = "post" if len(inst) > split and x["n"] >= split else "pre"
            need_p, need_t = features(ref, schemas[stage])
            me = by_t.get(x["n"] + 1)
            if me and me["status"] == "solved" and me["source"] == "stated" and me.get("sql") and not me.get("carried"):
                p, tr = features(me["sql"], schemas[stage])       # is the solver's reproducing query the reference reading?
                solved_same["n"] += 1
                solved_same["pairs_equal"] += p == need_p
                solved_same["transforms_equal"] += (tr - {"round", "cast"}) == (need_t - {"round", "cast"})
                solved_same["both"] += p == need_p and (tr - {"round", "cast"}) == (need_t - {"round", "cast"})
            if stage == "pre":      # as the archive stood before the change: the query each test had then
                avail = [{**t, "sql": t.get("old_sql") or t["sql"]} for t in tests if t["stage"] == "pre" and t["t"] != x["n"] + 1
                         and (t.get("old_sql") or (t["status"] == "solved" and t.get("sql"))) and t["t"] + (t.get("round", 1) - 1 if t["source"] == "stated" else 0) <= x["n"]]
            else:
                avail = [t for t in tests if t["status"] == "solved" and t.get("vstage") == "post" and t["t"] != x["n"] + 1
                         and (t.get("avail", 10 ** 6) <= x["n"] or (t["stage"] == "pre" and not t.get("carried")))]
            ranked = [t for sc, t in A.rank(A.question_of(x["request"], [y["request"] for y in inst if y is not x]), avail, tests) if sc > 0.02]
            pos = x["n"] % split if len(inst) > split else x["n"]
            for k in ks:
                c = out[str(k)]
                ex = ranked[:k]
                got_p, got_t = set(), set()
                for t in ex:
                    p, tr = features(t["sql"], schemas[stage])
                    got_p |= p
                    got_t |= tr
                full_p = bool(ex) and need_p <= got_p
                full = full_p and (need_t - {"round", "cast"}) <= got_t
                c["requests"] += 1
                c["with_example"] += bool(ex)
                c["pairs_all"] += full_p
                c["pairs_and_transforms_all"] += full
                c["pair_share"] += len(need_p & got_p) / max(1, len(need_p))
                if pos >= split // 2:
                    c["second_half_of_stage"] += 1
                    c["second_half_pairs_and_transforms_all"] += full
                if not x["ok"]:
                    c["wrong"] += 1
                    c["wrong_with_example"] += bool(ex)
                    c["wrong_pairs_all"] += full_p
                    c["wrong_pairs_and_transforms_all"] += full
    for c in out.values():
        c["pair_share"] = round(c["pair_share"] / max(1, c["requests"]), 3)
    return {"by_k": out, "solver_query_vs_reference": solved_same, "requests_without_reference": missing}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-pre", required=True)
    ap.add_argument("--db-post", required=True)
    ap.add_argument("--split", type=int, default=20)
    ap.add_argument("--schedules", default="default")
    ap.add_argument("--solve", action="store_true")
    ap.add_argument("--carry", action="store_true")
    ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--run-id", default="arch_r9off")
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--store", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("traces", nargs="+")
    a = ap.parse_args()
    dbs = {"pre": sqlite3.connect(f"file:{a.db_pre}?mode=ro", uri=True), "post": sqlite3.connect(f"file:{a.db_post}?mode=ro", uri=True)}
    schemas = {k: parse_schema(run_sql(d, SCHEMA_SQL)[0]) for k, d in dbs.items()}
    runs = {}
    for f in sorted({f for g in a.traces for f in glob.glob(g, recursive=True)}):
        inst = load(f, tuple(a.schedules.split(",")))
        if inst:
            runs[f] = inst
    out: dict = {"scalar": scalar_part(runs)}
    store: dict[str, list[dict]] = json.load(open(a.store)) if a.store and os.path.exists(a.store) else {}
    if a.solve:
        from swm2.clb.system import Retrying
        from swm2.llm_anthropic import AnthropicChat
        llm = Retrying(AnthropicChat("claude-haiku-5-5", run_id=a.run_id, run_cap_usd=a.cap, cache_last=True))
        tot: dict = {}
        for f, inst in runs.items():
            if f in store:
                continue
            print("run", len(store) + 1, "of", len(runs), flush=True)
            tests, ct = solve_run(inst, dbs, schemas, llm, a.split, a.carry, lambda s: print(s, flush=True))
            store[f] = tests
            store.setdefault("_counts", {})[f] = ct       # type: ignore[index]
            if a.store:
                Path(a.store).parent.mkdir(parents=True, exist_ok=True)
                Path(a.store).write_text(json.dumps(store))
    if store.get("_counts"):
        tot = {}
        for f, ct in store["_counts"].items():            # type: ignore[union-attr]
            if f in runs:
                for k, v in ct.items():
                    tot[k] = round(tot.get(k, 0) + v, 4)
        tot["runs"] = sum(1 for f in store["_counts"] if f in runs)   # type: ignore[union-attr]
        out["solver"] = tot
    if a.ref and store:
        refs = {}
        for rf in a.ref:
            for q in json.load(open(rf)):
                refs[q["question"]] = q["sql"]
        out["coverage"] = coverage_part(store, runs, refs, schemas, a.split)
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
