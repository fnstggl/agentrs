"""experiments/swm3/arch/repair_report.py --db-pre DB --db-post DB [--split 20] [--batch 12] [--json OUT] [--label NAME=GLOB ...] TRACE_GLOB...

Zero-model-call read-out of the BATCHED counterfactual repair search (round 8) over recorded runs; also the per-run
report of a confirmation (run it once per arm with --label). For every recorded wrong answer whose feedback states
the correct value, in stream order per run and exactly as the live system does it (``swm2.clb.repair``): the stated
value is looked for in the final query's result (mis-read class); otherwise ONE probe query that runs the final
query under the first ``--batch`` readings is executed against the database of that stage (10 s limit, as the
environment's) and the reproducing readings are counted (one = repaired, several = competing hypotheses, none =
unrepaired). Counted over all runs: errors by class and by half; probe time; and the REPEAT RATE -- of the wrong
answers with an identified cause (a reproducing reading, or a mis-read class), how many repeat a cause already
identified earlier in the same run. Also how often the mis-read holds would fire on right and on wrong answers.
For runs of an arm that ran the search live, the system's own log is summed from the artifacts. Counts only.
"""
from __future__ import annotations

import argparse
import glob
import json
import sqlite3
import statistics as st
import time
from pathlib import Path

from swm2.clb import repair as R
from swm2.clb.semantic import SqlInterface, same_value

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
        return f"ERROR: {'query exceeded timeout' if 'interrupt' in str(e).lower() else e}", time.monotonic() - t0
    finally:
        db.set_progress_handler(None, 0)
    if not rows:
        return "(no results)", time.monotonic() - t0
    srows = [["NULL" if v is None else " ".join(str(v).split()) for v in r] for r in rows]
    return "\n".join([" | ".join(cols), "-+-".join("-" * max(1, len(c)) for c in cols), *(" | ".join(r) for r in srows)]), time.monotonic() - t0


def world(db: sqlite3.Connection) -> tuple[dict, dict]:
    schema = R.parse_schema(run_sql(db, R.SCHEMA_SQL)[0])
    prof: dict = {}
    ents = sorted(schema)
    for i in range(0, len(ents), 4):
        prof.update(R.parse_profile(run_sql(db, R.profile_sql(ents[i:i + 4], schema), 60.0)[0], ents[i:i + 4], schema))
    return schema, prof


def one_set(files: list[str], dbs: dict, worlds: dict, a: argparse.Namespace) -> dict:
    tot = {"runs": 0, "requests": 0, "wrong": 0, "wrong_first_half": 0, "wrong_second_half": 0, "value_stated": 0,
           "misread": 0, "searched": 0, "repaired_unique": 0, "competing": 0, "weak_single": 0, "none_reproduces": 0,
           "no_reading_to_try": 0, "probe_error": 0, "probe_timeout": 0, "second_batch_would_hit": 0,
           "explained": 0, "explained_repeats": 0, "queries": 0, "reward": 0.0}
    mis, kinds, times, sizes = {}, {}, [], []
    hold = {c: {"fires_on_right": 0, "fires_on_wrong": 0, "fires_on_same_misread": 0} for c in ("not_in_result", "wrong_row", "wrong_column", "wrong_cell", "format")}
    live = {}
    for f in files:
        try:
            r = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        outs = {o["instance_id"]: o for o in r.get("instance_outcomes") or []}
        sched = str(r.get("schedule") if isinstance(r.get("schedule"), str) else "")
        if not outs or "database" not in f or (a.schedules and sched and not any(sched.startswith(x) for x in a.schedules.split(","))):
            continue
        tot["runs"] += 1
        order, by = [], {}
        for it in r["interactions"]:
            i = it["query"]["instance_id"]
            if i not in by:
                order.append(i)
            by.setdefault(i, []).append(it)
        seen_causes: set = set()
        seen_mis: dict = {}
        half = len(order) / 2
        for n, i in enumerate(order):
            if i not in outs:
                continue
            tot["requests"] += 1
            tot["reward"] += float(outs[i].get("reward") or 0.0)
            tot["queries"] += int((outs[i].get("metadata") or {}).get("num_queries") or 0)
            stage = "post" if (a.split and n >= a.split) else "pre"
            ok = bool(outs[i]["success"])
            q = obs = None
            for it in by[i]:
                act = it["response"]["action"]
                at = IF.action_text(act) if isinstance(act, dict) else None
                if at and not (it["response"].get("metadata") or {}).get("probe") and "ERROR" not in str(it["observation"].get("content"))[:400]:
                    q, obs = at[1], str(it["observation"].get("content"))
            ans = str(list(by[i][-1]["response"]["action"].values())[-1]) if isinstance(by[i][-1]["response"]["action"], dict) else ""
            tab = R.parse_table(obs) if obs else None
            for c, m in seen_mis.items():           # would the mis-read hold fire here?
                if tab and tab[1] and R.misread_risk(c, ans, tab[0], tab[1], m):
                    hold[c]["fires_on_right" if ok else "fires_on_wrong"] += 1
            if ok:
                continue
            tot["wrong"] += 1
            tot["wrong_first_half" if n < half else "wrong_second_half"] += 1
            want = R.stated_value(str(by[i][-1]["observation"].get("content") or ""))
            if want is None or q is None:
                continue
            tot["value_stated"] += 1
            cols, rows = tab if tab else ([], [])
            cls = R.classify_misread(ans, want, cols, rows) if rows else None
            if cls is not None:
                tot["misread"] += 1
                mis[cls] = mis.get(cls, 0) + 1
                tot["explained"] += 1
                tot["explained_repeats"] += ("misread", cls) in seen_causes
                seen_causes.add(("misread", cls))
                if cls in seen_mis and tab and R.misread_risk(cls, ans, cols, rows, seen_mis[cls]):
                    hold[cls]["fires_on_same_misread"] += 1
                dec = len(want.partition(".")[2]) if R._f(want) is not None else None
                seen_mis[cls] = {"t": n, "class": cls, "dec": dec, "rounding": bool(dec is not None and len(ans.strip().partition(".")[2]) > dec),
                                 "decorated": bool(R._f(R._norm(ans)) is not None and R._f(ans.strip()) is None)}
                continue
            tot["searched"] += 1
            schema, prof = worlds[stage]
            base_obs, dt = run_sql(dbs[stage], q, a.limit)
            bt = R.parse_table(base_obs)
            vs = R.variants(q, schema, profile=prof)
            nb = a.batch if a.full_batch else R.batch_size(dt, a.batch)
            items = vs[:nb]
            if not items:
                tot["no_reading_to_try"] += 1
                continue
            sizes.append(len(items))
            sql, ids = R.batch_sql(IF, items, (bt[0] if bt else cols), [])
            o, bdt = run_sql(dbs[stage], sql, a.limit)
            times.append(bdt)
            vals, err = R.read_batch(o, ids)
            if err:
                tot["probe_timeout" if "timeout" in err else "probe_error"] += 1
                continue
            hits = R.prune([v for k, v in zip(ids, items) if k in vals and R.hit(vals[k], want)])
            if not hits:
                tot["none_reproduces"] += 1
                rest = vs[nb:nb + a.batch]
                if rest and not a.no_second:
                    sql2, ids2 = R.batch_sql(IF, rest, (bt[0] if bt else cols), [])
                    v2, e2 = R.read_batch(run_sql(dbs[stage], sql2)[0], ids2)
                    tot["second_batch_would_hit"] += any(k in v2 and R.hit(v2[k], want) for k in ids2)
                continue
            if len(hits) == 1 and not R.weak(want):
                tot["repaired_unique"] += 1
                kinds[hits[0]["kind"]] = kinds.get(hits[0]["kind"], 0) + 1
            elif len(hits) == 1:
                tot["weak_single"] += 1
            else:
                tot["competing"] += 1
            causes = {("reading", stage, h["what"]) for h in hits}
            tot["explained"] += 1
            tot["explained_repeats"] += bool(causes & seen_causes)
            seen_causes |= causes
        for art in glob.glob(str(Path(f).parent / "artifacts" / "run_0000" / "artifacts.json")):
            try:
                rep = ((json.load(open(art)).get("stores") or {}).get("sem") or {}).get("rep")
            except Exception:  # noqa: BLE001
                rep = None
            if rep:
                live["runs"] = live.get("runs", 0) + 1
                for k, v in rep["probes"].items():
                    live[f"probes_{k}"] = live.get(f"probes_{k}", 0) + v
                for x in rep["log"]:
                    key = x["class"] + (":" + x["misread"] if x.get("misread") else "") + (":" + x["kind"] if x.get("kind") and x["class"] == "repaired" else "")
                    live[key] = live.get(key, 0) + 1
                    if x["class"] == "unrepaired":
                        live["why: " + x["why"]] = live.get("why: " + x["why"], 0) + 1
                live["readings_adopted"] = live.get("readings_adopted", 0) + len(rep.get("readings", []))
                live["readings_graded_confirmed"] = live.get("readings_graded_confirmed", 0) + sum(1 for x in rep.get("readings", []) for _, b in x["uses"] if b)
                live["readings_graded_rejected"] = live.get("readings_graded_rejected", 0) + sum(1 for x in rep.get("readings", []) for _, b in x["uses"] if not b)
                live["candidates_shown"] = live.get("candidates_shown", 0) + len(rep.get("candidates", []))
                live["misread_holds"] = live.get("misread_holds", 0) + len(rep.get("holds", []))
    n = max(1, tot["requests"])
    tot["reward"] = round(tot["reward"] / n, 4)
    tot["queries_per_question"] = round(tot.pop("queries") / n, 3)
    return {"total": tot, "misread_classes": mis, "repaired_kinds": kinds,
            "repeat_rate": round(tot["explained_repeats"] / max(1, tot["explained"]), 3),
            "batch": {"size_median": st.median(sizes) if sizes else None, "seconds_median": round(st.median(times), 3) if times else None,
                      "seconds_max": round(max(times), 2) if times else None},
            "misread_hold_would_fire": hold, "live": live}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-pre", required=True)
    ap.add_argument("--db-post", default="")
    ap.add_argument("--split", type=int, default=20)
    ap.add_argument("--batch", type=int, default=R.BATCH)
    ap.add_argument("--json", default="")
    ap.add_argument("--no-second", action="store_true")
    ap.add_argument("--limit", type=float, default=10.0, help="seconds per replayed query (the environment's limit is 10)")
    ap.add_argument("--full-batch", action="store_true", help="always the full batch (a replay on a loaded machine: do not size by time)")
    ap.add_argument("--schedules", default="default,dev_holdout,arch_dev_")
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("traces", nargs="*")
    a = ap.parse_args()
    dbs = {"pre": sqlite3.connect(f"file:{a.db_pre}?mode=ro", uri=True)}
    dbs["post"] = sqlite3.connect(f"file:{a.db_post}?mode=ro", uri=True) if a.db_post else dbs["pre"]
    worlds = {k: world(d) for k, d in dbs.items()}
    sets = [("all", a.traces)] if a.traces else []
    sets += [(x.split("=", 1)[0], [x.split("=", 1)[1]]) for x in a.label]
    out = {}
    for name, globs in sets:
        files = sorted({f for g in globs for f in glob.glob(g, recursive=True)})
        out[name] = one_set(files, dbs, worlds, a)
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
