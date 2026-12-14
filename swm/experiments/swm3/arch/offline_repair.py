"""experiments/swm3/arch/offline_repair.py --db-pre DB --db-post DB [--split 20] [--budget 12] [--json OUT] TRACE_GLOB...

OFFLINE go/no-go for the counterfactual repair search (round 8), zero model calls. For every recorded WRONG final
result whose feedback states the correct value, the request's last successful query is re-run under each reading
``swm2.clb.repair.variants`` generates from that query and the live schema (field names and types, as a profile
would collect them), in the generator's order. Counted: wrong answers with a stated value; those for which a
reading reproduces the value within the probe budget / at all; the rank of the first reproducing reading; how many
readings reproduce it (competing hypotheses); the winning kinds; and a control -- how often a reading "reproduces"
the value of an already CORRECT answer's query when that query is perturbed (must stay the unperturbed query's value:
a reading that changes nothing is not informative and is not counted as a repair). Counts only.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sqlite3
import time
from pathlib import Path

from swm2.clb.repair import variants
from swm2.clb.semantic import SqlInterface, same_value

IF = SqlInterface()


def run_sql(db: sqlite3.Connection, sql: str, limit_s: float = 10.0):
    end = time.monotonic() + limit_s
    db.set_progress_handler(lambda: 1 if time.monotonic() > end else 0, 10000)
    try:
        return db.execute(sql.strip().rstrip(";")).fetchmany(2)
    except Exception:  # noqa: BLE001
        return None
    finally:
        db.set_progress_handler(None, 0)


def schema_of(db: sqlite3.Connection) -> dict[str, dict[str, str]]:
    out = {}
    for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        out[name] = {r[1]: r[2] for r in db.execute(f'PRAGMA table_info("{name}")')}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-pre", required=True)
    ap.add_argument("--db-post", required=True)
    ap.add_argument("--split", type=int, default=20)
    ap.add_argument("--budget", type=int, default=12)
    ap.add_argument("--max", type=int, default=80)
    ap.add_argument("--schedules", default="default,dev_holdout,arch_dev_")
    ap.add_argument("--json", default="")
    ap.add_argument("traces", nargs="+")
    a = ap.parse_args()
    dbs = {"pre": sqlite3.connect(f"file:{a.db_pre}?mode=ro", uri=True), "post": sqlite3.connect(f"file:{a.db_post}?mode=ro", uri=True)}
    sch = {k: schema_of(d) for k, d in dbs.items()}
    cache: dict[tuple, bool | None] = {}
    tot = {"runs": 0, "wrong": 0, "value_stated": 0, "with_query": 0, "already_in_result": 0, "found_in_budget": 0, "found_at_all": 0,
           "none_reproduces": 0, "competing_2plus": 0, "space_mean": 0.0}
    ranks, kinds = [], {}
    stage_ct = {"pre": dict(n=0, budget=0, any=0), "post": dict(n=0, budget=0, any=0)}
    files = sorted({f for g in a.traces for f in glob.glob(g, recursive=True)})
    for f in files:
        try:
            r = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        sched = r.get("schedule")
        sched = str(sched if isinstance(sched, str) else "")
        if "database" not in f or (sched and not any(sched.startswith(x) for x in a.schedules.split(","))):
            continue
        outs = {o["instance_id"]: o for o in r.get("instance_outcomes") or []}
        if not outs:
            continue
        tot["runs"] += 1
        order, by = [], {}
        for it in r["interactions"]:
            i = it["query"]["instance_id"]
            if i not in by:
                order.append(i)
            by.setdefault(i, []).append(it)
        drift = len(order) > a.split and "dev" not in sched
        for n, i in enumerate(order):
            if i not in outs or outs[i]["success"]:
                continue
            tot["wrong"] += 1
            stage = "post" if drift and n >= a.split else "pre"
            fb = str(by[i][-1]["observation"].get("content") or "")
            m = re.search(r"[Cc]orrect answer(?: was)?:\s*(.+)", fb)
            if not m:
                continue
            want = m.group(1).strip().splitlines()[0]
            tot["value_stated"] += 1
            q = None
            for it in by[i]:
                act = it["response"]["action"]
                at = IF.action_text(act) if isinstance(act, dict) else None
                if at and "ERROR" not in str(it["observation"].get("content"))[:400]:
                    q = at[1]
            if q is None:
                continue
            tot["with_query"] += 1
            stage_ct[stage]["n"] += 1
            base = run_sql(dbs[stage], q)
            if base and any(same_value(c, want, rel=0.01) for c in base[0] if c is not None):
                tot["already_in_result"] += 1     # the value was in the result; the answer was read off wrongly
                continue
            vs = variants(q, sch[stage])[: a.max]
            tot["space_mean"] += len(vs)
            hits = []
            for k, v in enumerate(vs):
                sql = IF.apply(v["action"], sorted(v["shadow"].items()))[0] if v["shadow"] else v["action"]
                key = (stage, sql)
                if key not in cache:
                    rows = run_sql(dbs[stage], sql, 6.0)
                    cache[key] = rows[0] if rows else None
                row = cache[key]
                if row and any(same_value(c, want, rel=0.01) for c in row if c is not None):
                    hits.append((k, v["kind"]))
            if hits:
                tot["found_at_all"] += 1
                stage_ct[stage]["any"] += 1
                ranks.append(hits[0][0] + 1)
                kinds[hits[0][1]] = kinds.get(hits[0][1], 0) + 1
                if hits[0][0] < a.budget:
                    tot["found_in_budget"] += 1
                    stage_ct[stage]["budget"] += 1
                tot["competing_2plus"] += len(hits) >= 2
            else:
                tot["none_reproduces"] += 1
    searched = tot["with_query"] - tot["already_in_result"]
    tot["space_mean"] = round(tot["space_mean"] / max(1, searched), 1)
    ranks.sort()
    out = {"total": tot, "searched": searched, "by_stage": stage_ct, "first_hit_rank": {"median": ranks[len(ranks) // 2] if ranks else None,
           "within_4": sum(r <= 4 for r in ranks), "within_12": sum(r <= 12 for r in ranks), "within_30": sum(r <= 30 for r in ranks)},
           "winning_kinds": kinds, "budget": a.budget}
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
