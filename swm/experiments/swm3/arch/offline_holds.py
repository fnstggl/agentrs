"""experiments/swm3/arch/offline_holds.py --layer LAYER.json --db-pre DB --db-post DB [--split 20] [--json OUT] TRACE_GLOB...

OFFLINE go/no-go for the semantic layer, zero model calls: recorded runs of an SQL task are read back and every
WRONG final result is tested against a reference layer (a private, git-ignored JSON written by hand for this
replay; the system never reads it):

  * hold: would the query hold have fired -- does a successful query of that request (any / the last one before the
    final result) read a raw field the layer replaces? Found with the system's own tokenizer
    (``swm2.clb.semantic.sql_idents``), exactly as the live hold does;
  * prevented: the request's LAST successful query is re-run unchanged on the live database with the raw entities
    shadowed by their canonical form under the raw names (a CTE named like the entity). If its first row now holds
    the value the feedback gave as correct, the agent's own action would have been right had the field been
    canonical. This is a LOWER bound: a query that already converted by hand breaks under the shadow, and a
    canonical layer also changes which queries get written.

The layer has two tiers: "probe" (what machine-checkable properties can establish: units, encodings) and "feedback"
(what only graded feedback can establish: which of two fields is current). Counts only are printed and written; no
query text, table or column name leaves this script. The stage of a request (before / after the environment's
change) is its stream position against ``--split``; runs on another database are skipped by ``--schedules``.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sqlite3
import time
from pathlib import Path

from swm2.clb.semantic import SqlInterface, same_value, sql_idents

IF = SqlInterface()


def run_sql(db: sqlite3.Connection, sql: str, limit_s: float = 10.0) -> list[tuple] | None:
    end = time.monotonic() + limit_s
    db.set_progress_handler(lambda: 1 if time.monotonic() > end else 0, 10000)
    try:
        return db.execute(sql.strip().rstrip(";")).fetchmany(3)
    except Exception:  # noqa: BLE001
        return None
    finally:
        db.set_progress_handler(None, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", required=True)
    ap.add_argument("--db-pre", required=True)
    ap.add_argument("--db-post", required=True)
    ap.add_argument("--split", type=int, default=20)
    ap.add_argument("--schedules", default="default,dev_holdout,arch_dev_")
    ap.add_argument("--json", default="")
    ap.add_argument("traces", nargs="+")
    a = ap.parse_args()
    layer = json.load(open(a.layer))
    dbs = {"pre": sqlite3.connect(f"file:{a.db_pre}?mode=ro", uri=True), "post": sqlite3.connect(f"file:{a.db_post}?mode=ro", uri=True)}
    files = sorted({f for g in a.traces for f in glob.glob(g, recursive=True)})
    tiers = ("probe", "feedback")
    tot = {"runs": 0, "instances": 0, "wrong": 0, "wrong_with_query": 0,
           **{f"hold_any_{t}": 0 for t in tiers}, **{f"hold_last_{t}": 0 for t in tiers},
           **{f"prevented_{t}": 0 for t in tiers}, "right": 0, "right_hold_last_probe": 0, "right_hold_last_feedback": 0}
    by_stage = {s: dict.fromkeys(tot, 0) for s in ("pre", "post")}
    groups: dict[str, dict[str, int]] = {}
    for f in files:
        try:
            r = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        sched = r.get("schedule")
        sched = str(sched if isinstance(sched, str) else ((r.get("task") or {}).get("params") or {}).get("schedule") or "")
        if "database" not in json.dumps(r.get("task") or {})[:4000] and "database" not in f:
            continue
        if sched and not any(sched.startswith(x) for x in a.schedules.split(",")):
            continue
        outs = {o["instance_id"]: o for o in r.get("instance_outcomes") or []}
        if not outs:
            continue
        order: list[str] = []
        by: dict[str, list[dict]] = {}
        for it in r["interactions"]:
            i = it["query"]["instance_id"]
            if i not in by:
                order.append(i)
            by.setdefault(i, []).append(it)
        drift = len(order) > a.split and "dev" not in sched
        g = groups.setdefault(Path(f).parts[-6] if len(Path(f).parts) > 6 else f, dict.fromkeys(tot, 0))
        tot["runs"] += 1
        g["runs"] += 1
        for n, i in enumerate(order):
            if i not in outs:
                continue
            stage = "post" if drift and n >= a.split else "pre"
            L = layer[stage]
            qs = []
            for it in by[i]:
                act = it["response"]["action"]
                at = IF.action_text(act) if isinstance(act, dict) else None
                if at and not re.search(r"\bERROR\b", str(it["observation"].get("content"))[:400]):
                    qs.append(at[1])
            fb = str(by[i][-1]["observation"].get("content") or "")
            m = re.search(r"Correct answer:\s*(.+)", fb)
            cells = [tot, by_stage[stage], g]
            for c in cells:
                c["instances"] += 1
            hid = {t: [tuple(x) for x in L["hidden"][t]] for t in tiers}
            hid["feedback"] = hid["probe"] + hid["feedback"]          # the feedback tier includes the probe tier

            def hits(q: str, t: str) -> bool:
                ids = sql_idents(q)
                return any(e in ids and fl in ids for e, fl in hid[t])
            if outs[i]["success"]:
                for c in cells:
                    c["right"] += 1
                    for t in tiers:
                        c[f"right_hold_last_{t}"] += bool(qs and hits(qs[-1], t))
                continue
            for c in cells:
                c["wrong"] += 1
                c["wrong_with_query"] += bool(qs)
            if not qs:
                continue
            for t in tiers:
                ha, hl = any(hits(q, t) for q in qs), hits(qs[-1], t)
                prevented = False
                if hl and m:
                    shadow = dict(L["shadow"]["probe"])
                    if t == "feedback":
                        shadow.update(L["shadow"]["feedback"])
                    sql, _ = IF.apply(qs[-1], sorted(shadow.items()))
                    rows = run_sql(dbs[stage], sql)
                    want = m.group(1).strip()
                    prevented = bool(rows) and any(same_value(cell, want, rel=0.01) for cell in rows[0] if cell is not None)
                for c in cells:
                    c[f"hold_any_{t}"] += ha
                    c[f"hold_last_{t}"] += hl
                    c[f"prevented_{t}"] += prevented
    out = {"total": tot, "by_stage": by_stage, "by_group": groups}
    print(json.dumps({"total": tot, "by_stage": by_stage}, indent=1))
    for k, g in sorted(groups.items()):
        print(f"{k}: runs {g['runs']} wrong {g['wrong']}/{g['instances']} | hold(last) probe {g['hold_last_probe']} feedback {g['hold_last_feedback']} | "
              f"prevented probe {g['prevented_probe']} feedback {g['prevented_feedback']}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
