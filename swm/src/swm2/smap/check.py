"""``python -m swm2.smap.check <map_dir>``: the independent "is this really a map" check. Exit 0 only if

1. the store holds a structural map (schema ``swm2.smap/1``; a predictor store, a text digest or an empty
   directory fails here) containing EVERY representation kind: visited resources / views, operations / controls with
   parameters, entity schemas, relationships, transitions with evidence, preconditions (value-flow or
   required-operation edges), failure modes; and
2. for at least one resource the map answers all six query kinds (where_am_i, how_to_reach, which_operation,
   what_happens, replan, describe) with something other than "unknown".
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .model import Event, SMap
from .query import QUERY_KINDS, MapQuery
from .store import load_map


def representation(m: SMap) -> dict[str, int]:
    ops = list(m["operations"].values())
    return {
        "resources_visited": sum(1 for r in m["resources"].values() if r["ev"]["n_for"] > 0),
        "operations_with_params": sum(1 for o in ops if o["params"] and o["ev"]["n_for"] > 0),
        "entity_schemas": sum(1 for e in m["entities"].values() if e["fields"]),
        "relationships": len(m["relations"]),
        "transitions_with_evidence": sum(1 for t in m["transitions"].values() if t["ev"]["n_for"] > 0 and t["ev"]["refs"]),
        "preconditions": sum(1 for o in ops for p in o["params"].values() if p.get("sources")) +
        sum(len(o.get("requires_ops", {})) for o in ops),
        "failure_modes": sum(len(o["failures"]) for o in ops),
    }


def six_queries(m: SMap, rid: str) -> dict[str, bool]:
    q = MapQuery(m)
    r = m["resources"][rid]
    ops = [o for o in m.ops_of(rid) if m["operations"][o]["ev"]["n_for"] > 0]
    out = dict.fromkeys(QUERY_KINDS, False)
    out["where_am_i"] = bool(q.locate(rid).get("recognized"))
    out["how_to_reach"] = q.how_to_reach(rid).get("status") in ("known", "unverified")
    out["describe"] = q.describe(rid).get("status") == "known"
    for op in ops:
        o = m["operations"][op]
        if q.what_happens(op).get("status") == "known":
            out["what_happens"] = True
        if any(c["op"] in ops for c in q.which_operation(f"{op} {o['purpose']}", entity=r.get("entity") or "")
               .get("candidates", [])):
            out["which_operation"] = True
        ev = Event(app=o["app"], op=op, kind=o["kind"], src=rid, ok=False, error="unexpected", located=o["located"])
        rp = q.replan_event(rid, ev, q.locate(rid))
        if rp.get("route", {}).get("status") in ("known", "unverified"):
            out["replan"] = True
    return out


def check(m: SMap) -> dict[str, Any]:
    rep = representation(m)
    missing = sorted(k for k, n in rep.items() if n == 0)
    best: tuple[str | None, dict[str, bool]] = (None, dict.fromkeys(QUERY_KINDS, False))
    if not missing:
        for rid in sorted(m["resources"], key=lambda r: (-m["resources"][r]["ev"]["n_for"], r)):
            if m["resources"][rid]["ev"]["n_for"] == 0:
                continue
            got = six_queries(m, rid)
            if sum(got.values()) > sum(best[1].values()):
                best = (rid, got)
            if all(got.values()):
                break
    ok = not missing and all(best[1].values())
    return {"ok": ok, "representation": rep, "missing_kinds": missing, "queries_resource": best[0],
            "queries": best[1]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m swm2.smap.check", description=__doc__)
    ap.add_argument("map_dir")
    a = ap.parse_args(argv)
    try:
        m = load_map(a.map_dir)
    except ValueError as e:
        print(json.dumps({"ok": False, "error": str(e)}, indent=1))
        return 2
    rep = check(m)
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
