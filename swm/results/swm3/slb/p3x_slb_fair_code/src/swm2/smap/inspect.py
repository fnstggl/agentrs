"""``python -m swm2.smap.inspect <map_dir> [--app NAME] [--limit N] [--values]``: human-readable dump of a structural
map. Route templates, field names, counts and masked error templates only, unless ``--values`` is given."""
from __future__ import annotations

import argparse
import sys
from typing import Any

from .model import SMap, confidence
from .query import MapQuery
from .store import load_map


def dump(smap: SMap, app: str | None = None, limit: int = 40, values: bool = False) -> str:
    m, q = smap, MapQuery(smap)
    L: list[str] = []
    c = m.counts()
    L.append(f"structural map v{m.d['version']}  clock={m.d['clock']}  episodes={c['episodes']}")
    L.append("nodes: " + ", ".join(f"{k}={c[k]}" for k in ("apps", "resources", "states", "operations", "entities")))
    L.append("edges: " + ", ".join(f"{k}={c[k]}" for k in ("transitions", "relations", "hierarchy_edges",
                                                           "value_flow_edges", "yield_edges")))
    L.append("detail: " + ", ".join(f"{k}={c[k]}" for k in ("operations_observed", "operations_documented_only",
                                                            "operations_with_params", "entity_fields", "failure_modes",
                                                            "fixes", "side_effects", "split_transitions", "changes")))
    kinds: dict[str, int] = {}
    for ch in m["changes"]:
        kinds[ch["kind"]] = kinds.get(ch["kind"], 0) + 1
    L.append(f"builder: {m.d.get('builder', 1)}  provisional operations: {c['operations_provisional']}  "
             f"re-keyed: {len(m.d.get('rekeyed', []))}  change events: "
             + (", ".join(f"{k}={n}" for k, n in sorted(kinds.items())) or "none"))
    for a in sorted(m["apps"]):
        if app and a != app:
            continue
        ev = m["apps"][a]["ev"]
        L.append(f"\n== app {a}  (actions ok {ev['n_for']}, failed {ev['n_against']})")
        for sc, av in sorted((m["apps"][a].get("avail") or {}).items()):
            if av.get("unavailable"):
                L.append(f"  availability condition: {sc} not connected in {av['unavailable']} of "
                         f"{av['unavailable'] + av['connected']} episodes")
        res = sorted(r for r, x in m["resources"].items() if x["app"] == a)
        for rid in res[:limit]:
            r = m["resources"][rid]
            L.append(f"  [{r['kind']}] {rid}  visits={r['ev']['n_for']} parent={r.get('parent')} entity={r.get('entity')}")
            for op in m.ops_of(rid)[:limit]:
                o = m["operations"][op]
                e = o["ev"]
                tag = f"ok {e['n_for']}/{e['n_for'] + e['n_against']} conf={confidence(o)}" if e["n_for"] + e["n_against"] \
                    else "documented/advertised, never executed"
                L.append(f"    op {op}  {tag}" + (f"  -- {o['purpose'][:70]}" if o["purpose"] else ""))
                for k, s in list(q.params_of(op).items())[:10]:
                    L.append(f"       param {k}: {s if values else s.split('; seen:')[0]}")
                for av in q.availability(op):
                    L.append(f"       availability: {av}")
                for err, f in sorted(o["failures"].items(), key=lambda kv: -kv[1]["n"])[:4]:
                    fx = "; ".join(f"{d} x{n}" for d, n in sorted(f["fixes"].items(), key=lambda kv: -kv[1])[:2])
                    L.append(f"       failure x{f['n']}: {err[:90]}" + (f"  => fix: {fx}" if fx else ""))
                for tk, t in m.transitions_of(op)[:6]:
                    outs = ", ".join(f"{k[:70]} x{oc['n']}" for k, oc in sorted(t["outcomes"].items()))
                    L.append(f"       transition [{t['pattern'] or '-'}] conf={confidence(t)} v{t['ev']['version']}"
                             f"{' REGRESSED' if t['regressed'] else ''}: {outs}")
                    for se, n in sorted(t["side_effects"].items())[:4]:
                        L.append(f"          side effect x{n}: {se}")
                    sp = m.split_of(t)
                    if sp:
                        L.append(f"          split on {sp[0]}: {sp[1]}")
        ents = sorted(e for e, x in m["entities"].items() if x["app"] == a)
        for en in ents[:limit]:
            e = m["entities"][en]
            if e.get("poly"):
                L.append(f"  union {en} (polymorphic endpoint) members: {', '.join(sorted(e.get('members', {})))}")
                continue
            L.append(f"  entity {en}  id_field={e['id_field']} records={e['ev']['n_for']} "
                     f"fields: {', '.join(sorted(e['fields'])[:14])}")
            for _, r in sorted(m["relations"].items()):
                if r["src"] == en:
                    L.append(f"     relation {r['field']} -> {r['dst']}  basis={r['basis']} conf={confidence(r)}"
                             f" [{m.relation_status(r)}]")
    if m["changes"]:
        L.append("\n== change events")
        for ch in m["changes"][-limit:]:
            L.append(f"  [{ch['clock']}] {ch['kind']} {ch.get('transition') or ch.get('operation')} ({ch['ref']})")
    if m.d.get("reclassified"):
        L.append(f"\nfailures of a stable edge NOT counted as regressions: {m.d['reclassified']}")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m swm2.smap.inspect", description=__doc__)
    ap.add_argument("map_dir")
    ap.add_argument("--app", default=None)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--values", action="store_true")
    a = ap.parse_args(argv)
    try:
        smap = load_map(a.map_dir)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(dump(smap, a.app, a.limit, a.values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
