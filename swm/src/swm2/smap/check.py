"""``python -m swm2.smap.check <map_dir> [--episodes DIR]``: the independent "is this really a map" check.

It verifies SUBSTANCE, not key names. Exit 0 only if

1. the store holds a well-formed structural map (schema ``swm2.smap/1``; a predictor store, a text digest, an empty
   directory or a malformed file fails here with a message, exit 2);
2. EVIDENCE resolves: the map lists the episodes / steps it observed (``obs``, written by the learner at every
   observation; its total equals the map's clock), and every evidence ref of a node / edge points at one of those
   steps. With a store directory the map must agree with its own ``versions.jsonl`` log (version, counts); with an
   episodes directory (``--episodes``, or ``<map_dir>/../episodes``) every observed episode must exist there with
   at least that many steps, and sampled transition refs must re-parse to the operation they are evidence for;
3. REFERENTIAL INTEGRITY: no dangling ids between operations, resources, transitions, entities, relations,
   value-flow sources, yields and required operations;
4. MINIMUM STRUCTURE (every representation kind, with content): visited resources; executed operations with
   learned parameter schemas; entity types with typed fields; relations with a basis; transitions whose success is
   evidenced by >= ``MIN_STEPS`` distinct observed steps; at least one multi-step value-flow precondition (a
   parameter fed by a field that ANOTHER executed operation yields) or learned required operation; failure modes;
5. the QUERIES are executed on the store and their answers validated, for at least one resource: where_am_i,
   how_to_reach (a concrete route of executed operations for a reachable target AND "unknown" for an absent
   target), which_operation, what_happens, replan (after a simulated failure: located, the failed edge avoided),
   describe; and operations known only from documentation are never reported as known.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .adapters import AutoAdapter
from .model import SCHEMA, Event, SMap, canon_event
from .query import QUERY_KINDS, MapQuery
from .store import load_map

MIN_STEPS = 2       # distinct observed steps behind a transition's success evidence
ABSENT = "__absent__/no-such-node~0"
_EV_KEYS = ("n_for", "n_against", "refs")


class Malformed(ValueError):
    pass


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise Malformed(msg)


def validate_shape(d: Any) -> None:
    """Types and required keys of every node / edge; raises ``Malformed`` with the first problem."""
    _need(isinstance(d, dict), "the store is not a JSON object")
    _need(d.get("schema") == SCHEMA, f"schema is {d.get('schema')!r}, not {SCHEMA!r}")
    for k in SMap.KINDS:
        _need(isinstance(d.get(k), dict), f"'{k}' is missing or not an object")
    _need(isinstance(d.get("episodes"), list) and isinstance(d.get("changes"), list), "'episodes' / 'changes' missing")
    _need(isinstance(d.get("clock"), int) and isinstance(d.get("version"), int), "'clock' / 'version' missing")

    def ev(x: Any, where: str) -> None:
        _need(isinstance(x, dict) and isinstance(x.get("ev"), dict), f"{where}: no evidence record")
        e = x["ev"]
        _need(all(k in e for k in _EV_KEYS) and isinstance(e["refs"], list) and isinstance(e["n_for"], int)
              and isinstance(e["n_against"], int), f"{where}: malformed evidence record")
    for kind in SMap.KINDS:
        for name, x in d[kind].items():
            ev(x, f"{kind}[{name!r}]")
    for name, r in d["resources"].items():
        _need(all(k in r for k in ("app", "kind", "parent")), f"resources[{name!r}]: missing keys")
    for name, o in d["operations"].items():
        _need(all(isinstance(o.get(k), dict) for k in ("params", "failures", "yields", "creates", "requires_ops",
                                                       "doc_params", "avail"))
              and all(k in o for k in ("app", "resource", "kind", "located", "read", "purpose")),
              f"operations[{name!r}]: missing keys")
        for pk, p in o["params"].items():
            _need(isinstance(p, dict) and isinstance(p.get("types"), dict) and isinstance(p.get("sources"), dict),
                  f"operations[{name!r}].params[{pk!r}]: malformed")
        for fk, f in o["failures"].items():
            _need(isinstance(f, dict) and isinstance(f.get("fixes"), dict) and "n" in f,
                  f"operations[{name!r}].failures[{fk!r}]: malformed")
    for name, e in d["entities"].items():
        _need(isinstance(e.get("fields"), dict) and "id_field" in e and "app" in e, f"entities[{name!r}]: missing keys")
        for fk, f in e["fields"].items():
            _need(isinstance(f, dict), f"entities[{name!r}].fields[{fk!r}]: malformed")
    for name, r in d["relations"].items():
        _need(all(k in r for k in ("src", "field", "dst")) and isinstance(r.get("basis"), dict),
              f"relations[{name!r}]: missing keys")
    for name, t in d["transitions"].items():
        _need(all(k in t for k in ("src", "op", "pattern", "recent", "regressed")) and isinstance(t.get("outcomes"), dict)
              and isinstance(t.get("ctx"), dict) and isinstance(t.get("side_effects"), dict)
              and isinstance(t.get("history"), list), f"transitions[{name!r}]: missing keys")
        for ok, oc in t["outcomes"].items():
            _need(isinstance(oc, dict) and all(k in oc for k in ("n", "ok", "dst", "refs"))
                  and isinstance(oc["refs"], list), f"transitions[{name!r}].outcomes[{ok!r}]: malformed")


# ------------------------------------------------------------------------------------------------ evidence
def ref_resolves(m: SMap, ref: Any) -> bool:
    obs = m.d.get("obs") or {}
    ref = str(ref)
    if ref in obs:
        return True
    ep, _, idx = ref.rpartition(":")
    return bool(ep) and idx.isdigit() and ep in obs and int(idx) <= obs[ep].get("max", -1)


def _all_refs(m: SMap) -> list[tuple[str, Any]]:
    out = []
    for kind in SMap.KINDS:
        for name, x in m[kind].items():
            out += [(f"{kind}[{name}]", r) for r in x["ev"]["refs"]]
            if x["ev"].get("first"):
                out.append((f"{kind}[{name}].first", x["ev"]["first"][1]))
    for name, t in m["transitions"].items():
        for oc in t["outcomes"].values():
            out += [(f"transitions[{name}].outcome", r) for r in oc["refs"]]
    for name, o in m["operations"].items():
        for f in o["failures"].values():
            out += [(f"operations[{name}].failure", r) for r in f.get("refs", [])]
    return out


def success_steps(m: SMap, t: dict[str, Any]) -> int:
    """Distinct observed steps that evidence the transition's success."""
    return len({str(r) for oc in t["outcomes"].values() if oc["ok"] for r in oc["refs"] if ref_resolves(m, r)})


def evidence(m: SMap, store_dir: Path | None = None, episodes_dir: Path | None = None) -> dict[str, Any]:
    errors: list[str] = []
    obs = m.d.get("obs") or {}
    n_obs = sum(int(x.get("n", 0)) for x in obs.values()) if isinstance(obs, dict) else 0
    if not obs:
        errors.append("no observed steps recorded (obs is empty): nothing was learned from an episode")
    elif n_obs != m.d["clock"]:
        errors.append(f"observation log ({n_obs} steps) does not match the clock ({m.d['clock']})")
    refs = _all_refs(m)
    bad = [(w, r) for w, r in refs if not ref_resolves(m, r)]
    if bad:
        errors.append(f"{len(bad)} of {len(refs)} evidence refs resolve to no observed step, e.g. {bad[0][0]} -> "
                      f"{str(bad[0][1])[:40]!r}")
    unknown_eps = sorted(e for e in m["episodes"] if e not in obs)
    if unknown_eps:
        errors.append(f"{len(unknown_eps)} listed episode(s) have no observed step, e.g. {unknown_eps[0]!r}")
    for name, x in [(n, x) for k in SMap.KINDS for n, x in m[k].items()]:
        if x["ev"]["n_for"] + x["ev"]["n_against"] > 0 and not x["ev"]["refs"]:
            errors.append(f"{name!r} claims evidence counts but cites no step")
            break
    out: dict[str, Any] = {"observed_steps": n_obs, "episodes_observed": len(obs), "refs": len(refs),
                           "refs_unresolved": len(bad), "source": "map"}
    if store_dir is not None:  # the map against its own log
        vp = store_dir / "versions.jsonl"
        if not vp.exists():
            errors.append("the store has no versions.jsonl: the map was not written by the store")
        else:
            try:
                last = json.loads(vp.read_text().splitlines()[-1])
            except (ValueError, IndexError):
                last = {}
            keys = SMap.KINDS
            if last.get("version") != m.d["version"]:
                errors.append(f"map version {m.d['version']} is not the last logged version {last.get('version')}")
            elif {k: last.get("counts", {}).get(k) for k in keys} != {k: len(m[k]) for k in keys}:
                errors.append("node / edge counts differ from the last logged version: map.json was edited")
            out["source"] = "map + versions log"
    if episodes_dir is not None:  # the map against the recorded episodes
        out["source"] += " + episodes directory"
        traces: dict[str, list[dict[str, Any]]] = {}
        for f in sorted(episodes_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text())
            except ValueError:
                continue
            if isinstance(d, dict):
                traces[str(d.get("episode") or f.stem)] = d.get("transitions") or []
        missing = sorted(e for e in obs if e not in traces)
        short = sorted(e for e, x in obs.items() if e in traces and len(traces[e]) <= x.get("max", -1))
        if missing:
            errors.append(f"{len(missing)} observed episode(s) are not in {episodes_dir}, e.g. {missing[0]!r}")
        if short:
            errors.append(f"{len(short)} episode(s) are shorter on disk than the steps the map cites, e.g. {short[0]!r}")
        n = hit = 0
        for _tkey, t in sorted(m["transitions"].items()):
            if n >= 400:
                break
            for r in [r for oc in t["outcomes"].values() for r in oc["refs"]][:2]:
                ep, _, idx = str(r).rpartition(":")
                if ep not in traces or not idx.isdigit() or int(idx) >= len(traces[ep]):
                    continue
                st = traces[ep][int(idx)]
                e = canon_event(m, AutoAdapter(app=m["operations"][t["op"]]["app"]).parse(
                    str(st.get("action", "")), dict(st.get("args") or {}), bool(st.get("ok")),
                    str(st.get("observation", ""))))
                n += 1
                hit += int(e.op == t["op"] or t["op"].startswith(f"{e.op}@"))
        out["steps_reparsed"], out["steps_reparsed_matching"] = n, hit
        if n and hit < 0.9 * n:
            errors.append(f"only {hit} of {n} cited steps re-parse to the operation they are evidence for")
    out["errors"] = errors
    return out


# ------------------------------------------------------------------------------------------------ integrity
def integrity(m: SMap) -> list[str]:
    """Dangling ids. -> error messages (empty: every reference resolves)."""
    res, ops, ents = m["resources"], m["operations"], m["entities"]
    bad: list[str] = []

    def ent_of(key: str) -> str:
        return key.rpartition(".")[0]
    for name, r in res.items():
        if r["app"] not in m["apps"]:
            bad.append(f"resource {name!r}: app {r['app']!r} is not in the map")
        if r["parent"] is not None and r["parent"] not in res:
            bad.append(f"resource {name!r}: parent {r['parent']!r} is not in the map")
    for name, o in ops.items():
        if o["resource"] not in res:
            bad.append(f"operation {name!r}: resource {o['resource']!r} is not in the map")
        for p in o["params"].values():
            bad += [f"operation {name!r}: value source {s!r} names no entity" for s in p["sources"]
                    if ent_of(s) not in ents]
        bad += [f"operation {name!r}: yields {y!r} of no entity" for y in o["yields"] if ent_of(y) not in ents]
        bad += [f"operation {name!r}: creates unknown entity {c!r}" for c in o["creates"] if c not in ents]
        bad += [f"operation {name!r}: requires unknown operation {q!r}" for q in o["requires_ops"] if q not in ops]
    for name, t in m["transitions"].items():
        if t["src"] not in res:
            bad.append(f"transition {name!r}: source {t['src']!r} is not in the map")
        if t["op"] not in ops:
            bad.append(f"transition {name!r}: operation {t['op']!r} is not in the map")
        bad += [f"transition {name!r}: destination {oc['dst']!r} is not in the map"
                for oc in t["outcomes"].values() if oc["dst"] not in res]
    for name, r in m["relations"].items():
        if r["src"] not in ents or r["dst"] not in ents:
            bad.append(f"relation {name!r}: entity {r['src'] if r['src'] not in ents else r['dst']!r} is not in the map")
        elif r["field"] not in ents[r["src"]]["fields"]:
            bad.append(f"relation {name!r}: {r['src']!r} has no field {r['field']!r}")
        if not r["basis"]:
            bad.append(f"relation {name!r}: no basis")
    return bad


# ------------------------------------------------------------------------------------------------ structure
def representation(m: SMap) -> dict[str, int]:
    ops = m["operations"]
    executed = {k for k, o in ops.items() if o["ev"]["n_for"] > 0}
    yielders: dict[str, set[str]] = {}
    for k in executed:
        for y, n in ops[k]["yields"].items():
            if n:
                yielders.setdefault(y, set()).add(k)
    multi = sum(1 for k in executed for p in ops[k]["params"].values() for s in p.get("sources", {})
                if yielders.get(s, set()) - {k})
    return {
        "resources_visited": sum(1 for r in m["resources"].values() if r["ev"]["n_for"] > 0),
        "operations_with_params": sum(1 for k in executed if any(p.get("types") and p.get("n_ok", 0) > 0
                                                                 for p in ops[k]["params"].values())),
        "entity_schemas": sum(1 for e in m["entities"].values()
                              if any(f.get("types") and f.get("n", 0) > 0 for f in e["fields"].values())),
        "relationships": sum(1 for r in m["relations"].values() if r["basis"]),
        "transitions_with_evidence": sum(1 for t in m["transitions"].values()
                                         if t["ev"]["n_for"] >= MIN_STEPS and success_steps(m, t) >= MIN_STEPS),
        "preconditions": multi + sum(1 for k in executed for q in ops[k].get("requires_ops", {}) if q in ops),
        "failure_modes": sum(len(o["failures"]) for o in ops.values()),
    }


# ------------------------------------------------------------------------------------------------ queries
def six_queries(m: SMap, rid: str) -> dict[str, bool]:
    """Execute every query kind for one visited resource and validate the answers against the store."""
    q = MapQuery(m)
    r = m["resources"][rid]
    ops = [o for o in m.ops_of(rid) if m["operations"][o]["ev"]["n_for"] > 0]
    out = dict.fromkeys(QUERY_KINDS, False)
    out["where_am_i"] = bool(q.locate(rid).get("recognized")) and not q.locate(ABSENT).get("recognized")
    route = q.how_to_reach(rid)
    steps = route.get("steps") or []
    concrete = route.get("status") == "known" and bool(steps) and all(
        s["op"] in m["operations"] and s["verified"] and m["operations"][s["op"]]["ev"]["n_for"] > 0
        and s["edge"] in m["transitions"] for s in steps) and any(
        oc["ok"] and oc["dst"] == rid for oc in m["transitions"][steps[-1]["edge"]]["outcomes"].values())
    absent = q.how_to_reach(ABSENT)
    out["how_to_reach"] = concrete and absent.get("status") == "unknown" and not absent.get("steps")
    d = q.describe(rid)
    out["describe"] = d.get("status") == "known" and d.get("resource") == rid and \
        set(d.get("operations") or []) <= set(m["operations"]) and q.describe(ABSENT).get("status") == "unknown"
    for op in ops:
        o = m["operations"][op]
        wh = q.what_happens(op)
        if wh.get("status") == "known" and wh.get("transitions") and all(
                sum(x["n"] for x in tr["outcomes"]) == tr["observations"] > 0 for tr in wh["transitions"]) \
                and q.what_happens(ABSENT).get("status") == "unknown":
            out["what_happens"] = True
        cands = q.which_operation(f"{op} {o['purpose']}", entity=r.get("entity") or "").get("candidates", [])
        if any(c["op"] in ops for c in cands) and all(c["op"] in m["operations"] for c in cands) \
                and q.which_operation("zzqx qqzv").get("status") == "unknown":
            out["which_operation"] = True
        ev = Event(app=o["app"], op=op, kind=o["kind"], src=rid, ok=False, error="unexpected", located=o["located"])
        failed = f"{rid}|{op}|"
        rp = q.replan_event(rid, ev, q.locate(rid))
        rr = rp.get("route") or {}
        if rp.get("at", {}).get("recognized") and (rp.get("failure") or {}).get("op") == op \
                and rr.get("status") in ("known", "unverified", "unknown") \
                and (rr.get("status") == "unknown" or rr.get("steps") is not None) \
                and not any(s.get("edge") == failed for s in rr.get("steps") or []) \
                and all(s["op"] in m["operations"] for s in rr.get("steps") or []):
            out["replan"] = True
    return out


def documented_only_not_known(m: SMap, limit: int = 25) -> list[str]:
    """Operations never executed must not be answered as known (route status, outcome)."""
    q = MapQuery(m)
    bad = []
    never = sorted(o for o, x in m["operations"].items() if x["ev"]["n_for"] + x["ev"]["n_against"] == 0)
    for op in never[:limit]:
        r = q.how_to_reach(f"done:{op}")
        if r.get("status") == "known" or any(s["op"] == op and s.get("verified") for s in r.get("steps") or []):
            bad.append(f"route to never-executed {op!r} is reported as known")
        if q.what_happens(op).get("status") == "known":
            bad.append(f"outcome of never-executed {op!r} is reported as known")
    return bad


def check(m: SMap, store_dir: str | Path | None = None, episodes_dir: str | Path | None = None) -> dict[str, Any]:
    validate_shape(m.d)
    rep = representation(m)
    missing = sorted(k for k, n in rep.items() if n == 0)
    evd = evidence(m, Path(store_dir) if store_dir else None, Path(episodes_dir) if episodes_dir else None)
    dangling = integrity(m)
    errors = list(evd.pop("errors")) + dangling[:5] + ([f"... {len(dangling) - 5} more dangling references"]
                                                       if len(dangling) > 5 else [])
    best: tuple[str | None, dict[str, bool]] = (None, dict.fromkeys(QUERY_KINDS, False))
    if not missing:
        for rid in sorted(m["resources"], key=lambda r: (-m["resources"][r]["ev"]["n_for"], r))[:40]:
            if m["resources"][rid]["ev"]["n_for"] == 0:
                continue
            got = six_queries(m, rid)
            if sum(got.values()) > sum(best[1].values()):
                best = (rid, got)
            if all(got.values()):
                break
        errors += documented_only_not_known(m)
    ok = not missing and not errors and all(best[1].values())
    return {"ok": ok, "representation": rep, "missing_kinds": missing, "queries_resource": best[0],
            "queries": best[1], "evidence": evd, "dangling_references": len(dangling), "errors": errors}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m swm2.smap.check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map_dir")
    ap.add_argument("--episodes", default=None, help="directory of recorded episode traces to cross-check against")
    a = ap.parse_args(argv)
    p = Path(a.map_dir)
    store_dir = p if p.is_dir() else p.parent
    eps = Path(a.episodes) if a.episodes else (store_dir.parent / "episodes")
    try:
        m = load_map(a.map_dir)
        rep = check(m, store_dir, eps if eps.is_dir() else None)
    except ValueError as e:  # not a map / malformed (``Malformed`` is a ValueError)
        print(json.dumps({"ok": False, "error": str(e)}, indent=1))
        return 2
    except Exception as e:  # noqa: BLE001  a store that breaks the queries is malformed, not a crash
        print(json.dumps({"ok": False, "error": f"malformed store: {type(e).__name__}: {e}"[:300]}, indent=1))
        return 2
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
