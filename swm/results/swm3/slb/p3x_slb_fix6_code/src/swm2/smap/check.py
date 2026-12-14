"""``python -m swm2.smap.check <map_dir> [--episodes DIR] [--route-audit N]``: the independent "is this really a
map OF THESE EPISODES" check.

It RE-DERIVES, it does not cross-reference. Exit 0 only if

1. the store holds a well-formed structural map (schema ``swm2.smap/1``; a predictor store, a text digest, an empty
   directory or a malformed file fails here with a message, exit 2);
2. CONTENT: the map is rebuilt from the recorded steps with the same deterministic builder that wrote it (the
   builder version is in the map; ``swm2.smap.build.sequential`` = online merges in the map's episode order,
   ``assemble`` = the offline build) and the stored map must EQUAL the rebuild in every node and edge: operations
   with their evidence counts, read / write flags, parameters, value-flow sources, yields, failure modes and fixes;
   transitions with outcome counts and destinations; entity schemas and id fields; relations; availability
   conditions; change events; routing knowledge. A stored element the rebuild does not produce (a fabricated
   operation citing another operation's steps, a scrambled destination) is an error, whatever ``versions.jsonl``
   says. An operation known only from documentation must cite (``doc_refs``) an ``api_search`` observation that
   lists its route. The recorded steps come from ``--episodes DIR``, else ``<map_dir>/../episodes``, else the
   store's own journal (``<map_dir>/journal``, written at every merge; reported as such -- it is not an
   independent record);
   WITHOUT recorded steps the checker can only say "structure plausible, content UNVERIFIED" and exits 3;
3. EVIDENCE bookkeeping: the observation log equals the clock, every evidence ref points at an observed step, the
   map agrees with its ``versions.jsonl`` (version, counts);
4. REFERENTIAL INTEGRITY: no dangling ids between operations, resources, transitions, entities, relations,
   value-flow sources, yields and required operations;
5. MINIMUM STRUCTURE AND SUBSTANCE: every representation kind with content (visited resources; executed operations
   with parameter schemas; entity types with typed fields; relations with a basis; transitions whose success is
   evidenced by >= ``MIN_STEPS`` distinct observed steps; a multi-step value-flow precondition or a learned required
   operation; failure modes), AND substance relative to size (``substance`` in the output): the share of
   operations that were ever executed, operations per observed step, distinct episodes for the map's size -- a
   one-episode map padded with hundreds of never-executed operations fails;
6. the QUERIES are executed on the store and their answers validated, for at least one resource: where_am_i,
   how_to_reach (a concrete route of executed operations for a reachable target AND "unknown" for an absent
   target), which_operation, what_happens, replan (after a simulated failure: located, the failed edge avoided),
   describe; and operations known only from documentation are never reported as known.

``--route-audit N`` (needs recorded steps): sample N multi-step routes the planner calls "known" (fixed ``--seed``)
and test each against the recorded transitions -- valid iff some episode contains the route's operations as
successful calls in order AND every parameter the route binds to an earlier step's yield carried a value present in
that earlier step's observation. Reported as ``route_audit`` (precision, the invalid routes and why);
``--route-audit-min P`` makes a lower precision an error.

Exit codes: 0 verified; 1 not a map of these episodes / incomplete; 2 malformed; 3 structure plausible, content
UNVERIFIED (no recorded steps to re-derive from).

What this establishes: the store is exactly what the builder derives from the cited steps. What it cannot
establish: that the steps themselves are genuine (an episodes directory or a journal can be fabricated as a whole),
that a route never executed end-to-end works, or anything about a legacy (builder 1) map beyond "it is what the
legacy builder derives" -- its known route / typing defects are reported as a warning.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from .adapters import READ_METHODS, AutoAdapter, doc_events, is_doc_obs, obs_json
from .model import BUILDER, SCHEMA, Event, SMap, canon_event
from .query import QUERY_KINDS, MapQuery
from .store import load_map

MIN_STEPS = 2       # distinct observed steps behind a transition's success evidence
MIN_EXECUTED_SHARE = 0.10   # of all operations, once the map has >= SUBSTANCE_FROM operations
SUBSTANCE_FROM = 20
MAX_OPS_PER_STEP = 10       # operations per observed step
OPS_PER_EPISODE = 100       # a map of n operations needs >= ceil(n / OPS_PER_EPISODE) distinct episodes
EXIT_UNVERIFIED = 3
UNVERIFIED = "structure plausible, content UNVERIFIED"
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


def load_traces(episodes_dir: Path) -> dict[str, list[tuple[str, dict, bool, str]]]:
    """Recorded steps of every episode file in a directory (``{"episode", "transitions": [...]}``), by episode."""
    traces: dict[str, list[tuple[str, dict, bool, str]]] = {}
    for f in sorted(episodes_dir.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        if isinstance(d, dict):
            traces[str(d.get("episode") or f.stem)] = [
                (str(t.get("action", "")), dict(t.get("args") or {}), bool(t.get("ok")), str(t.get("observation", "")))
                for t in d.get("transitions") or [] if isinstance(t, dict)]
    return traces


def env_name(m: SMap) -> str:
    """The adapter's app name for screen / tool steps (API services name themselves)."""
    apps = sorted({o["app"] for o in m["operations"].values() if o["located"] or o["kind"] in ("tool", "click")
                   or o["kind"] not in READ_METHODS + ("post", "put", "patch", "delete")})
    return apps[0] if len(apps) == 1 else "env"


def _show(x: Any) -> str:
    """Counts and flags are shown; text (which may come from an observation) only as a type and a length."""
    if isinstance(x, (bool, int, float)) or x is None:
        return json.dumps(x)
    return f"<{type(x).__name__} of {len(x)}>" if hasattr(x, "__len__") else f"<{type(x).__name__}>"


def _diff(a: Any, b: Any, path: tuple[str, ...], out: list[str], limit: int = 400) -> None:
    """Differences between the stored and the re-derived map, as ``map[kind][node][field]...`` paths (the node id
    and field names; deeper keys -- which can be observed values -- are elided)."""
    if len(out) >= limit or a == b:
        return
    where = "map" + "".join(f"[{k!r}]" for k in path[:3]) + ("[...]" if len(path) > 3 else "")
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            sub = "map" + "".join(f"[{x!r}]" for x in (path + (str(k),))[:3]) + ("[...]" if len(path) + 1 > 3 else "")
            if k not in b:
                out.append(f"{sub}: in the store, not derivable from the recorded steps")
            elif k not in a:
                out.append(f"{sub}: derived from the recorded steps, missing from the store")
            else:
                _diff(a[k], b[k], path + (str(k),), out, limit)
            if len(out) >= limit:
                return
    else:
        out.append(f"{where}: stored {_show(a)} != derived {_show(b)}")


def rederive(m: SMap, traces: dict[str, list[tuple[str, dict, bool, str]]]) -> dict[str, Any]:
    """Rebuild the map from the recorded steps with the builder that wrote it (its version; online merges in the
    map's episode order, then the offline build) and compare EVERYTHING but the save counter."""
    from .build import assemble, sequential  # noqa: PLC0415  (build imports the store)
    legacy = m.legacy
    order = [e for e in m["episodes"] if e in traces]
    extra = [e for e in (m.d.get("obs") or {}) if e not in m["episodes"] and e in traces]
    stored = json.loads(m.to_json())
    stored.pop("version", None)
    env = env_name(m)
    best: dict[str, Any] | None = None
    modes = [("online merges", sequential, order + extra),
             ("offline build", assemble, [e for e in traces if e in set(order)] + extra)]
    if m.d.get("version") == 1 and len(order) > 1:
        modes.reverse()
    for mode, fn, eps in modes:
        log: list[dict[str, Any]] = []
        built = fn([(e, traces[e]) for e in eps], env, legacy, log)
        if extra:  # observed but not (yet) listed as merged
            built.d["episodes"] = [e for e in built["episodes"] if e not in extra]
        got = json.loads(built.to_json())
        got.pop("version", None)
        diffs: list[str] = []
        _diff(stored, got, (), diffs)
        ops = m["operations"]
        matching = sum(1 for x in log if x.get("op") in ops or x.get("op") in ("api_search",) or not x.get("tkey"))
        res = {"mode": mode, "equal": not diffs, "differences": diffs, "steps": len(log), "log": log,
               "matching": len(log) if not diffs else min(matching, len(log) - 1)}
        if best is None or len(diffs) < len(best["differences"]):
            best = res
        if not diffs:
            break
    assert best is not None
    by: dict[str, int] = {}
    for d in best["differences"]:
        k = d.split("[", 2)[1].split("]")[0].strip("'") if "[" in d else "map"
        by[k] = by.get(k, 0) + 1
    best["by_kind"] = by
    return best


def documented_basis(m: SMap, traces: dict[str, list[tuple[str, dict, bool, str]]]) -> dict[str, Any]:
    """An operation never executed is allowed only on a ``documented`` basis: a cited ``api_search`` observation
    that lists its route (builder >= 2: ``doc_refs``), or -- a control -- a view that advertises it (covered by
    the re-derivation). -> {"report", "errors"}."""
    never = {k: o for k, o in m["operations"].items() if o["ev"]["n_for"] + o["ev"]["n_against"] == 0}
    docd = {k: o for k, o in never.items() if not o["located"]}
    rep = {"operations": len(never), "documented": len(docd), "advertised_controls": len(never) - len(docd),
           "basis": "re-derivation only (legacy builder: no doc_refs)" if m.legacy else "doc_refs"}
    errors: list[str] = []
    if m.legacy:
        return {"report": rep, "errors": errors}
    cache: dict[str, set[str]] = {}
    ok = 0
    for k, o in sorted(docd.items()):
        refs = o.get("doc_refs") or []
        good = False
        for r in refs:
            if r not in cache:
                ep, _, idx = str(r).rpartition(":")
                st = traces.get(ep, [])[int(idx)] if idx.isdigit() and int(idx) < len(traces.get(ep, [])) else None
                j = obs_json(st[3]) if st else None
                scratch = json.loads(json.dumps(m.routing))
                cache[r] = {d["op"] for d in doc_events(j, scratch)} if st and is_doc_obs(j) else set()
            good = good or k in cache[r]
        ok += int(good)
        if not good:
            errors.append(f"never-executed operation {k!r} has no documented basis: " + (
                "it cites no documentation step" if not refs else "no cited api_search observation lists its route"))
    rep["with_resolving_basis"] = ok
    return {"report": rep, "errors": errors}


def substance(m: SMap) -> dict[str, Any]:
    """Minimum substance RELATIVE TO SIZE: a map is evidence of use, not a list of names."""
    ops = m["operations"]
    n = len(ops)
    executed = sum(1 for o in ops.values() if o["ev"]["n_for"] > 0)
    obs = m.d.get("obs") or {}
    steps = sum(int(x.get("n", 0)) for x in obs.values())
    eps = len(obs)
    need_eps = -(-n // OPS_PER_EPISODE) if n else 0
    out: dict[str, Any] = {"operations": n, "operations_executed": executed,
                           "executed_share": round(executed / n, 3) if n else 0.0, "observed_steps": steps,
                           "operations_per_step": round(n / steps, 2) if steps else None, "episodes": eps,
                           "thresholds": {"executed_share_min": MIN_EXECUTED_SHARE, "applies_from_operations":
                                          SUBSTANCE_FROM, "operations_per_step_max": MAX_OPS_PER_STEP,
                                          "episodes_min": need_eps}}
    errs = []
    if n >= SUBSTANCE_FROM and executed < MIN_EXECUTED_SHARE * n:
        errs.append(f"only {executed} of {n} operations were ever executed ({out['executed_share']:.1%} < "
                    f"{MIN_EXECUTED_SHARE:.0%}): a list of documented names, not a map of use")
    if n >= SUBSTANCE_FROM and steps and n > MAX_OPS_PER_STEP * steps:
        errs.append(f"{n} operations from {steps} observed steps (> {MAX_OPS_PER_STEP} per step)")
    if n >= SUBSTANCE_FROM and eps < need_eps:
        errs.append(f"{n} operations but only {eps} episode(s) observed (a map of this size needs >= {need_eps})")
    out["errors"] = errs
    return out


def evidence(m: SMap, store_dir: Path | None = None, traces: dict[str, list] | None = None,
             traces_from: str = "episodes directory") -> dict[str, Any]:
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
    if traces is not None:  # the map against the recorded steps: RE-DERIVED, not cross-referenced
        out["source"] += f" + {traces_from}"
        missing = sorted(e for e in obs if e not in traces)
        short = sorted(e for e, x in obs.items() if e in traces and len(traces[e]) <= x.get("max", -1))
        if missing:
            errors.append(f"{len(missing)} observed episode(s) are not in the recorded steps ({traces_from}), e.g. "
                          f"{missing[0]!r}")
        if short:
            errors.append(f"{len(short)} episode(s) are shorter on disk than the steps the map cites, e.g. {short[0]!r}")
        rd = rederive(m, traces) if not missing else {"equal": False, "steps": 0, "matching": 0, "mode": None,
                                                      "differences": [], "by_kind": {}, "log": []}
        out["_log"] = rd["log"]
        out["steps_reparsed"], out["steps_reparsed_matching"] = rd["steps"], rd["matching"]
        out["rederived"] = {"builder": m.d.get("builder", 1), "mode": rd["mode"], "equal": rd["equal"],
                            "differences": len(rd["differences"]), "by_kind": rd["by_kind"]}
        if not missing and not rd["equal"]:
            errors.append(f"the stored map is NOT what the builder derives from the recorded steps: "
                          f"{len(rd['differences'])} difference(s), e.g. " + "; ".join(list(dict.fromkeys(rd["differences"]))[:4]))
        if not missing:
            db = documented_basis(m, traces)
            out["documented_only"] = db["report"]
            errors += db["errors"][:3]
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


# ------------------------------------------------------------------------------------------------ route audit
def _leaves(obs: Any) -> set[str]:
    out: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif x is not None and not isinstance(x, bool):
            out.add(str(x))
    j = obs_json(obs)
    walk(j if j is not None else str(obs))
    return out


def _carried(value: Any, leaves: set[str]) -> bool:
    sv = str(value)
    return sv in leaves or (len(sv) >= 6 and any(sv in x for x in leaves))


def route_valid(m: SMap, route: dict[str, Any], edges: dict[str, dict[str, Any]],
                episodes: dict[str, list[dict[str, Any]]]) -> tuple[bool, bool, str]:
    """The ordered-success + value-flow test of ONE route against the recorded steps. -> (valid, ordered witness
    exists, reason). ``episodes``: per episode the builder's own reading of every step (op, ok, params, leaves)."""
    steps = route["steps"]
    flow: list[list[str]] = []   # per step: the parameters bound to a fact an earlier step has to produce
    for st in steps:
        binds = (edges.get(st["edge"]) or {}).get("binds") or {}
        flow.append(sorted(k for k, b in binds.items() if b.get("fact")
                           and b["fact"].split("@", 1)[0] in (st.get("needs") or [])))
    ordered = False
    why = "no episode has the steps succeeding in this order"
    for ep, tr in episodes.items():
        idx = [[i for i, x in enumerate(tr) if x["ok"] and (x["op"] == st["op"] or st["op"].startswith(x["op"] + "@"))]
               for st in steps]
        if any(not c for c in idx):
            continue
        budget = [20000]

        def search(j: int, prev: int, chosen: list[int], with_flow: bool) -> bool:
            if j == len(steps):
                return True
            for i in idx[j]:
                if i <= prev:
                    continue
                budget[0] -= 1
                if budget[0] < 0:
                    return False
                if with_flow and any(k not in tr[i]["params"] or not any(_carried(tr[i]["params"][k], tr[c]["leaves"])
                                                                        for c in chosen) for k in flow[j]):
                    continue
                if search(j + 1, i, chosen + [i], with_flow):
                    return True
            return False
        if search(0, -1, [], False):
            ordered = True
            why = "ordered witness exists, but a parameter bound to an earlier step's yield never carried a value " \
                  "that an earlier step of the route returned"
            budget[0] = 20000
            if search(0, -1, [], True):
                return True, True, ""
    return False, ordered, why


def step_table(m: SMap, log: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Per episode, the builder's own reading of every recorded step: operation id, success, parameter values and
    the scalar leaves of the observation (``log``: what ``store.replay(..., log=)`` collected)."""
    adapter = AutoAdapter(app=env_name(m))
    episodes: dict[str, list[dict[str, Any]]] = {}
    for x in log:
        ep = str(x["ref"]).rpartition(":")[0]
        a, g, ok, obs = x["step"]
        e = canon_event(m, adapter.parse(a, g, ok, obs))
        episodes.setdefault(ep, []).append({"op": x.get("op"), "ok": bool(x.get("ok")), "params": e.params,
                                            "leaves": _leaves(obs) if x.get("ok") else set()})
    return episodes


def route_audit(m: SMap, log: list[dict[str, Any]], n: int = 40, seed: int = 20261211) -> dict[str, Any]:
    """Self-check of planner precision (see the module docstring). Targets: every executed operation and every
    entity; the multi-step routes reported 'known' are sampled with a fixed seed and tested with ``route_valid``."""
    q = MapQuery(m)
    edges = {e["id"]: e for e in q.edges()}
    targets = sorted(o for o, x in m["operations"].items() if x["ev"]["n_for"] > 0) + sorted(m["entities"])
    known = single = 0
    pool: list[tuple[str, dict[str, Any]]] = []
    for t in targets:
        r = q.how_to_reach(t)
        if r.get("status") != "known":
            continue
        known += 1
        if len(r.get("steps") or []) >= 2:
            pool.append((t, r))
        else:
            single += 1
    sample = pool if len(pool) <= n else random.Random(seed).sample(pool, n)
    episodes = step_table(m, log)
    invalid, n_valid, n_ordered = [], 0, 0
    for t, r in sample:
        ok, ordered, why = route_valid(m, r, edges, episodes)
        n_valid += int(ok)
        n_ordered += int(ordered)
        if not ok:
            invalid.append({"target": t, "route": [s["op"] for s in r["steps"]], "reason": why})
    return {"targets": len(targets), "known": known, "known_single_step": single, "known_multi_step": len(pool),
            "sampled": len(sample), "seed": seed, "valid": n_valid, "ordered_witness": n_ordered,
            "precision": round(n_valid / len(sample), 4) if sample else None, "invalid": invalid}


def check(m: SMap, store_dir: str | Path | None = None, episodes_dir: str | Path | None = None, *,
          route_audit_n: int = 0, seed: int = 20261211, route_audit_min: float | None = None) -> dict[str, Any]:
    """-> report. ``ok``: no error found by what could be checked; ``verified``: the content was re-derived from
    recorded steps (``episodes_dir``, else the store's journal) and equals the store. Without recorded steps
    ``content`` is ``UNVERIFIED`` and the command line exits 3."""
    validate_shape(m.d)
    rep = representation(m)
    missing = sorted(k for k, n in rep.items() if n == 0)
    traces, src = None, ""
    if episodes_dir is not None:
        traces, src = load_traces(Path(episodes_dir)), "episodes directory"
    elif store_dir is not None and (Path(store_dir) / "journal").is_dir():
        traces, src = load_traces(Path(store_dir) / "journal"), "store journal"
    evd = evidence(m, Path(store_dir) if store_dir else None, traces, src)
    log = evd.pop("_log", [])
    dangling = integrity(m)
    sub = substance(m)
    errors = list(evd.pop("errors")) + dangling[:5] + ([f"... {len(dangling) - 5} more dangling references"]
                                                       if len(dangling) > 5 else []) + sub.pop("errors")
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
    out: dict[str, Any] = {"representation": rep, "missing_kinds": missing, "queries_resource": best[0],
                           "queries": best[1], "evidence": evd, "dangling_references": len(dangling),
                           "substance": sub, "builder": m.d.get("builder", 1), "warnings": []}
    if m.legacy:
        out["warnings"].append(f"legacy map (builder {m.d.get('builder', 1)} < {BUILDER}): re-derived with the legacy "
                               "builder; its routes are classified by format (audit round 2, SM2-R1..R4) -- rebuild "
                               "with swm2.smap.build to migrate")
    if route_audit_n:
        if traces is None or not log:
            out["route_audit"] = {"error": "needs recorded steps"}
        else:
            ra = out["route_audit"] = route_audit(m, log, route_audit_n, seed)
            if route_audit_min is not None and ra["precision"] is not None and ra["precision"] < route_audit_min:
                errors.append(f"route audit: {ra['valid']} of {ra['sampled']} sampled 'known' multi-step routes are "
                              f"witnessed by the recorded steps (precision {ra['precision']} < {route_audit_min})")
    ok = not missing and not errors and all(best[1].values())
    verified = traces is not None and bool((evd.get("rederived") or {}).get("equal"))
    content = (f"verified: equal to the map re-derived from the recorded steps ({src}"
               + ("; NOT an independent record" if src == "store journal" else "") + ")") if verified else (
        UNVERIFIED + " (no recorded steps: neither an episodes directory nor a store journal)" if traces is None
        else "NOT the map of the recorded steps")
    out.update(ok=ok, verified=verified, content=content, errors=errors)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m swm2.smap.check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map_dir")
    ap.add_argument("--episodes", default=None, help="directory of recorded episode traces to re-derive the map from "
                    "(default: <map_dir>/../episodes, else the store's own journal)")
    ap.add_argument("--route-audit", type=int, default=0, metavar="N",
                    help="sample N multi-step 'known' routes and verify each against the recorded transitions")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--route-audit-min", type=float, default=None, metavar="P",
                    help="fail when the audited precision is below P")
    ap.add_argument("--require-independent", action="store_true",
                    help="the store's own journal does not count as recorded steps (exit 3 without an episodes dir)")
    a = ap.parse_args(argv)
    p = Path(a.map_dir)
    store_dir = p if p.is_dir() else p.parent
    eps = Path(a.episodes) if a.episodes else (store_dir.parent / "episodes")
    try:
        m = load_map(a.map_dir)
        rep = check(m, store_dir, eps if eps.is_dir() else None, route_audit_n=a.route_audit, seed=a.seed,
                    route_audit_min=a.route_audit_min)
        if a.require_independent and rep["verified"] and "store journal" in rep["evidence"]["source"]:
            rep.update(verified=False, content=UNVERIFIED + " (only the store's own journal; --require-independent)")
    except ValueError as e:  # not a map / malformed (``Malformed`` is a ValueError)
        print(json.dumps({"ok": False, "error": str(e)}, indent=1))
        return 2
    except Exception as e:  # noqa: BLE001  a store that breaks the queries is malformed, not a crash
        print(json.dumps({"ok": False, "error": f"malformed store: {type(e).__name__}: {e}"[:300]}, indent=1))
        return 2
    print(json.dumps(rep, indent=1, sort_keys=True))
    if not rep["ok"]:
        return 1
    return 0 if rep["verified"] else EXIT_UNVERIFIED


if __name__ == "__main__":
    raise SystemExit(main())
