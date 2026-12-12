"""Stable hand-off of the learned policy (for skill compilation and other consumers; read-only).

    from swm2.policy import api
    rules = api.settled_rules(root)                       # or api.settled_rules(root, scope="slb/banking")
    api.evaluate(rule, {"get_case_details": {...}, ...})  # True / False / None (a needed lookup is missing)
    api.decide(root, scope, observations)                 # the advice for a request as the executor would get it

A rule::

    {"id": "pr-...", "version": 2, "scope": ..., "kind": "<anchor op>|<field>=<value>",
     "kind_predicates": [{"lookup": op, "field": path, "op": "eq", "value": v}],   # which requests it is about
     "when": [{"lookup": op, "field": path, "op": "eq" | "in" | "gt" | "le" | "between", "value" | "values" |
               "threshold" (+ "bracket": [lo, hi], "named": bool) | "lo", "hi"}],
     "action": {"text": "op(arg=value)", "calls": [{"op": ..., "args": {...choice arguments only...}}]},
     "support": {"full": n, "below": m}, "confidence": 0..1, "status": "settled" | "tentative",
     "role": "rule" | "default" | "avoid",   # "avoid": the action is known NOT to score when the condition holds
     "lookups": [operations whose results the condition needs], "evidence": [episode ids]}

``settled`` = at least ``min_support`` full-score rows and none below full inside the condition. Reference arguments
(the ids a call copies from the request or a lookup) are not part of ``action``: the consumer binds them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .induce import advise, conj
from .features import read_features
from .store import PolicyStore

API_VERSION = "swm3.policy/1"


def _pred(p: dict[str, Any]) -> dict[str, Any]:
    op, _, path = p["f"].partition(".")
    out: dict[str, Any] = {"lookup": op, "field": path, "op": p["op"]}
    if p["op"] == "eq":
        out["value"] = p["v"]
    elif p["op"] == "in":
        out["values"] = list(p["v"])
    elif p["op"] in ("gt", "le"):
        out.update(threshold=p["thr"], bracket=[p["lo"], p["hi"]], named=bool(p.get("named")))
    else:
        out.update(lo=p["lo"], hi=p["hi"])
    return out


def _internal(p: dict[str, Any]) -> dict[str, Any]:
    f = f"{p['lookup']}.{p['field']}"
    if p["op"] == "eq":
        return {"f": f, "op": "eq", "v": p["value"]}
    if p["op"] == "in":
        return {"f": f, "op": "in", "v": p["values"]}
    if p["op"] in ("gt", "le"):
        return {"f": f, "op": p["op"], "thr": p["threshold"]}
    return {"f": f, "op": "between", "lo": p["lo"], "hi": p["hi"]}


def _calls(store: PolicyStore, scope: str, decision: str) -> list[dict[str, Any]]:
    r = next((r for r in reversed(store.scope_rows(scope)) if r["decision"] == decision), None)
    return [dict(p) for p in r["parts"]] if r else []


def _kind_preds(kind: str) -> list[dict[str, Any]]:
    op, *fields = kind.split("|")
    return [{"lookup": op, "field": f.partition("=")[0], "op": "eq", "value": f.partition("=")[2]} for f in fields]


def settled_rules(root: str | Path, scope: str | None = None, *, min_support: int = 2,
                  include_tentative: bool = False, include_avoid: bool = False) -> list[dict[str, Any]]:
    store = root if isinstance(root, PolicyStore) else PolicyStore(root)
    out: list[dict[str, Any]] = []
    for sc, kinds in store.tables().items():
        if scope is not None and sc != scope:
            continue
        for kind, t in kinds.items():
            base = {"api": API_VERSION, "scope": sc, "kind": kind, "kind_predicates": _kind_preds(kind),
                    "confidence": t["confidence"]}
            items = [("rule", g["id"], g.get("version", 1), g["when"], g["decision"], g["support"], g["evidence"])
                     for g in t["rules"]]
            if t.get("default"):
                c = t["decisions"][t["default"]]
                items.append(("default", t["default_id"], t.get("default_version", 1), [], t["default"],
                              {"full": c["full"], "below": c["below"]}, []))
            if include_avoid:
                items += [("avoid", a["id"], 1, a["when"], a["decision"], {"full": 0, "below": a["n"]}, a["evidence"])
                          for a in t["avoid"]]
            for role, rid, ver, when, dec, sup, ev in items:
                ok = sup["full"] >= min_support and (role == "default" or sup["below"] == 0)
                status = "settled" if (ok or (role == "avoid" and sup["below"] >= min_support)) else "tentative"
                if status != "settled" and not include_tentative:
                    continue
                out.append({**base, "id": rid, "version": ver, "role": role, "when": [_pred(p) for p in when],
                            "action": {"text": dec, "calls": _calls(store, sc, dec)}, "support": sup,
                            "status": status, "lookups": sorted({p["f"].partition(".")[0] for p in when}),
                            "evidence": list(ev)})
    return out


def features_of(observations: dict[str, Any]) -> dict[str, Any]:
    """``{lookup operation: its JSON result (object or text)}`` -> the feature dict the predicates read."""
    feats: dict[str, Any] = {}
    for op, obs in observations.items():
        feats.update(read_features(op, obs))
    return feats


def evaluate(rule: dict[str, Any], observations: dict[str, Any]) -> bool | None:
    """Does the rule's condition (and its kind) hold for these lookup results? None: a needed lookup is missing."""
    return conj([_internal(p) for p in rule["kind_predicates"] + rule["when"]], features_of(observations))


def decide(root: str | Path, scope: str, observations: dict[str, Any]) -> dict[str, Any]:
    store = root if isinstance(root, PolicyStore) else PolicyStore(root)
    feats = features_of(observations)
    kind = store.kind_of(scope, feats)
    return {"kind": kind, **advise(store.table(scope, kind), feats)}


__all__ = ["API_VERSION", "decide", "evaluate", "features_of", "settled_rules"]
