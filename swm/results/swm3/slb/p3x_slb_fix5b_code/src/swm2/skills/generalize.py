"""Stage 4, generalisation (diagnosis §4.2 stage 4), LLM-free parts.

* ``anti_unify(requests)``: with two or more instances of the same unit key, the request leaves that differ across
  instances are instance data (they must be parameters); the ones that agree are constants of the procedure
  (CUAWright's alignment idea, SF/update.py:163,190 "align the N solutions; the parts that are IDENTICAL across them
  are the reusable" ...; MIT, see NOTICE -- here mechanical, on normalised requests, no LLM).
  ``varying_values`` feeds the static gate's literal check (a literal equal to a varying value is memorised).
* ``infer_bindings(args, request)`` / ``apply_bindings``: where each argument of a replayed case shows up in the
  write it produced (URL segment, body path, query param; lists by element). Applied to another instance's write of
  the same unit key, the bindings give that instance's arguments with no LLM (stage 8, L2 "arguments come from that
  trace's request").
* ``ground_args(args, trace)``: the literal provenance of replay arguments (task text, an observation, a request the
  agent wrote, or the skill's own documentation); an ungrounded argument means the replay does not reproduce the
  source instance.
"""
from __future__ import annotations

import dataclasses
import json
import re
from typing import Any, Iterable

from .capture import Trace
from .discovery import get_path, leaves
from .equivalence import norm_value


def _url_segments(req: dict[str, Any]) -> list[str]:
    return str(req.get("url", "")).split("/")


def _req_leaves(req: dict[str, Any]) -> list[tuple[str, Any]]:
    out = [(f"url[{i}]", s) for i, s in enumerate(_url_segments(req)) if i > 0]
    for part in ("params", "body", "args"):
        if isinstance(req.get(part), (dict, list)):
            out += list(leaves(req[part], part))
    return out


def _generic(path: str) -> str:
    return re.sub(r"\[\d+\]", "[*]", path)


class VaryingValues(set):
    """The varying string values (a set, as before) plus ``groups``: the values of each varying generic path, one
    set per path (review 2 fix 7: a literal contained in SOME values of a path but not in all of them is instance
    data, e.g. a login account inside one instance's ``<access_token:...>`` label)."""

    def __init__(self, values: Iterable[str] = (), groups: Iterable[Iterable[str]] = ()):
        super().__init__(values)
        self.groups: list[frozenset[str]] = [frozenset(g) for g in groups if g]


def anti_unify(requests: list[dict[str, Any]]) -> tuple[dict[str, Any], set[str]]:
    """(constants: generic path -> value equal in every request, varying: the values that differ, a
    ``VaryingValues`` set that also carries the per-path groups)."""
    if len(requests) < 2:
        return {}, VaryingValues()
    per: list[dict[str, set[str]]] = []
    for r in requests:
        d: dict[str, set[str]] = {}
        for p, v in _req_leaves(r):
            # review 3: URL segments keep their position (pooled as url[*], the documented vocabulary "values",
            # "spreadsheets" became varying values whenever an id in another segment varied: C4, G8a, R11)
            d.setdefault(p if p.startswith("url[") else _generic(p), set()).add(
                json.dumps(norm_value(v), sort_keys=True, default=str))
        per.append(d)
    paths = set().union(*per)
    consts: dict[str, Any] = {}
    varying: set[str] = set()
    groups: list[set[str]] = []
    for p in sorted(paths):
        vals = [d.get(p) for d in per]
        if all(v is not None and v == vals[0] for v in vals):
            consts[p] = [json.loads(x) for x in sorted(vals[0])]
        else:
            g: set[str] = set()
            for v in vals:
                for x in v or ():
                    y = json.loads(x)
                    if isinstance(y, str) and len(y) >= 3:
                        varying.add(y)
                        g.add(y)
            groups.append(g)
    return consts, VaryingValues(varying, groups)


@dataclasses.dataclass
class Binding:
    param: str
    path: str                     # generic path ("[*]" for list elements)
    mode: str                     # "eq" (leaf == value) | "list" (elements of a list param) | "segment-part"
    prefix: str = ""              # segment-part: the text around the value inside the leaf
    suffix: str = ""


def infer_bindings(args: dict[str, Any], request: dict[str, Any]) -> dict[str, Binding]:
    lv = _req_leaves(request)
    out: dict[str, Binding] = {}
    for k, v in args.items():
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, list) and v and all(isinstance(x, (str, int, float)) for x in v):
            paths = {_generic(p) for p, x in lv if any(norm_value(x) == norm_value(e) for e in v)}
            if len(paths) == 1:
                out[k] = Binding(k, paths.pop(), "list")
            continue
        if not isinstance(v, (str, int, float)):
            continue
        nv = norm_value(v)
        eq = [p for p, x in lv if norm_value(x) == nv]
        if eq:
            out[k] = Binding(k, eq[0], "eq")
            continue
        if isinstance(v, str) and len(v) >= 3:
            part = [(p, x) for p, x in lv if isinstance(x, str) and v in x]
            if part:
                p, x = part[0]
                i = x.index(v)
                out[k] = Binding(k, p, "segment-part", x[:i], x[i + len(v):])
    return out


def _get_generic(req: dict[str, Any], path: str) -> list[Any]:
    lv = _req_leaves(req)
    rx = re.compile("^" + re.escape(path).replace(r"\[\*\]", r"\[\d+\]") + "$")
    return [x for p, x in lv if rx.match(p)]


def apply_bindings(bindings: dict[str, Binding], request: dict[str, Any]) -> dict[str, Any] | None:
    """Arguments for another instance's write of the same unit key, or None if a binding does not resolve."""
    out: dict[str, Any] = {}
    for k, b in bindings.items():
        vals = _get_generic(request, b.path)
        if b.mode == "list":
            if not vals:
                return None
            out[k] = list(vals)
            continue
        if len(vals) != 1:
            return None
        x = vals[0]
        if b.mode == "segment-part":
            if not (isinstance(x, str) and x.startswith(b.prefix) and x.endswith(b.suffix)):
                return None
            x = x[len(b.prefix):len(x) - len(b.suffix) if b.suffix else None]
        out[k] = x
    return out


def ground_args(args: dict[str, Any], trace: Trace | None, *, skill_doc: str = "",
                defaults: Iterable[str] = ()) -> tuple[dict[str, str], list[str]]:
    """Provenance of every replay argument; returns (param -> provenance, ungrounded params)."""
    prov: dict[str, str] = {}
    bad: list[str] = []
    instr = trace.instruction if trace else ""
    for k, v in args.items():
        vals = v if isinstance(v, list) else [v]
        where = []
        for x in vals:
            if isinstance(x, bool) or x is None:
                where.append("boolean/null (no literal)")
                continue
            s = str(x)
            if s and s in instr:
                where.append("instruction")
                continue
            hit = None
            esc = json.dumps(s, ensure_ascii=False)[1:-1]          # the same text as it appears inside JSON
            for st in (trace.steps if trace else []):
                in_obs = bool(s) and (s in st.obs or esc in st.obs)
                a = json.dumps(st.args, ensure_ascii=False)
                in_args = bool(s) and (s in a or esc in a or json.dumps(esc, ensure_ascii=False)[1:-1] in a)
                if in_obs or in_args:
                    hit = f"step {st.i} ({'observation' if in_obs else 'agent request'})"
                    break
            if hit:
                where.append(hit)
            elif s and s.lower() in skill_doc.lower():
                where.append("the skill's own documentation")
            elif k in defaults:
                where.append("default")
            else:
                where.append("ungrounded")
        prov[k] = "; ".join(dict.fromkeys(where))
        if "ungrounded" in where:
            bad.append(k)
    return prov, bad


__all__ = ["anti_unify", "Binding", "infer_bindings", "apply_bindings", "ground_args"]
