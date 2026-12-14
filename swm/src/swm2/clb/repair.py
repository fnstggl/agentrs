"""Counterfactual repair search (round 8): a finite, mechanically generated space of READINGS of the data, searched
with probe queries when a graded result was rejected and the feedback stated the correct value.

A reading is a SHADOW of one raw entity: the entity under its own name with one thing changed (a field replaced by a
look-alike field, rescaled by a power of ten, a non-positive value treated as missing, the entity replaced by a
look-alike entity) -- or a literal of the action replaced by a neighbouring one. The rejected request's final
action is re-run unchanged under each reading; a reading under which it gives the stated value explains the
rejection. Because a reading is a definition of the entity, a winning one is directly a canonical-view version.
Generic: the space is built from the action's identifiers and a profile of the entities (field names and types);
nothing here knows a benchmark schema. SQL (SQLite) only: a shadow is a CTE named like the entity over ``main.<entity>``.
"""
from __future__ import annotations

import re
from typing import Any

from .semantic import sql_idents, sql_tokens

NUMERIC = ("int", "real", "num", "dec", "float", "doub")


def _num(t: str) -> bool:
    return any(x in (t or "").lower() for x in NUMERIC)


def lookalike_fields(f: str, fields: dict[str, str]) -> list[str]:
    """Other fields of the entity whose name shares a stem with ``f`` (a prefix of 3+ characters, or one contains the other)."""
    out = []
    for g in fields:
        if g == f:
            continue
        a, b = f.lower(), g.lower()
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        if k >= 3 or a in b or b in a:
            out.append(g)
    return out


def lookalike_entities(e: str, schema: dict[str, dict[str, str]]) -> list[str]:
    """Entities whose name differs from ``e`` only in digits, or that share at least half of its fields and a 4+ prefix."""
    out = []
    stem = re.sub(r"\d+", "#", e.lower())
    for o, fl in schema.items():
        if o == e:
            continue
        share = len(set(fl) & set(schema[e])) / max(1, len(schema[e]))
        if re.sub(r"\d+", "#", o.lower()) == stem or (share >= 0.5 and o.lower()[:4] == e.lower()[:4]):
            out.append(o)
    return out


def _shadow(e: str, fields: dict[str, str], repl: dict[str, str], where: str = "") -> str:
    cols = ", ".join(f"{repl[f]} AS {f}" if f in repl else f for f in fields)
    return f"SELECT {cols} FROM main.{e}" + (f" WHERE {where}" if where else "")


def variants(action: str, schema: dict[str, dict[str, str]], limit: int = 200) -> list[dict[str, Any]]:
    """Readings to try, cheapest and most specific first. Each: {"kind", "what", "shadow": {entity: sql} | None,
    "action": text (changed only for literal variants)}. ``schema``: entity -> {field: declared type}."""
    ids = sql_idents(action)
    low = {e.lower(): e for e in schema}
    ents = [low[i] for i in sorted(ids) if i in low]
    out: list[dict[str, Any]] = []
    tiers: list[list[dict[str, Any]]] = [[], [], [], [], [], []]
    for e in ents:
        fl = schema[e]
        used = [f for f in fl if f.lower() in ids]
        for f in used:
            for g in lookalike_fields(f, fl):                        # a look-alike field carries the quantity
                tiers[0].append({"kind": "field", "what": f"{e}.{f} <- {e}.{g}", "shadow": {e: _shadow(e, fl, {f: g})}})
                if _num(fl[f]) or _num(fl[g]):
                    for k in (100.0, 0.01, 1000.0, 0.001):
                        tiers[3].append({"kind": "field+scale", "what": f"{e}.{f} <- {e}.{g} * {k}",
                                         "shadow": {e: _shadow(e, fl, {f: f"({g} * {k})"})}})
            if _num(fl[f]):
                for k in (0.01, 100.0):                              # another unit
                    tiers[1].append({"kind": "scale", "what": f"{e}.{f} * {k}", "shadow": {e: _shadow(e, fl, {f: f"({f} * {k})"})}})
                for k in (0.001, 1000.0):
                    tiers[2].append({"kind": "scale", "what": f"{e}.{f} * {k}", "shadow": {e: _shadow(e, fl, {f: f"({f} * {k})"})}})
                tiers[1].append({"kind": "missing", "what": f"{e}.{f}: non-positive is missing",
                                 "shadow": {e: _shadow(e, fl, {f: f"(CASE WHEN {f} > 0 THEN {f} END)"})}})
                tiers[2].append({"kind": "present", "what": f"{e}: only rows with {f} > 0",
                                 "shadow": {e: _shadow(e, fl, {}, f"{f} > 0")}})
        for o in lookalike_entities(e, schema):                       # the look-alike entity is the one meant
            if o.lower() not in ids and set(used) <= set(schema[o]):
                tiers[4].append({"kind": "entity", "what": f"{e} <- {o}", "shadow": {e: f"SELECT * FROM main.{o}"}})
    toks = sql_tokens(action)
    spans = [m.span() for m in re.finditer(r"""'(?:[^']|'')*'|(?<![\w.])\d+(?:\.\d+)?(?![\w.])""", action)]
    for a, b in spans:                                                # a neighbouring literal
        lit = action[a:b]
        alts: list[str] = []
        if lit[0] != "'" and "." not in lit and len(lit) <= 2:
            alts = [str(int(lit) + 1)] + ([str(int(lit) - 1)] if int(lit) > 0 else [])
        elif lit.lower() in ("'true'", "'false'", "'yes'", "'no'", "'y'", "'n'"):
            alts = ["1" if lit.lower() in ("'true'", "'yes'", "'y'") else "0"]
        elif lit in ("0", "1"):
            alts = ["'true'" if lit == "1" else "'false'"]
        for alt in alts:
            tiers[5 if lit[0] != "'" else 2].append({"kind": "literal", "what": f"literal {lit} -> {alt}", "shadow": None,
                                                     "action": action[:a] + alt + action[b:]})
    del toks
    seen = set()
    for tier in tiers:
        for v in tier:
            key = (v["what"])
            if key not in seen:
                seen.add(key)
                v.setdefault("action", action)
                out.append(v)
    return out[:limit]


__all__ = ["lookalike_entities", "lookalike_fields", "variants"]
