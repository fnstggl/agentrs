"""Deterministic pre-analysis for the block learner (no LLM): what the learner used to work out in its head.

For ONE request type (``rulecheck.kind_of``) the graded cases are turned into rows ``(features, decision, score)``
and given to the sequential-covering induction of ``swm2.policy.induce`` (sound and already tested: conditions that
cover the full-score rows of a decision and none of another's; "avoid" regions where a decision scored below full).
Features are the looked-up facts under their bare names plus DERIVED numeric fields ``a+b`` / ``a-b`` of two
commensurate numeric facts (a cap on a running total plus the amount at hand is invisible to conditions on single
fields). The result is given to the learner as text (``text``) and as ready ``rule_set`` arguments (``candidates``)
that it confirms, corrects or ignores -- the machine check of ``rulecheck`` decides their class as for any rule.

``agenda`` is the exploration list used while SERVING: situations (an avoid region, or a whole request type) in
which every decision taken so far scored below full and no live rule prescribes anything else, each with ONE
decision not yet tried there. It is recomputed after every graded episode, shown only in learning runs and
bounded (``MAX_EXPLORE`` lines).

Only what the agent saw and the scalar score enter (the cases of ``rulecheck.case_of``); no grader internals, no
task categories or ids.
"""
from __future__ import annotations

import itertools
import json
from typing import Any

from swm2.policy import induce

from . import rulecheck as rc

MAX_NUM_FIELDS = 6
MAX_DERIVED = 16
MAX_CANDIDATES = 8
MAX_EXPLORE = 4
IGNORED_MAX = 2
TABLE_ROWS = 90
_OP = {"eq": "=", "gt": ">", "le": "<="}


def _bare(facts: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in facts.items() if "." not in k and k != rc.KIND_FIELD}


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def derived_fields(cases: list[dict[str, Any]]) -> list[str]:
    """``a+b`` / ``a-b`` for pairs of numeric facts that most cases have, that vary, and whose sizes are
    commensurate (medians within a factor of 20)."""
    vals: dict[str, list[float]] = {}
    for c in cases:
        for k, v in _bare(c["facts"]).items():
            if _is_num(v):
                vals.setdefault(k, []).append(float(v))
    ok = [k for k, vs in vals.items() if len(vs) >= 0.6 * len(cases) and len(set(vs)) >= 3]
    ok = sorted(ok, key=lambda k: (-len(set(vals[k])), k))[:MAX_NUM_FIELDS]
    med = {k: sorted(abs(x) for x in vals[k])[len(vals[k]) // 2] for k in ok}
    out = []
    for a, b in itertools.combinations(sorted(ok), 2):
        lo, hi = sorted((med[a], med[b]))
        if lo > 0 and hi / lo <= 20:
            out += [f"{a}+{b}", f"{a}-{b}"]
    return out[:MAX_DERIVED]


def generic_args(cases: list[dict[str, Any]]) -> set[tuple[str, str, str]]:
    """(decision tool, argument, value) triples that RECUR: the value was given in at least two graded requests.
    A value given once is particular to its request (a payment instrument, a free-text answer) and is no part of
    'the decision' that requests can be compared on."""
    n: dict[tuple[str, str, str], int] = {}
    for c in cases:
        for a, args in c["decisions"]:
            for k, v in (args or {}).items():
                key = (a, str(k), str(v))
                n[key] = n.get(key, 0) + 1
    return {k for k, m in n.items() if m >= 2}


def decision_parts(case: dict[str, Any], generic: set[tuple[str, str, str]] | None) -> list[tuple[str, dict[str, Any]]]:
    """The decision of a case reduced to what recurs: every call with its generic arguments (sorted); a last
    call left without arguments after another call is a closing call and is dropped."""
    parts = []
    for a, args in case["decisions"]:
        kept = {k: v for k, v in sorted((args or {}).items())
                if generic is None or (a, str(k), str(v)) in generic}
        parts.append((a, kept))
    while len(parts) > 1 and not parts[-1][1]:
        parts.pop()   # a closing call without generic arguments after the decision itself
    return parts


def decision_key(case: dict[str, Any], generic: set[tuple[str, str, str]] | None = None) -> str:
    parts = decision_parts(case, generic)
    return " ; ".join(rc.call_text(a, x) for a, x in parts) if parts else "(no decision)"


def rows_of(cases: list[dict[str, Any]], derived: list[str],
            generic: set[tuple[str, str, str]] | None = None) -> list[dict[str, Any]]:
    generic = generic if generic is not None else generic_args(cases)
    rows = []
    for c in cases:
        feats = dict(_bare(c["facts"]))
        for f in derived:
            v = rc.values_of(f, c["facts"])
            if v:
                feats[f] = v[0]
        rows.append({"episode": c["id"], "t": c["t"], "feats": feats, "decision": decision_key(c, generic),
                     "score": c["score"], "full": c["score"] >= 1.0})
    return rows


def _when(preds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for p in preds:
        if p["op"] == "between":
            out += [{"field": p["f"], "op": ">", "value": p["lo"]}, {"field": p["f"], "op": "<=", "value": p["hi"]}]
        elif p["op"] == "in":
            out.append({"field": p["f"], "op": "in", "value": list(p["v"])})
        elif p["op"] == "eq":
            out.append({"field": p["f"], "op": "=", "value": p["v"]})
        else:
            out.append({"field": p["f"], "op": _OP[p["op"]], "value": p["thr"]})
    return out


def _bracket(preds: list[dict[str, Any]]) -> str:
    bs = [f"{p['f']}: the evidence puts the bound between {p['lo']:g} and {p['hi']:g}" for p in preds
          if p["op"] in ("gt", "le")]
    return ("; " + "; ".join(bs)) if bs else ""


def analyse(cases: list[dict[str, Any]], kind: str, generic: set[tuple[str, str, str]] | None = None
            ) -> dict[str, Any]:
    """The mechanical analysis of one request type. -> {table (induce), candidates, dead, text}. ``generic``:
    the recurring decision arguments over ALL graded cases (default: of these cases only)."""
    derived = derived_fields(cases)
    generic = generic if generic is not None else generic_args(cases)
    rows = rows_of(cases, derived, generic)
    by_id = {c["id"]: c for c in cases}
    table = induce.induce_kind(rows, kind=kind) if rows else {"rules": [], "avoid": [], "decisions": {},
                                                              "default": None, "conflicts": []}
    kc = {"field": rc.KIND_FIELD, "op": "=", "value": kind}
    cands: list[dict[str, Any]] = []

    def call_of(dec: str) -> tuple[str, dict[str, Any]] | None:
        for x in cases:
            parts = decision_parts(x, generic)
            if len(parts) == 1 and decision_key(x, generic) == dec:
                return parts[0][0], dict(parts[0][1])
        return None

    seq = list(table["rules"])
    if table.get("default") and not any(g["decision"] == table["default"] and not g["when"] for g in seq):
        seq.append({"when": [], "decision": table["default"], "default": True,
                    "support": table["decisions"].get(table["default"], {})})
    for g in seq:
        call = call_of(g["decision"])
        if call is None or (g.get("default") and not table["decisions"][g["decision"]].get("below")
                            and not table["rules"]):
            continue
        when = _when(g["when"])
        if not g.get("default") and g["support"].get("full", 0) < 2:
            continue   # one request supports no condition worth proposing
        cands.append({"when": [kc] + when, "decision_action": call[0], "decision_args": call[1],
                      "full": g["support"].get("full", 0), "below": g["support"].get("below", 0),
                      "default": bool(g.get("default")), "bracket": _bracket(g["when"]),
                      "alts": [rc.when_text(_when(a)) for a in g.get("alts") or []]})
    # dead zones: where a decision scored below full and the list offers nothing that scored full there
    dead = []
    all_decisions = sorted(table["decisions"], key=lambda d: -table["decisions"][d]["full"])
    for a in table["avoid"]:
        if a.get("then") is not None:
            continue
        inside = [r for r in rows if induce.matches(a["when"], r)] if a["when"] else rows
        if any(r["full"] for r in inside):
            continue
        tried = sorted({r["decision"] for r in inside})
        dead.append({"when": [kc] + _when(a["when"]), "n": len(inside), "tried": tried,
                     "untried": [d for d in all_decisions if d not in tried and call_of(d)],
                     "ids": [r["episode"] for r in inside][-6:]})
    if rows and not any(r["full"] for r in rows) and not dead:
        tried = sorted({r["decision"] for r in rows})
        dead.append({"when": [kc], "n": len(rows), "tried": tried, "untried": [], "ids": [r["episode"] for r in rows][-6:]})
    return {"kind": kind, "n": len(cases), "table": table, "candidates": cands[:MAX_CANDIDATES], "dead": dead,
            "derived": derived, "by_id": by_id, "rows": rows}


def varying_fields(rows: list[dict[str, Any]], limit: int = 10, skip: Any = ()) -> list[str]:
    skip = set(skip)
    vals: dict[str, set[str]] = {}
    n: dict[str, int] = {}
    for r in rows:
        for k, v in r["feats"].items():
            if k in skip:
                continue
            vals.setdefault(k, set()).add(str(v))
            n[k] = n.get(k, 0) + 1
    ks = [k for k in vals if len(vals[k]) >= 2 and n[k] >= 0.3 * len(rows)]
    # enumerated fields first, then numbers, then identifiers
    def rank(k: str) -> tuple[int, str]:
        nv = len(vals[k])
        num = all(_is_num(r["feats"].get(k)) for r in rows if k in r["feats"])
        return (0 if nv <= induce.MAX_ENUM and not num else 1 if num else 2 if nv <= len(rows) * 0.6 else 3, k)
    return [k for k in sorted(ks, key=rank) if rank(k)[0] < 3][:limit]


def text(an: dict[str, Any], *, block_ids: set[str] | None = None) -> str:
    """The analysis as the learner reads it."""
    rows, table = an["rows"], an["table"]
    block_ids = block_ids or set()
    L = [f"PRE-ANALYSIS of request type [{an['kind']}] -- computed mechanically from its {an['n']} graded requests "
         "(a starting point: verify against the table, then write)."]
    dc = table["decisions"]
    L.append("A. Decisions taken and their scores: " + " | ".join(
        f"{d}: {dc[d]['full']}x100, {dc[d]['below']}x below" for d in sorted(dc, key=lambda d: -(dc[d]['full'] + dc[d]['below']))))
    if an["candidates"]:
        L.append("B. Conditions that separate the decisions' full scores (each is a ready rule_set: copy `when`, "
                 "decision_action and decision_args; the system re-checks it):")
        for i, c in enumerate(an["candidates"], 1):
            L.append(f"  C{i}{' (the default of this type)' if c['default'] else ''}: when="
                     f"{json.dumps(c['when'], ensure_ascii=False)} decision_action={c['decision_action']} "
                     f"decision_args={json.dumps(c['decision_args'], ensure_ascii=False)} -- {c['full']} requests "
                     f"inside took it and scored 100, {c['below']} scored below{c['bracket']}"
                     + (f"; equally good alternative condition(s): {' | '.join(c['alts'])}" if c["alts"] else ""))
    else:
        L.append("B. No decision of this type has both full scores and a condition that separates them yet.")
    av = [a for a in table["avoid"] if a["when"]]
    if av:
        L.append("C. Where a decision scored BELOW 100 (and never 100 inside the condition):")
        for a in av[:8]:
            L.append(f"  {a['decision']} failed {a['n']}x when {rc.when_text(_when(a['when']))}"
                     + (f" -> the list above gives {a['then']} there" if a.get("then") else
                        " -> NOTHING has scored 100 there yet"))
    if an["dead"]:
        L.append("D. Situations in which everything tried scored below 100 (write a TENTATIVE rule naming one "
                 "untried decision -- from the documents' reason codes and tools, not only from the list):")
        for d in an["dead"][:6]:
            L.append(f"  when {rc.when_text(d['when'][1:]) or '(the whole type)'}: {d['n']} requests; tried: "
                     f"{'; '.join(d['tried'])}; scored 100 elsewhere in this type but untried here: "
                     f"{'; '.join(d['untried'][:5]) or '(none)'}")
    if table.get("conflicts"):
        L.append("E. Requests no condition explains yet: " + ", ".join(table["conflicts"][-10:]))
    cols = varying_fields(rows, skip=an["derived"]) + [f for f in an["derived"] if any(f in g_when for g_when in
                                   [json.dumps(c["when"]) for c in an["candidates"]]
                                   + [json.dumps(a["when"]) for a in table["avoid"]])][:3]
    if cols:
        L.append(f"F. The requests of this type, oldest first (* = this block; columns: id t score | "
                 f"{' | '.join(cols)} | decision):")
        for r in rows[-TABLE_ROWS:]:
            L.append(f"  {'*' if r['episode'] in block_ids else ''}[{r['episode']}] {r['t']} {round(100 * r['score'])} | "
                     + " | ".join(str(r["feats"].get(c, "-"))[:28] for c in cols) + f" | {r['decision'][:110]}")
    return "\n".join(L)


def code_variants(cases: list[dict[str, Any]], generic: set[tuple[str, str, str]], codes: list[list[str]]
                  ) -> list[str]:
    """Decisions nobody has made yet, from the documents: when the recurring values of a decision argument (a
    reason code) are listed in a document the agent read, the OTHER codes of that list are candidates -- the
    same call with the code replaced. ``codes``: per document, its code-like tokens in reading order."""
    out: list[str] = []
    by_arg: dict[tuple[str, str], list[str]] = {}
    for a, k, v in sorted(generic):
        by_arg.setdefault((a, k), []).append(v)
    names = {a for c in cases for a, _ in c["decisions"]} | {k.split(".")[0] for c in cases for k in c["facts"]}
    fields = {k.rsplit(".", 1)[-1] for c in cases for k in c["facts"]}
    for (a, k), known in by_arg.items():
        doc = max(codes, key=lambda d: sum(1 for v in known if v in d), default=[])
        if sum(1 for v in known if v in doc) < 2:
            continue
        tmpl = next((dict(x) for c in cases for aa, x in decision_parts(c, generic) if aa == a and k in x), None)
        if tmpl is None:
            continue
        for v in doc:
            if v in known or v in names or v in fields or v == k:
                continue
            text = rc.call_text(a, dict(sorted({**tmpl, k: v}.items())))
            if text not in out:
                out.append(text)
    return out


def agenda(cases: list[dict[str, Any]], rules: dict[str, dict[str, Any]], kinds: dict[str, list[dict[str, Any]]],
           codes: list[list[str]] | None = None, ignored: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """Exploration while serving: dead zones (``analyse``) that no live rule covers with a decision of its own,
    each with one untried decision. Newest evidence first; at most ``MAX_EXPLORE``."""
    out = []
    live = [r for r in rules.values() if r.get("when") and r.get("status") in ("settled", "tentative")]
    generic = generic_args(cases)
    full: dict[str, int] = {}
    for c in cases:   # what has scored 100 anywhere: the fallback when a whole type has no full score of its own
        if c["score"] >= 1.0 and len(decision_parts(c, generic)) == 1:
            k = decision_key(c, generic)
            full[k] = full.get(k, 0) + 1
    elsewhere = sorted(full, key=lambda k: (-full[k], k))
    variants = code_variants(cases, generic, codes or [])
    seen: set[str] = set()
    for kind, cs in kinds.items():
        if len(cs) < 2:
            continue
        an = analyse(cs, kind, generic)
        for d in an["dead"]:
            if not d["untried"]:
                d["untried"] = [k for k in elsewhere if k not in d["tried"]]
            # the documents' unused codes: first when a call of that tool was already tried here (the situation
            # asks for that kind of answer), otherwise after what has scored elsewhere
            tools = {t.split("(")[0] for t in d["tried"]}
            mine = [v for v in variants if v not in d["tried"]]
            near = [v for v in mine if v.split("(")[0] in tools]
            rest_v = [v for v in mine if v not in near]
            rest_e = [x for x in d["untried"] if x not in near]
            mixed = [x for pair in itertools.zip_longest(rest_v, rest_e) for x in pair if x is not None]
            key = json.dumps(d["when"], sort_keys=True, default=str)
            # a suggestion the agent was shown in this situation and did not take twice is not possible there
            d["untried"] = [x for x in near + mixed if (ignored or {}).get(key + "|" + x, 0) < IGNORED_MAX]
            if d["n"] < 2 or not d["untried"] or key in seen:
                continue
            seen.add(key)
            ins = [an["by_id"][i] for i in d["ids"]]
            # a live rule that holds on these cases and prescribes something not yet tried there already explores
            if any(all(rc.matches(r["when"], c["facts"]) for c in ins)
                   and rc.call_text(r["decision_action"], r.get("decision_args")) not in d["tried"] for r in live):
                continue
            out.append({"kind": kind, "when": d["when"], "n": d["n"], "tried": d["tried"], "try": d["untried"][0],
                        "key": key + "|" + d["untried"][0],
                        "last_t": max(c["t"] for c in ins)})
    out.sort(key=lambda x: (-x["n"], -x["last_t"]))
    return out[:MAX_EXPLORE]


def agenda_lines(items: list[dict[str, Any]]) -> list[str]:
    return [f"- TRY (nothing has scored yet): request type [{x['kind']}]"
            + (f" WHEN {rc.when_text(x['when'][1:])}" if len(x["when"]) > 1 else "")
            + f": {'; '.join(x['tried'])} scored 0 in all {x['n']} such requests -- unless the request itself "
              f"specifies the decision, and if it is a possible way to handle what the request asks, make this "
              f"one instead: {x['try']}" for x in items]


__all__ = ["code_variants", "agenda", "agenda_lines", "analyse", "generic_args", "decision_key", "derived_fields", "rows_of", "text", "varying_fields"]
