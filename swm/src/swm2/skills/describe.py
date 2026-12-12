"""What the executor is told about an admitted skill, generated from its record and first-class contract.

* ``tool_description(rec)``: the description of the ``skill__<name>`` tool -- what it does (the author's doc and the
  operations the contract lists), its arguments, when it applies (the contract's preconditions), what is verified
  after it ran (postconditions / effect changes), what it returns, and its evidence level.
* ``brief_lines(recs, instruction)``: the task-start line(s) -- the admitted skills that MATCH the task, as
  ``skill__name(args) -- does ...``, at most ``max_skills`` and ``max_tokens`` (4 characters per token).
* ``match_score(rec, instruction, env_ops)``: how a skill is matched to a task -- the words of the operations and
  entities its contract names (and of its name) that the instruction also uses; a skill whose every operation is
  offered by the task's environment and that names none of the instruction's words still matches weakly (score
  0 < s < 1), a skill with an operation the environment does not offer does not match at all.
* ``refusal_hint(code, ...)``: the actionable sentence that goes with a structured refusal.

Nothing here decides admission or execution; it only renders what the library holds.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

_WORD = re.compile(r"[a-z]{3,}")
_STOP = {"the", "and", "for", "with", "that", "this", "from", "get", "set", "details", "tool", "skill", "does",
         "one", "its", "has", "are", "was", "all", "any", "not", "use", "via", "then", "given", "result", "back",
         "reads", "read", "performs", "arguments"}


def _stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "als", "al", "ed", "es", "s", "e"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: len(w) - len(suf)]
    return w


def words(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(str(text).lower().replace("_", " ")) if w not in _STOP}


def _expr(x: Any) -> str:
    if not isinstance(x, dict):
        return json.dumps(x, default=str)[:40]
    if "lit" in x:
        return json.dumps(x["lit"], default=str)[:40]
    if "param" in x:
        return f"<{x['param']}>"
    if "response" in x:
        r = x["response"]
        return f"response of {r.get('op', '?')}" + (f".{r['path']}" if isinstance(r, dict) and r.get("path") else "") \
            if isinstance(r, dict) else "a response value"
    if "any" in x:
        return "any value"
    return json.dumps(x, default=str)[:40]


def _entity(e: Any) -> str:
    if not isinstance(e, dict):
        return "?"
    args = ", ".join(f"{k}={_expr(v)}" for k, v in (e.get("args") or {}).items())
    return f"{e.get('action') or e.get('type')}({args})"


def pred_text(p: Any) -> str:
    """One predicate of the contract language as a short readable condition ("" for one that says nothing to an
    executor: parameter types, capability and write-count bookkeeping)."""
    if hasattr(p, "to_dict"):
        p = p.to_dict()
    if isinstance(p, dict) and isinstance(p.get("pred"), dict):
        p = p["pred"]
    if not isinstance(p, dict):
        return ""
    op = p.get("pred")
    if op in ("ParamType", "HasCapability", "WritesWithin", "WriteCountAtMost", "OperationAvailable"):
        return ""
    if op == "ParamNonEmpty":
        return f"{p.get('name')} is given"
    if op == "ParamMatches":
        return f"{p.get('name')} matches /{p.get('pattern')}/"
    if op == "ParamIn":
        return f"{p.get('name')} is one of {', '.join(_expr(v) for v in p.get('values') or [])}"
    if op == "ParamCompare":
        return f"{p.get('name')} {p.get('cmp')} {_expr(p.get('value'))}"
    if op == "EntityExists":
        return f"{_entity(p.get('entity'))} exists"
    if op == "FieldEquals":
        return f"{_entity(p.get('entity'))}.{p.get('field')} is {_expr(p.get('value'))}"
    if op == "FieldIn":
        return f"{_entity(p.get('entity'))}.{p.get('field')} is one of " + ", ".join(_expr(v) for v in p.get("values") or [])
    if op == "FieldMatches":
        return f"{_entity(p.get('entity'))}.{p.get('field')} matches /{p.get('pattern')}/"
    if op == "StateChanged":
        frm = f" from {_expr(p['frm'])}" if p.get("frm") is not None else ""
        to = f" to {_expr(p['to'])}" if p.get("to") is not None else ""
        return f"{_entity(p.get('entity'))}.{p.get('field')} changes{frm}{to}"
    if op == "EntityCountChanged":
        return f"{_entity(p.get('collection'))}.{p.get('path')} count changes by {p.get('delta')}"
    if op == "ResponseHas":
        return f"the response of {p.get('op')} has {p.get('path')}"
    if op in ("And", "Or"):
        parts = [t for t in (pred_text(x) for x in p.get("items") or []) if t]
        return (" and " if op == "And" else " or ").join(parts)
    if op == "Not":
        t = pred_text(p.get("item"))
        return f"not ({t})" if t else ""
    return ""


def _join(parts: Iterable[str], limit: int) -> str:
    out, n = [], 0
    for t in dict.fromkeys(x for x in parts if x):
        if n + len(t) > limit and out:
            out.append("...")
            break
        out.append(t)
        n += len(t) + 2
    return "; ".join(out)


def _contract_parts(rec: Any) -> dict[str, Any]:
    c = rec.contract or {}
    effects = [e for e in c.get("effects") or [] if isinstance(e, dict)]
    if not effects:
        effects = [{"op": e.catalogue_id.split(":", 1)[-1] if e.catalogue_id else e.key, "write": e.write}
                   for e in rec.effects]
    changes = [pred_text(ch) for e in effects for ch in e.get("changes") or []]
    return {"writes": list(dict.fromkeys(str(e.get("op")) for e in effects if e.get("write"))),
            "reads": list(dict.fromkeys(str(e.get("op")) for e in effects if not e.get("write"))),
            "pre": [pred_text(x) for x in c.get("pre") or []],
            "post": [pred_text(x) for x in c.get("post") or []] + changes}


def arguments(rec: Any, *, short: bool = False) -> str:
    props = (rec.tool_schema or {}).get("properties") or {}
    req = set((rec.tool_schema or {}).get("required") or [])
    if short:
        return ", ".join(k if k in req else f"{k}?" for k in props)
    return ", ".join(f"{k} ({(v or {}).get('type', 'any')}, {'required' if k in req else 'optional'})"
                     for k, v in props.items()) or "none"


def tool_description(rec: Any, *, limit: int = 1400) -> str:
    """Description of the executor tool of an admitted skill. The author's doc comes first (unchanged, so anything
    keyed on it keeps working); the rest is generated from the contract."""
    cp = _contract_parts(rec)
    doc = " ".join((rec.doc or rec.name).split())[:500]
    lines = [doc, "A VERIFIED PROCEDURE learned from earlier tasks. It runs these environment operations for you: "
             + ", ".join(cp["writes"] + [r for r in cp["reads"] if r not in cp["writes"]])[:300] + "."]
    lines.append(f"Arguments: {arguments(rec)}.")
    pre = _join(cp["pre"], 300)
    lines.append("Applies when: " + (pre if pre else "its arguments name an existing object (no further condition "
                                                     "is known)") + ". If it does not apply it refuses, writes "
                 "nothing and says why.")
    post = _join(cp["post"], 300)
    if post:
        lines.append(f"Checked after the run (on the environment's own answers): {post}.")
    lines.append('Returns JSON: {"ok", "result", "actions" (what it executed), "postconditions"}; ok=false means '
                 "the effect was NOT confirmed -- read the state before going on.")
    lines.append(f"Evidence: {rec.evidence_summary()}. Prefer this tool over doing the same steps by hand.")
    return "\n".join(lines)[:limit]


def match_score(rec: Any, instruction: str, env_ops: Iterable[str] | None = None) -> float:
    cp = _contract_parts(rec)
    ops = cp["writes"] + cp["reads"]
    if env_ops is not None:
        offered = set(env_ops)
        if any(o not in offered for o in ops if " " not in o):      # a plain-tool operation this task does not offer
            return 0.0
    want = words(" ".join(cp["writes"]) + " " + rec.name)
    have = words(instruction)
    hit = len(want & have)
    if hit:
        return 1.0 + hit / max(1, len(want))
    return 0.5 if env_ops is not None and ops else 0.0


def brief_lines(recs: Iterable[Any], instruction: str, *, env_ops: Iterable[str] | None = None, max_skills: int = 5,
                max_tokens: int = 200, prefix: str = "skill__") -> tuple[str, list[dict[str, Any]]]:
    """The task-start text for the matching execute-route skills, and what was matched ([{skill, score}])."""
    env_ops = list(env_ops) if env_ops is not None else None
    scored = sorted(((match_score(r, instruction, env_ops), r) for r in recs),
                    key=lambda x: (-x[0], -int(getattr(x[1], "uses_ok", 0)), x[1].name))
    scored = [(s, r) for s, r in scored if s > 0][:max_skills]
    if not scored:
        return "", []
    head = "Verified procedures available as tools (prefer them over doing the same steps by hand; each checks its " \
           "own result and refuses, writing nothing, when it does not apply):"
    budget = max_tokens * 4 - len(head)
    lines, shown = [], []
    for s, r in scored:
        cp = _contract_parts(r)
        does = ", ".join(cp["writes"]) or " ".join((r.doc or "").split())[:60]
        post = next((t for t in cp["post"] if t), "")[:110]
        line = f"- {prefix}{r.name}({arguments(r, short=True)}) -- does {does}" + (f"; verifies {post}" if post else "")
        line = line[:260]
        if len(line) + 1 > budget:
            break
        budget -= len(line) + 1
        lines.append(line)
        shown.append({"skill": r.name, "score": round(s, 3)})
    if not lines:
        return "", []
    return "\n".join([head] + lines), shown


# ----------------------------------------------------------------------------------------------- SWM3 thick skills
def approx_tokens(text: str) -> int:
    return (len(text) + 3) // 4


def kind_of(rec: Any) -> str:
    """"gather" (read-only lookups), "act" (a compiled decision write) or "" (any other skill)."""
    k = str((getattr(rec, "meta", None) or {}).get("kind") or "")
    return k if k in ("gather", "act") else ""


def unit_group(rec: Any) -> tuple:
    """Decision 4: the unit a skill stands for -- one active skill per group is offered. A gather skill: its root
    lookup. A writing skill: its write operations and, for a specialised skill, its sub-family. Else its name."""
    meta = getattr(rec, "meta", None) or {}
    if kind_of(rec) == "gather":
        return ("gather", str((meta.get("gather") or {}).get("root_op") or rec.unit_key))
    writes = tuple(sorted(e.key for e in rec.effects if e.write))
    if writes:
        return ("write", writes, str(meta.get("subfamily") or ""))
    return ("read", rec.name)


def one_per_unit(recs: Iterable[Any]) -> list[Any]:
    """The best skill of every unit (decision 4). Within a unit: compiled before model-written, higher evidence
    level, more verified uses, newer. A family-level writing skill (every field a parameter: no sub-family) stands
    for all the sub-families of its write operations, so their specialised skills are not offered beside it."""
    from .record import LEVEL_RANK
    recs = list(recs)

    def rank(r: Any) -> tuple:
        return (-int(bool(kind_of(r))), -LEVEL_RANK.get(r.status, 0), -int(getattr(r, "uses_ok", 0)), -r.version,
                r.name)
    best: dict[tuple, Any] = {}
    for r in sorted(recs, key=rank):
        best.setdefault(unit_group(r), r)
    general = {g[1] for g in best if g[0] == "write" and not g[2]}
    return [r for g, r in best.items() if not (g[0] == "write" and g[2] and g[1] in general)]


def enums_of(rec: Any) -> dict[str, list[Any]]:
    """Parameter -> allowed values, from the contract's ``ParamIn`` preconditions (literal values only)."""
    out: dict[str, list[Any]] = {}
    for x in (rec.contract or {}).get("pre") or []:
        p = x.get("pred") if isinstance(x, dict) and isinstance(x.get("pred"), dict) else x
        if isinstance(p, dict) and p.get("pred") == "ParamIn":
            vals = [v["lit"] for v in p.get("values") or [] if isinstance(v, dict) and "lit" in v]
            if vals:
                out[str(p.get("name"))] = vals
    return out


def thick_schema(rec: Any) -> dict[str, Any]:
    """The tool schema of the thick surface. The values a categorical parameter was VALIDATED on are named in the
    parameter's description, not as a schema ``enum``: they are what earlier tasks happened to need, not the
    environment's whole vocabulary, and the executor must stay free to make another documented choice by hand."""
    sch = json.loads(json.dumps(rec.tool_schema or {"type": "object", "properties": {}}))
    for k, vals in enums_of(rec).items():
        if isinstance((sch.get("properties") or {}).get(k), dict):
            sch["properties"][k]["description"] = "validated so far: " + ", ".join(str(v) for v in vals)
    return sch


def thick_description(rec: Any, *, limit: int = 520) -> str:
    """A SHORT tool description (the whole skill surface of a task is bounded): what it does in one line and when
    to use it. Compiled skills: their generated one-line doc."""
    doc = " ".join((rec.doc or rec.name).split())
    k = kind_of(rec)
    if k == "gather":
        txt = doc + " Call it first, instead of making these lookups one by one; read-only, verified on earlier tasks."
    elif k == "act":
        en = "; ".join(f"{p} validated so far: {', '.join(str(v) for v in vs)}" for p, vs in enums_of(rec).items())
        op = str(((rec.meta.get("compiled") or {}).get("spec") or {}).get("op") or "the plain tool")
        txt = doc + " Use it for this decision instead of the plain call." + \
            (f" {en} (for any other documented value it refuses, writing nothing: then call {op} yourself)."
             if en else "")
    else:
        cp = _contract_parts(rec)
        pre = _join(cp["pre"], 160)
        txt = doc[:220] + " Runs: " + ", ".join(cp["writes"] + [r for r in cp["reads"] if r not in cp["writes"]])[:160] \
            + "." + (f" Applies when: {pre}." if pre else "") + " Verified procedure; refuses, writing nothing, when " \
            "it does not apply."
    return txt[:limit]


def thick_brief(recs: Iterable[Any], *, prefix: str = "skill__", max_tokens: int = 220) -> str:
    """Task-start text of the thick surface: the gather skill is named FIRST ("Start with ..."), then the act
    skills; nothing else."""
    recs = list(recs)
    gather = [r for r in recs if kind_of(r) == "gather"]
    acts = [r for r in recs if kind_of(r) != "gather"]
    if not recs:
        return ""
    lines = ["Verified procedures learned from earlier tasks are offered as tools. Use them instead of doing the "
             "same steps by hand:"]
    for r in gather:
        spec = ((r.meta.get("compiled") or {}).get("spec")) or {}
        n = 1 + len(spec.get("reads") or []) + len(spec.get("consts") or [])
        ops = list(dict.fromkeys([spec.get("root", {}).get("op")] + [x["op"] for x in spec.get("reads") or []]
                                 + [x["op"] for x in spec.get("consts") or []]))
        lines.append(f"- Start with {prefix}{r.name}({arguments(r, short=True)}): it performs the lookups this "
                     f"kind of request needs (up to {n}: {', '.join(o for o in ops if o)}) in one call and returns "
                     "their answers. Do not repeat those lookups yourself.")
    if acts:
        lines.append("- Then decide, and make the decision with " + ", ".join(
            f"{prefix}{r.name}({arguments(r, short=True)})" for r in acts) + " (each performs the write, reads it "
            "back and verifies it).")
    text = "\n".join(lines)
    return text[: max_tokens * 4]


_HINTS = {
    "ARGUMENT_TYPE": "Fix the arguments (see the tool's schema) and call it again; nothing was written.",
    "PRECONDITION_FALSE": "This procedure does not apply to the current state. Nothing was written: decide what the "
                          "state calls for and do the steps yourself with the ordinary tools.",
    "PRECONDITION_UNKNOWN": "Its applicability could not be established from what is readable. Nothing was written: "
                            "read the object it acts on, then either call it again or do the steps yourself.",
}
_UNAVAILABLE = "This procedure is not available in this task. Nothing was written: do the steps yourself with the " \
               "ordinary tools."


def refusal_hint(code: str, *, establish: list[dict[str, Any]] | None = None) -> str:
    hint = _HINTS.get(code, _UNAVAILABLE)
    if code == "PRECONDITION_FALSE" and establish:
        first = next((e for e in establish if e.get("skill")), None)
        if first is not None:
            hint += f" The procedure skill__{first['skill']} can establish the missing condition."
    return hint


FAILED_HINT = ("The effect was NOT confirmed and this procedure has been taken out of service. Read the current "
               "state with the ordinary tools, then finish the task by hand (do not repeat a write that already "
               "took effect).")

__all__ = ["tool_description", "brief_lines", "match_score", "pred_text", "refusal_hint", "arguments", "words",
           "FAILED_HINT", "approx_tokens", "kind_of", "unit_group", "one_per_unit", "enums_of", "thick_schema",
           "thick_description", "thick_brief"]
