"""Deterministic check of the block learner's rules against the table of ALL graded episodes (no LLM).

A rule carries, next to its prose, a machine-checkable situation ``when`` -- a list of conditions over the fields
the agent LOOKED UP in the episode (the scalar fields of the JSON answers of its read actions before its decision):

    [{"field": "<field>", "op": "=", "value": "<value>"}, {"field": "<numeric field>", "op": "<=", "value": <number>},
     {"field": "<lookup>.<field>", "op": "in", "value": ["<value 1>", "<value 2>"]}]

and the decision it prescribes (``decision_action`` + ``decision_args``).

Fields. A field is named as the lookup returned it. When two lookups of one episode return the same field name with
DIFFERENT values, the bare name is ambiguous there: every field is also kept under ``<lookup>.<field>``, a rule
must use that qualified name (a write with the bare name is refused), and a bare name in an old rule holds when any
of the lookups' values satisfies it.

A condition on an episode is TRUE, FALSE or UNKNOWN (the field was not looked up). An episode is INSIDE a rule when
every condition is true, OUTSIDE when some condition is false, and POSSIBLY inside when none is false but some is
unknown. For every graded episode inside (and not before the rule's ``valid_from``):

  * support        -- the episode took the rule's decision and scored 100;
  * contradiction  -- it took the rule's decision and scored below 100 ("same"), or took another decision and
                      scored 100 ("other");
  * anything else (another decision that scored below 100) says nothing about the rule.
A possibly-inside episode with the outcome of a contradiction is a POSSIBLE contradiction: it never counts as
inside, but it is not ignored either (see S4).

Status (computed, never claimed): ``contradicted`` when any contradiction exists; otherwise ``settled`` with at
least ``MIN_SUPPORT`` supports AND no open settle requirement, else ``tentative`` (the open requirements are listed
with the rule, ``unverified``). The check is repeated after every graded episode (``swm2.learner.block.recheck``)
with ALL requirements, so nothing is promoted that could not be written as it stands.

Write-time requirements (``write_errors``; a write that fails one is refused with the reason):
  1. the situation matches at least one graded episode (a rule has evidence inside its own situation);
  2. no contradiction inside it;
  3. every value of an ``in`` / ``=`` list is covered by a matching episode, and when some listed values have a
     support and others have none, the unconfirmed ones do not ride along (they go into a rule of their own);
  4. a numeric bound is backed by a contrast: some graded episode that satisfies the other conditions but lies on
     the other side of the bound and shows a different outcome (the rule's decision below 100 there, or another
     decision at 100). A bound without one is not something the graded outcomes show;
  5. no bare field name that is ambiguous (see Fields).

Settle requirements (``settle_issues``; an open one keeps the rule tentative, at write time AND at every recheck):
  S1. requirements 3 and 4 hold on the table as it is now (a list value that still has no 100 of its own keeps the
      whole rule tentative until the learner splits it off);
  S2. contrast: for every condition, the graded episodes just outside it (the other conditions hold, this one is
      false) include one with a different outcome. A condition with no episode outside it restricts nothing that
      was observed and is fine; one whose outside episodes all behave like the inside is not shown to matter;
  S3. entity coverage: when every support is about ONE entity (a looked-up field whose value was itself the
      argument of a lookup) and the rule does not name that field with ``=`` / ``in``, the rule would generalise
      from one entity to all;
  S4. possible contradictions: a possibly-inside episode with the outcome of a contradiction blocks ``settled``
      until ``MIN_SUPPORT`` supports NEWER than it exist.

``valid_from`` (the learner's ``since_t``, a claimed policy change) limits the check to episodes from that stream
position on. It is accepted only with evidence of an actual change (``change_evidence``): two graded episodes in
the SAME situation -- inside the rule, about the same shared entities, equal on every field the rule conditions on
with a list or an exclusion, and the later one not further inside any numeric bound of the rule than the earlier
one (``same_situation``) -- of which the earlier (before ``since_t``) scored 100
with a decision and the later (from ``since_t`` on) scored below 100 with that decision or 100 with another. That
the unrestricted check is contradicted is NOT such evidence. The episodes a ``valid_from`` removes from the check
are kept with the rule (``erased``) and shown to learner and executor.

Only what the agent saw (its own lookups and decision) and the scalar score enter; nothing here reads grader
internals, task categories or task ids.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

MIN_SUPPORT = 2
CASE_V = 5               # format of a stored case (``case_of``); older ones are rebuilt from the record files
OPS = ("=", "!=", "in", "not_in", ">", ">=", "<", "<=")
_ALIASES = {"==": "=", "eq": "=", "is": "=", "ne": "!=", "<>": "!=", "not in": "not_in", "notin": "not_in",
            "nin": "not_in", "gt": ">", "ge": ">=", "gte": ">=", "lt": "<", "le": "<=", "lte": "<=", "≤": "<=",
            "≥": ">=", "≠": "!="}
_NUM_OPS = (">", ">=", "<", "<=")
MAX_CONDITIONS = 8
MAX_VALUES = 24
FACT_CHARS = 80
_OTHER_SIDE = {">": "<=", ">=": "<", "<": ">=", "<=": ">"}


# ================================================================================================ cases
def _scalar(v: Any) -> bool:
    return v is not None and not isinstance(v, (dict, list))


def own_arg_pairs(steps: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """(argument name, value) of every lookup of an episode: what identifies the objects the request is about. A
    decision argument is 'the case's own id' exactly when the same name and value was the argument of a lookup --
    never because its text happens to occur in the request."""
    return {(str(k), str(v)) for s in steps if s.get("read") for k, v in (s.get("args") or {}).items() if _scalar(v)}


def decision_args(step: dict[str, Any], own: set[tuple[str, str]]) -> dict[str, Any]:
    return {k: v for k, v in (step.get("args") or {}).items() if _scalar(v) and (str(k), str(v)) not in own}


NEST_DEPTH = 3
NEST_MAX = 60            # nested facts kept per lookup answer


def _mentioned(v: Any, text: str) -> bool:
    v = str(v)
    return len(v) >= 4 and v in text


def nested_facts(o: dict[str, Any], text: str) -> dict[str, Any]:
    """Scalar facts BELOW the top level of a lookup answer, named so that they mean the same thing in every
    request: a plain sub-object is ``parent/key``; in a collection (a dict keyed by ids, or a list of objects)
    only the members THE REQUEST REFERS TO are kept -- a member whose key, or one of whose scalar values, occurs
    in the request text -- as ``parent@req1``, ``parent@req2`` in the order the request mentions them; a list
    with a single object is ``parent@only``. Other members are particular to one request and are not facts a
    rule could condition on."""
    out: dict[str, Any] = {}

    def pos(key: str, member: Any) -> int | None:
        hits = [text.find(str(key))] if _mentioned(key, text) else []
        if isinstance(member, dict):
            hits += [text.find(str(x)) for x in member.values() if _scalar(x) and not isinstance(x, (bool, float))
                     and _mentioned(x, text)]
        return min(hits) if hits else None

    def walk(x: Any, prefix: str, depth: int) -> None:
        if depth > NEST_DEPTH or len(out) >= NEST_MAX:
            return
        if isinstance(x, dict):
            subs = {k: v for k, v in x.items() if isinstance(v, dict)}
            # a dict whose values are all objects is a collection keyed by ids
            if subs and len(subs) == len(x) and len(x) >= 1 and prefix:
                ms = sorted((p, str(k)) for k, v in subs.items() if (p := pos(str(k), v)) is not None)
                for i, (_, k) in enumerate(ms[:3], 1):
                    walk(subs[k], f"{prefix}@req{i}", depth + 1)
                return
            for k, v in x.items():
                name = f"{prefix}/{k}" if prefix else str(k)
                if _scalar(v):
                    if prefix:
                        out.setdefault(name, v if isinstance(v, (int, float, bool)) else str(v)[:FACT_CHARS])
                elif isinstance(v, (dict, list)):
                    walk(v, name, depth + 1)
        elif isinstance(x, list) and prefix:
            objs = [m for m in x if isinstance(m, dict)]
            if len(objs) == 1 and len(x) == 1:
                walk(objs[0], f"{prefix}@only", depth + 1)
                return
            ms = sorted(((p, i) for i, m in enumerate(objs) if (p := pos("", m)) is not None))
            for n, (_, i) in enumerate(ms[:3], 1):
                walk(objs[i], f"{prefix}@req{n}", depth + 1)
            if objs:
                out.setdefault(f"{prefix}/count", len(x))
    walk(o, "", 0)
    return out


def case_of(rec: dict[str, Any]) -> dict[str, Any]:
    """The compact, checkable form of an episode record: the facts looked up BEFORE the first decision, the fields
    among them that name an entity (their value was the argument of a lookup), and the decision calls (successful
    writes; a bare closing call next to a real one is dropped). ``facts`` holds every field as ``<lookup>.<field>``
    (first answer of that lookup) and, when no two lookups disagree about it, also under its bare name. Facts below
    the top level of an answer are kept as ``nested_facts`` names them. ``first`` is the first lookup that answered
    with an object and the names of its non-scalar members (what ``kind_of`` builds the request type from)."""
    facts: dict[str, Any] = {}
    clash: set[str] = set()
    first: dict[str, Any] = {}
    lk: list[list[Any]] = []            # every object lookup before the decision: [tool, scalar args, top-level scalars]
    parts: dict[str, list[dict[str, Any]]] = {}   # list-of-objects members of the first answer (their scalars)
    text = str(rec.get("instruction") or "")
    writes = [s for s in rec["steps"] if not s["read"] and s["ok"]]
    first_write = next((i for i, s in enumerate(rec["steps"]) if not s["read"] and s["ok"]), len(rec["steps"]))
    before = rec["steps"][:first_write]
    for s in before:
        if not (s["read"] and s["ok"]):
            continue
        try:
            o = json.loads(s["obs"])
        except (ValueError, TypeError):
            continue
        if isinstance(o, dict):
            if not first:
                first = {"tool": s["action"], "struct": sorted(str(k) for k, v in o.items()
                                                               if isinstance(v, (dict, list)) and v)}
                for k, v in o.items():
                    if isinstance(v, list) and 2 <= len(v) <= PARTS_MAX and all(isinstance(m, dict) for m in v):
                        parts[str(k)] = [{str(a): (b if isinstance(b, (int, float, bool)) else str(b)[:FACT_CHARS])
                                          for a, b in m.items() if _scalar(b)} for m in v]
            flat = {str(k): v for k, v in o.items() if _scalar(v)}
            one = [s["action"], {str(k): v for k, v in (s.get("args") or {}).items() if _scalar(v)},
                   {k: (v if isinstance(v, (int, float, bool)) else str(v)[:FACT_CHARS]) for k, v in flat.items()}]
            if len(lk) < LK_MAX and not any(x[:2] == one[:2] for x in lk):   # the first answer of a lookup
                lk.append(one)
            try:
                flat.update(nested_facts(o, text))
            except Exception:  # noqa: BLE001 -- an odd answer shape costs its nested facts, never the case
                pass
            for k, v in flat.items():
                val = v if isinstance(v, (int, float, bool)) else str(v)[:FACT_CHARS]
                facts.setdefault(f"{s['action']}.{k}", val)
                if k in clash:
                    continue
                if k not in facts:
                    facts[k] = val
                elif not _same(facts[k], val):
                    del facts[k]
                    clash.add(k)
    looked = {str(v) for s in before if s["read"] for v in (s.get("args") or {}).values() if _scalar(v)}
    entities = sorted(k for k, v in facts.items() if "." not in k and str(v) in looked)
    own = own_arg_pairs(rec["steps"])
    decs = [[s["action"], decision_args(s, own)] for s in writes if s["args"] or len(writes) == 1]
    calls = [[s["action"], s["args"]] for s in writes if (s["args"] or len(writes) == 1)
             and len(json.dumps(s["args"], default=str)) <= CALL_CHARS]
    return {"id": rec["id"], "t": int(rec["t"]), "score": float(rec["score"]), "facts": facts, "decisions": decs,
            "entities": entities, "first": first, "lk": lk, "parts": parts, "calls": calls,
            "last": writes[-1]["action"] if writes else None, "words": words_of(text),
            "text": _STAMP_RE.sub("", text)[:TEXT_CHARS], "v": CASE_V}


PARTS_MAX = 12           # members of a list that can be the parts of a request
LK_MAX = 16
CALL_CHARS = 1600
WORDS_MAX = 80
TEXT_CHARS = 700         # the request text kept with a case (generic text features, ``explore.request_features``)
_STAMP_RE = re.compile(r"^\s*Current timestamp:\s*\d+\s*", re.I)


def words_of(text: str) -> list[str]:
    """The wording of a request: its distinct lower-case words of three or more letters (no digits, so no ids or
    amounts), in order of first use."""
    return list(dict.fromkeys(re.findall(r"(?<![a-z0-9_])[a-z]{3,}(?![a-z0-9_])",
                                         _STAMP_RE.sub("", str(text or "")).lower())))[:WORDS_MAX]


# ================================================================================================ parts
def composite_member(case: dict[str, Any], spec: dict[str, Any] | None) -> str | None:
    """The member of the first answer that lists the PARTS of this request (ranked alternatives, batch lines):
    a list of objects under a name that marks a multi-part request (``spec["rare"]``), or None."""
    ps = case.get("parts") or {}
    return next((k for k in (spec or {}).get("rare") or [] if k in ps), None)


def _tie_values(m: dict[str, Any]) -> set[str]:
    return {v for v in m.values() if isinstance(v, str) and len(v) >= 4}


def part_cases(case: dict[str, Any], member: str) -> list[dict[str, Any]]:
    """The parts of a multi-part case, each with ITS OWN looked-up facts, named exactly as a single request names
    them: the answers of the lookups that are about no particular part (the case itself, the account), then the
    part's own scalars under the first lookup's names (a leg's amount is ``amount``), then the answers of the
    lookups whose argument is one of the part's own values (the payee of that leg). A lookup about another part
    never enters. -> [{"n", "label", "member", "facts"}]"""
    ms = (case.get("parts") or {}).get(member) or []
    tool = (case.get("first") or {}).get("tool") or ""
    tied_any = set().union(*[_tie_values(m) for m in ms]) if ms else set()
    out = []
    for n, m in enumerate(ms, 1):
        facts: dict[str, Any] = {}
        clash: set[str] = set()

        def add(lookup: str, flat: dict[str, Any], override: bool = False) -> None:
            for k, v in flat.items():
                if override:
                    facts[f"{lookup}.{k}"] = v
                    facts[k] = v
                    clash.discard(k)
                    continue
                facts.setdefault(f"{lookup}.{k}", v)
                if k in clash:
                    continue
                if k not in facts:
                    facts[k] = v
                elif not _same(facts[k], v):
                    del facts[k]
                    clash.add(k)
        mine = _tie_values(m)
        for lookup, args, flat in case.get("lk") or []:
            if not ({str(v) for v in args.values()} & tied_any):
                add(lookup, flat)
        add(tool, m, override=True)
        for lookup, args, flat in case.get("lk") or []:
            if {str(v) for v in args.values()} & mine:
                add(lookup, flat)
        key = next((k for k, v in m.items() if isinstance(v, int) and not isinstance(v, bool) and v == n), None)
        out.append({"n": n, "key": key, "label": f"{key or member} {n}", "member": dict(m), "facts": facts})
    return out


def _call_agrees(call: tuple[str, dict[str, Any]] | list[Any], action: str, dargs: dict[str, Any]) -> bool:
    return call[0] == action and all(k in call[1] and _same(call[1][k], v) for k, v in (dargs or {}).items())


COMBO_MODES = ("first_pass", "each")


def combo_predict(combo: dict[str, Any], parts: list[dict[str, Any]], outs: list[tuple[str, dict[str, Any]] | None]
                  ) -> tuple[list[Any] | None, bool]:
    """What a combination rule decides from the per-part decisions ``outs`` (None = no rule decides that part).
    -> (the call [action, args] or None when an undecided part stands in the way, fully determined?)"""
    da = combo["decision_action"]
    if combo["mode"] == "first_pass":
        for p, o in zip(parts, outs):
            if o is None:
                return None, False
            if o[0] == combo["pass_decision"]:
                return [da, {combo["index_arg"]: p["member"].get(combo["index_arg"], p["n"])}], True
        if combo.get("fallback") == "part1" and outs:
            return [outs[0][0], dict(outs[0][1])], True
        return None, False
    if any(o is None for o in outs):
        return None, False
    items = []
    for p, o in zip(parts, outs):
        act = (combo.get("item_actions") or {}).get(o[0])
        if act is None:
            return None, False
        ik = combo["index_arg"]
        items.append({ik: p["member"].get(ik, p["n"]), combo.get("action_key") or "action": act, **dict(o[1])})
    return [da, {combo["list_arg"]: items}], True


def combo_judge(combo: dict[str, Any], parts: list[dict[str, Any]], outs: list[tuple[str, dict[str, Any]] | None],
                calls: list[list[Any]]) -> tuple[bool, bool, list[str]]:
    """A recorded decision against a combination rule and the per-part decisions. -> (consistent?, determined?,
    what speaks against it). An undecided part (None) is compatible with anything; ``determined`` says that no
    undecided part was involved, so that a consistent decision IS the system's decision."""
    da, why = combo["decision_action"], []
    call = next((c for c in calls if c[0] == da), None)
    if combo["mode"] == "first_pass":
        ia, pd = combo["index_arg"], combo["pass_decision"]
        if call is not None:
            chosen = call[1].get(ia)
            idx = next((i for i, p in enumerate(parts) if _same(p["member"].get(ia, p["n"]), chosen)), None)
            if idx is None:
                return False, True, [f"{da}({ia}={chosen}) names no part"]
            for i in range(idx):
                if outs[i] is not None and outs[i][0] == pd:
                    why.append(f"{parts[i]['label']} is decided {pd} and comes first")
            if outs[idx] is not None and outs[idx][0] != pd:
                why.append(f"{parts[idx]['label']} is decided {call_text(*outs[idx])}, not {pd}")
            return not why, all(o is not None for o in outs[: idx + 1]), why
        whole = calls[0] if calls else None
        if whole is None:
            return False, False, ["no decision"]
        for p, o in zip(parts, outs):
            if o is not None and o[0] == pd:
                why.append(f"{p['label']} is decided {pd}")
        if combo.get("fallback") == "part1" and outs and outs[0] is not None and outs[0][0] != pd \
                and not _call_agrees(whole, outs[0][0], outs[0][1]):
            why.append(f"{parts[0]['label']} is decided {call_text(*outs[0])}")
        return not why, all(o is not None for o in outs) and combo.get("fallback") == "part1", why
    if call is None:
        return False, True, [f"no {da} call"]
    ik, ak = combo["index_arg"], combo.get("action_key") or "action"
    items = call[1].get(combo["list_arg"])
    items = items if isinstance(items, list) else []
    for p, o in zip(parts, outs):
        it = next((x for x in items if isinstance(x, dict) and _same(x.get(ik), p["member"].get(ik, p["n"]))), None)
        if it is None:
            why.append(f"{p['label']} has no entry")
            continue
        if o is None:
            continue
        act = (combo.get("item_actions") or {}).get(o[0])
        if act is None or not _same(it.get(ak), act) or any(not _same(it.get(k), v) for k, v in o[1].items()):
            why.append(f"{p['label']} is decided {call_text(*o)}")
    return not why, all(o is not None for o in outs), why


def combo_check(combo: dict[str, Any], rows: list[dict[str, Any]], *, min_support: int = MIN_SUPPORT
                ) -> dict[str, Any]:
    """The combination rule over the recorded multi-part cases of its type. ``rows``: per case {"case", "parts",
    "outs"}. support = the recorded decision is what rule + per-part decisions allow and it scored 100;
    contradiction = it is what they fully determine and scored below 100 ("same"), or it is something they
    exclude and scored 100 ("other")."""
    out: dict[str, Any] = {"matched": [], "support": [], "contra_same": [], "contra_other": [], "why": {}}
    for r in rows:
        c = r["case"]
        ok, det, why = combo_judge(combo, r["parts"], r["outs"], c.get("calls") or [])
        out["matched"].append(c["id"])
        full = c["score"] >= 1.0
        if ok and full:
            out["support"].append(c["id"])
        elif ok and det:
            out["contra_same"].append(c["id"])
            out["why"][c["id"]] = ["it is exactly what the rule and the per-part decisions give"]
        elif not ok and full:
            out["contra_other"].append(c["id"])
            out["why"][c["id"]] = why
    out["status"] = ("contradicted" if out["contra_same"] or out["contra_other"] else
                     "settled" if len(out["support"]) >= min_support else "tentative")
    return out


def combo_text(combo: dict[str, Any], unit: str = "part") -> str:
    da = combo["decision_action"]
    if combo["mode"] == "first_pass":
        return (f"{da}({combo['index_arg']}=<the FIRST {unit} whose own decision is {combo['pass_decision']}>)"
                + (f"; if no {unit} is, make the decision of {unit} 1 for the whole case"
                   if combo.get("fallback") == "part1" else ""))
    m = ", ".join(f"{k} -> {v}" for k, v in (combo.get("item_actions") or {}).items())
    return (f"{da}({combo['list_arg']}=[one entry per {unit}: {combo['index_arg']}, "
            f"{combo.get('action_key') or 'action'} = its own decision ({m}), plus that decision's arguments])")


# ================================================================================================ intent
INTENT_MIN_LABELLED = 10
INTENT_MIN_ACC = 0.55
INTENT_NAME_BONUS = 3.0
INTENT_FREEZE_CASES = 60
INTENT_VOCAB = 400


def closing_tool(cases: list[dict[str, Any]]) -> str | None:
    """The decision tool that merely closes a request: the last call of at least 80% of the cases that decided."""
    n: dict[str, int] = {}
    m = 0
    for c in cases:
        if c.get("last"):
            m += 1
            n[c["last"]] = n.get(c["last"], 0) + 1
    best = max(sorted(n), key=lambda k: n[k], default=None)
    return best if best is not None and n[best] >= 0.8 * m else None


def intent_label(case: dict[str, Any], closing: str | None) -> str | None:
    """The decision tool a case attempted, other than the closing call (None: it only closed -- a refusal)."""
    return next((a for a, _ in case.get("calls") or [] if a != closing), None)


def _nb(model: dict[str, Any], words: list[str], minus: str | None = None) -> str | None:
    """The label the wording speaks for: per present word the smoothed log-odds of the label against the others
    (words seen in fewer than two labelled requests say nothing), plus a fixed bonus when the request uses a
    word of the tool's own name that no other tool shares (``cancel`` for cancel_pending_order). ``minus``:
    leave one request of that label (with these words) out."""
    ws = set(words)
    labels = model["labels"]
    tot_n = sum(labels.values()) - (1 if minus else 0)
    tk: dict[str, int] = {}
    for lab in labels:
        for t in set(lab.split("_")):
            tk[t] = tk.get(t, 0) + 1
    best, arg = None, None
    for lab in sorted(labels):
        n = labels[lab] - (1 if lab == minus else 0)
        if n <= 0:
            continue
        sc = sum(INTENT_NAME_BONUS for t in set(lab.split("_"))
                 if tk[t] == 1 and len(t) >= 4 and any(w[:5] == t[:5] for w in ws))
        for w in ws:
            tot = model["tot"].get(w, 0) - (1 if minus else 0)
            if tot < 2:
                continue
            k = model["df"][lab].get(w, 0) - (1 if lab == minus else 0)
            sc += math.log(((k + 0.5) / (n + 1.0)) / ((tot - k + 0.5) / (tot_n - n + 1.0)))
        if best is None or sc > best:
            best, arg = sc, lab
    return arg


def intent_model(cases: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Request INTENT from the wording: the decision tools the agent attempted (not the closing call) are the
    labels, a small word model predicts them from the request text. It is used only when the wording really
    tells the tools apart: at least INTENT_MIN_LABELLED labelled requests, three labels, leave-one-out accuracy
    >= INTENT_MIN_ACC, and at least two labels whose requests mostly USE a word of the tool's own name that no
    other tool shares ("cancel", "return"). Where the tools are the possible ANSWERS to one kind of request
    (approve / deny / escalate) the requests do not name them and no intent exists."""
    closing = closing_tool(cases)
    lab = [(c, x) for c in cases if (x := intent_label(c, closing)) is not None and c.get("words")]
    labels: dict[str, int] = {}
    for _, x in lab:
        labels[x] = labels.get(x, 0) + 1
    labels = {k: v for k, v in labels.items() if v >= 2}
    lab = [(c, x) for c, x in lab if x in labels]
    if len(lab) < INTENT_MIN_LABELLED or len(labels) < 3:
        return None
    tk: dict[str, int] = {}
    for x in labels:
        for t in set(x.split("_")):
            tk[t] = tk.get(t, 0) + 1
    named: dict[str, int] = {}
    for c, x in lab:
        ws = set(c["words"])
        if any(tk[t] == 1 and len(t) >= 4 and any(w[:5] == t[:5] for w in ws) for t in set(x.split("_"))):
            named[x] = named.get(x, 0) + 1
    if sum(1 for x, n in labels.items() if named.get(x, 0) >= 0.5 * n) < 2:
        return None   # the requests do not name what the tools do: the tools are answers, not intents
    tot: dict[str, int] = {}
    df: dict[str, dict[str, int]] = {k: {} for k in labels}
    for c, x in lab:
        for w in set(c["words"]):
            tot[w] = tot.get(w, 0) + 1
            df[x][w] = df[x].get(w, 0) + 1
    keep = set(sorted((w for w, k in tot.items() if k >= 2), key=lambda w: (-tot[w], w))[:INTENT_VOCAB])
    model = {"labels": labels, "df": {k: {w: v for w, v in d.items() if w in keep} for k, d in df.items()},
             "tot": {w: v for w, v in tot.items() if w in keep}, "closing": closing, "n": len(lab)}
    hit = sum(1 for c, x in lab if _nb(model, c["words"], minus=x) == x)
    model["acc"] = round(hit / len(lab), 3)
    return model if model["acc"] >= INTENT_MIN_ACC else None


def intent_of(case: dict[str, Any], model: dict[str, Any]) -> str:
    return _nb(model, case.get("words") or []) or "?"


# ================================================================================================ request types
KIND_FIELD = "_kind"
KIND_MAX_VALUES = 6
KIND_MIN_CASES = 8
KIND_FREEZE_CASES = 24


def _label(v: Any) -> bool:
    """An enumerated label (a kind, a status): a short string without digits. Dates, amounts and ids have digits."""
    return isinstance(v, str) and 0 < len(v) <= 40 and not any(ch.isdigit() for ch in v)


def kind_spec(cases: list[dict[str, Any]]) -> dict[str, Any] | None:
    """What a request TYPE is made of: the lookup that most often answers first with an object; its top-level
    LABEL fields (strings without digits) with 2..KIND_MAX_VALUES distinct values that nearly every such answer
    has (an enumerated 'kind' / 'status'); and its non-scalar members that only some answers have (a request that
    comes in several parts). None until KIND_MIN_CASES cases exist. ``n`` is the number of cases it was made
    from (``block.with_kinds`` recomputes it until KIND_FREEZE_CASES and then keeps it)."""
    firsts = [c["first"] for c in cases if c.get("first")]
    if len(firsts) < KIND_MIN_CASES:
        return None
    n: dict[str, int] = {}
    for f in firsts:
        n[f["tool"]] = n.get(f["tool"], 0) + 1
    tool = max(sorted(n), key=lambda k: n[k])
    mine = [c for c in cases if (c.get("first") or {}).get("tool") == tool]
    vals: dict[str, list[Any]] = {}
    for c in mine:
        for k, v in c["facts"].items():
            if k.startswith(tool + ".") and "/" not in k and "@" not in k:
                vals.setdefault(k[len(tool) + 1:], []).append(v)
    fields = sorted(k for k, vs in vals.items() if all(_label(v) for v in vs)
                    and 2 <= len(set(vs)) <= KIND_MAX_VALUES and len(vs) >= 0.8 * len(mine))
    return {"tool": tool, "fields": fields, "rare": rare_members(cases, tool), "n": len(firsts)}


def rare_members(cases: list[dict[str, Any]], tool: str) -> list[str]:
    """Non-scalar members of the first lookup's answer that at most half of the answers have."""
    mine = [c for c in cases if (c.get("first") or {}).get("tool") == tool]
    sn: dict[str, int] = {}
    for c in mine:
        for k in c["first"].get("struct") or []:
            sn[k] = sn.get(k, 0) + 1
    return sorted(k for k, m in sn.items() if m <= 0.5 * len(mine))


def kind_of(case: dict[str, Any], spec: dict[str, Any] | None) -> str:
    """The request type of a case under ``spec`` (readable: the executor checks it against what it looked up)."""
    if not spec:
        return "any"
    first = case.get("first") or {}
    if spec.get("intent"):   # typed by what the request asks for; a multi-part marker is kept
        parts = [f"intent={intent_of(case, spec['intent'])}"]
        parts += [f"with {k}" for k in spec["rare"] if k in (first.get("struct") or [])
                  and first.get("tool") == spec["tool"]]
        return ", ".join(parts)
    if first.get("tool") != spec["tool"]:
        return "other"
    parts = [f"{f}={case['facts'].get(spec['tool'] + '.' + f, '?')}" for f in spec["fields"]]
    parts += [f"with {k}" for k in spec["rare"] if k in (first.get("struct") or [])]
    return ", ".join(parts) or "any"


# ================================================================================================ conditions
def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


def _same(a: Any, b: Any) -> bool:
    x, y = _num(a), _num(b)
    if x is not None and y is not None:
        return x == y
    return str(a).strip().lower() == str(b).strip().lower()


def normalize_when(when: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """-> (conditions in canonical form, errors). Accepts a list of {field, op, value} (or its JSON text)."""
    if isinstance(when, str):
        try:
            when = json.loads(when)
        except ValueError:
            return [], ["when must be a list of {field, op, value} conditions"]
    if isinstance(when, dict):
        when = [when]
    if not isinstance(when, list) or not when:
        return [], ["when is required: a non-empty list of {field, op, value} conditions over looked-up fields"]
    if len(when) > MAX_CONDITIONS:
        return [], [f"when has {len(when)} conditions; at most {MAX_CONDITIONS}"]
    out, errs = [], []
    for c in when:
        if not isinstance(c, dict) or not str(c.get("field", "")).strip():
            errs.append(f"bad condition {c!r}: needs field, op, value")
            continue
        op = str(c.get("op", "=")).strip().lower()
        op = _ALIASES.get(op, op)
        v = c.get("value")
        if op not in OPS:
            errs.append(f"condition on {c['field']}: unknown op {c.get('op')!r} (use one of {' '.join(OPS)})")
            continue
        if op in ("=", "!=") and isinstance(v, list):
            op = "in" if op == "=" else "not_in"
        if op in ("in", "not_in"):
            v = v if isinstance(v, list) else [v]
            v = [x for x in v if _scalar(x)][:MAX_VALUES]
            if not v:
                errs.append(f"condition on {c['field']}: '{op}' needs a list of values")
                continue
        elif op in _NUM_OPS:
            if _num(v) is None:
                errs.append(f"condition on {c['field']}: '{op}' needs a number, got {v!r}")
                continue
            v = _num(v)
        elif not _scalar(v):
            errs.append(f"condition on {c['field']}: value is required")
            continue
        out.append({"field": str(c["field"]).strip(), "op": op, "value": v})
    return out, errs


def values_of(field: str, facts: dict[str, Any]) -> list[Any]:
    """The looked-up value(s) of a field: its own entry, else (a bare name two lookups disagree about) the value
    of every ``<lookup>.<field>``; [] when it was not looked up. A DERIVED field ``a+b`` / ``a-b`` (two numeric
    looked-up fields) has a value when both were looked up."""
    if field in facts:
        return [facts[field]]
    for sign in ("+", "-"):
        if sign in field[1:]:
            a, _, b = field.partition(sign) if sign == "+" else field.rpartition(sign)
            xa, xb = values_of(a.strip(), facts), values_of(b.strip(), facts)
            if len(xa) == 1 and len(xb) == 1 and _num(xa[0]) is not None and _num(xb[0]) is not None:
                return [round(_num(xa[0]) + _num(xb[0]) if sign == "+" else _num(xa[0]) - _num(xb[0]), 4)]
            if sign == "+":
                return []
    if "." in field:
        return []
    suffix = "." + field
    return [v for k, v in facts.items() if k.endswith(suffix)]


def _holds1(x: Any, op: str, v: Any) -> bool:
    if op == "=":
        return _same(x, v)
    if op == "!=":
        return not _same(x, v)
    if op == "in":
        return any(_same(x, y) for y in v)
    if op == "not_in":
        return not any(_same(x, y) for y in v)
    n = _num(x)
    if n is None:
        return False
    return {">": n > v, ">=": n >= v, "<": n < v, "<=": n <= v}[op]


def holds(c: dict[str, Any], facts: dict[str, Any]) -> bool | None:
    """One condition on a case's facts: True, False, or None when the field was not looked up (unknown)."""
    xs = values_of(c["field"], facts)
    if not xs:
        return None
    return any(_holds1(x, c["op"], c["value"]) for x in xs)


def inside(when: list[dict[str, Any]], facts: dict[str, Any]) -> bool | None:
    """True: every condition holds. False: some condition is false (or there is none). None: none is false but
    some field was not looked up -- the case is POSSIBLY inside, which is neither."""
    if not when:
        return False
    rs = [holds(c, facts) for c in when]
    if any(r is False for r in rs):
        return False
    return None if any(r is None for r in rs) else True


def matches(when: list[dict[str, Any]], facts: dict[str, Any]) -> bool:
    return inside(when, facts) is True


def _val(v: Any) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(str(x) for x in v) + "]"
    return f"{v:g}" if isinstance(v, float) else str(v)


def cond_text(c: dict[str, Any]) -> str:
    return f"{c['field']} {c['op']} {_val(c['value'])}"


def when_text(when: list[dict[str, Any]]) -> str:
    return " & ".join(cond_text(c) for c in when)


def call_text(action: str, dargs: dict[str, Any] | None) -> str:
    return f"{action}({', '.join(f'{k}={v}' for k, v in (dargs or {}).items())})"


def agrees(case: dict[str, Any], action: str, dargs: dict[str, Any]) -> bool:
    """The case took the rule's decision: a decision call of that name whose arguments include the rule's."""
    return any(a == action and all(k in x and _same(x[k], v) for k, v in (dargs or {}).items())
               for a, x in case["decisions"])


def decision_text(case: dict[str, Any]) -> str:
    if not case["decisions"]:
        return "(no decision)"
    return " ; ".join(call_text(a, x) for a, x in case["decisions"])


# ================================================================================================ the check
def _differs(k: dict[str, Any], action: str, dargs: dict[str, Any]) -> bool:
    """A graded case shows another outcome than the rule's: its decision below 100, or another decision at 100."""
    ag = agrees(k, action, dargs)
    return (ag and k["score"] < 1.0) or (not ag and k["score"] >= 1.0)


def _tally(rule: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, Any]:
    when = rule.get("when") or []
    action, dargs = str(rule.get("decision_action") or ""), rule.get("decision_args") or {}
    vf = int(rule.get("valid_from") or 0)
    out: dict[str, Any] = {"matched": [], "support": [], "contra_same": [], "contra_other": [], "maybe": [],
                           "maybe_same": [], "maybe_other": [], "checkable": bool(when and action)}
    if not out["checkable"]:
        return out
    for c in cases:
        if c["t"] < vf:
            continue
        m = inside(when, c["facts"])
        if m is False:
            continue
        full, ag = c["score"] >= 1.0, agrees(c, action, dargs)
        if m is None:
            out["maybe"].append(c["id"])
            if ag and not full:
                out["maybe_same"].append(c["id"])
            elif full and not ag:
                out["maybe_other"].append(c["id"])
            continue
        out["matched"].append(c["id"])
        if ag and full:
            out["support"].append(c["id"])
        elif ag:
            out["contra_same"].append(c["id"])
        elif full:
            out["contra_other"].append(c["id"])
    return out


def _rest_ok(rest: list[dict[str, Any]], facts: dict[str, Any]) -> bool:
    return matches(rest, facts) if rest else True


def _list_issues(rule: dict[str, Any], live: list[dict[str, Any]], res: dict[str, Any],
                 by_id: dict[str, dict[str, Any]]) -> tuple[list[str], dict[str, list[Any]]]:
    """Requirement 3. -> (messages, {field: the listed values that have a 100 of their own} for mixed lists)."""
    when, errs, confirmed = rule["when"], [], {}
    for c in when:
        if c["op"] not in ("in", "="):
            continue
        vals = c["value"] if c["op"] == "in" else [c["value"]]
        rest = [x for x in when if x is not c]
        pool = [k for k in live if _rest_ok(rest, k["facts"])]
        one = lambda k, v: holds({"field": c["field"], "op": "=", "value": v}, k["facts"]) is True  # noqa: E731
        seen = [v for v in vals if any(one(k, v) for k in pool)]
        unseen = [v for v in vals if v not in seen]
        if unseen:
            errs.append(f"{c['field']}: no graded request"
                        + (" with the other conditions" if rest else "") + f" has the value(s) {unseen} -- list only "
                        "values that graded requests cover")
            continue
        if c["op"] == "in" and len(vals) > 1:
            sup = [by_id[i] for i in res["support"]]
            conf = [v for v in vals if any(one(k, v) for k in sup)]
            unconf = [v for v in vals if v not in conf]
            if conf and unconf:
                confirmed[c["field"]] = conf
                errs.append(f"{c['field']}: {unconf} have no request that took this decision and scored 100 (only "
                            f"{conf} have) -- remove them from this rule; a value without its own 100 belongs in a "
                            "separate (tentative) rule, or in none when the documented decision was never tried for it")
    return errs, confirmed


def _bound_issues(rule: dict[str, Any], live: list[dict[str, Any]]) -> list[str]:
    """Requirement 4: numeric bounds need a contrast on the other side."""
    when, action, dargs = rule["when"], rule["decision_action"], rule.get("decision_args") or {}
    errs = []
    for c in when:
        if c["op"] not in _NUM_OPS:
            continue
        rest = [x for x in when if x is not c]
        other_side = [k for k in live if _rest_ok(rest, k["facts"]) and holds(c, k["facts"]) is False]
        if not any(_differs(k, action, dargs) for k in other_side):
            errs.append(f"the bound {c['field']} {c['op']} {c['value']:g} is not shown by the graded requests: "
                        + ("no graded request with the other conditions has "
                           f"{c['field']} {_OTHER_SIDE[c['op']]} {c['value']:g}" if not other_side else
                           f"the {len(other_side)} graded request(s) with the other conditions and {c['field']} "
                           f"{_OTHER_SIDE[c['op']]} {c['value']:g} do not show a different outcome")
                        + " -- remove this condition (the rule then covers every such value)")
    return errs


def _contrast_issues(rule: dict[str, Any], live: list[dict[str, Any]]) -> list[str]:
    """S2 for the conditions that are not numeric bounds (those are requirement 4)."""
    when, action, dargs = rule["when"], rule["decision_action"], rule.get("decision_args") or {}
    out = []
    for c in when:
        if c["op"] in _NUM_OPS or c["field"] == KIND_FIELD:
            continue
        rest = [x for x in when if x is not c]
        outside = [k for k in live if _rest_ok(rest, k["facts"]) and holds(c, k["facts"]) is False]
        if outside and not any(_differs(k, action, dargs) for k in outside):
            out.append(f"the condition {cond_text(c)} is not shown to matter: the {len(outside)} graded request(s) "
                       "just outside it (other conditions equal) show no different outcome -- drop or widen it, or "
                       "wait for one that does")
    return out


def _entity_issues(rule: dict[str, Any], res: dict[str, Any], by_id: dict[str, dict[str, Any]],
                   min_support: int) -> list[str]:
    """S3: all supports are about one entity the rule does not name."""
    sup = [by_id[i] for i in res["support"]]
    if len(sup) < min_support:
        return []
    named = {c["field"].rsplit(".", 1)[-1] for c in rule["when"] if c["op"] in ("=", "in")}
    out = []
    for f in sorted({f for k in sup for f in k.get("entities") or []}):
        if f in named or not all(f in k["facts"] for k in sup):
            continue
        vals = {str(k["facts"][f]).strip().lower() for k in sup}
        if len(vals) == 1:
            out.append(f"every request that took this decision and scored 100 has {f} = {sup[0]['facts'][f]}, and "
                       f"the rule does not name {f}: add that condition, or wait for a 100 with another {f}")
    return out


def _maybe_issues(rule: dict[str, Any], res: dict[str, Any], by_id: dict[str, dict[str, Any]], fields: list[str],
                  min_support: int) -> list[str]:
    """S4: possible contradictions not yet outweighed by ``min_support`` newer supports."""
    sup_t = sorted((by_id[i]["t"] for i in res["support"]), reverse=True)
    bar = sup_t[min_support - 1] if len(sup_t) >= min_support else None   # t of the min_support-th newest support
    open_ = [by_id[i] for i in res["maybe_same"] + res["maybe_other"] if bar is None or by_id[i]["t"] >= bar]
    if not open_:
        return []
    open_.sort(key=lambda k: k["t"])
    miss = sorted({c["field"] for k in open_ for c in rule["when"] if holds(c, k["facts"]) is None})
    return [f"{len(open_)} graded request(s) that may be inside (not looked up there: {', '.join(miss)}) speak "
            f"against it: {'; '.join(_case_brief(k, fields) for k in open_[-2:])} -- not settled until "
            f"{min_support} newer requests inside took the decision and scored 100"]


def settle_issues(rule: dict[str, Any], cases: list[dict[str, Any]], res: dict[str, Any] | None = None, *,
                  fields: list[str] | None = None, min_support: int = MIN_SUPPORT
                  ) -> tuple[list[str], dict[str, list[Any]]]:
    """Why a rule without a contradiction may not be ``settled`` yet ([] = nothing open), and for a mixed list the
    values that have their own 100. See the module text (S1-S4)."""
    res = res if res is not None else _tally(rule, cases)
    vf = int(rule.get("valid_from") or 0)
    by_id = {c["id"]: c for c in cases}
    live = [c for c in cases if c["t"] >= vf]
    fields = fields or relevant_fields([rule])
    lst, confirmed = _list_issues(rule, live, res, by_id)
    return (lst + _bound_issues(rule, live) + _contrast_issues(rule, live)
            + _entity_issues(rule, res, by_id, min_support)
            + _maybe_issues(rule, res, by_id, fields, min_support)), confirmed


def check(rule: dict[str, Any], cases: list[dict[str, Any]], *, min_support: int = MIN_SUPPORT) -> dict[str, Any]:
    """Supports and contradictions of one rule over the graded cases, the open settle requirements
    (``unverified``) and the status they give."""
    out = _tally(rule, cases)
    out["unverified"], out["confirmed"] = [], {}
    if not out["checkable"]:
        return {**out, "status": "tentative"}
    if out["contra_same"] or out["contra_other"]:
        return {**out, "status": "contradicted"}
    if out["matched"]:
        out["unverified"], out["confirmed"] = settle_issues(rule, cases, out, min_support=min_support)
    out["status"] = "settled" if len(out["support"]) >= min_support and not out["unverified"] else "tentative"
    return out


def _case_brief(c: dict[str, Any], fields: list[str]) -> str:
    kv = ", ".join(f"{f}={c['facts'][f]}" for f in fields if f in c["facts"])
    return f"[{c['id']}] t={c['t']} {kv} -> {decision_text(c)} scored {round(100 * c['score'])}"


def relevant_fields(rules: Any, extra: list[dict[str, Any]] | None = None) -> list[str]:
    """The fields any rule of the book conditions on, in first-use order (what a contradiction is shown with)."""
    out: dict[str, None] = {}
    for r in list(rules) + ([{"when": extra}] if extra else []):
        for c in r.get("when") or []:
            out.setdefault(c["field"], None)
    return list(out)


def known_fields(cases: list[dict[str, Any]], limit: int = 0) -> list[str]:
    """Bare field names the graded cases looked up, most frequent first (ties by name)."""
    n: dict[str, int] = {}
    for c in cases:
        for k in c["facts"]:
            if "." not in k and k != KIND_FIELD:
                n[k] = n.get(k, 0) + 1
    out = sorted(n, key=lambda k: (-n[k], k))
    return out[:limit] if limit else out


def ambiguous_fields(when: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Bare field names of ``when`` that two lookups of some graded case answer differently -> their qualified
    names."""
    out: dict[str, list[str]] = {}
    for c in when:
        f = c["field"]
        if "." in f:
            continue
        suffix = "." + f
        for k in cases:
            if f not in k["facts"]:
                q = sorted(x for x in k["facts"] if x.endswith(suffix))
                if len(q) > 1:
                    out[f] = sorted(set(out.get(f, [])) | set(q))
    return out


def write_errors(rule: dict[str, Any], cases: list[dict[str, Any]], *, fields: list[str] | None = None,
                 min_support: int = MIN_SUPPORT) -> list[str]:
    """Why a rule may not be written ([] = it may). See the module text for the five requirements."""
    when = rule["when"]
    vf = int(rule.get("valid_from") or 0)
    by_id = {c["id"]: c for c in cases}
    live = [c for c in cases if c["t"] >= vf]
    amb = ambiguous_fields(when, cases)
    if amb:
        return [f"the field name {f} is ambiguous: lookups return it with different values -- name the one you "
                f"mean ({' or '.join(q)})" for f, q in amb.items()]
    res = _tally(rule, cases)
    fields = fields or relevant_fields([rule])
    if not res["matched"]:
        known = known_fields(cases)
        missing = [c["field"] for c in when if not any(values_of(c["field"], k["facts"]) for k in cases)]
        return ["the conditions (when) match no graded request"
                + (f" at or after t={vf}" if vf else "")
                + (f"; unknown field(s) {missing} -- looked-up fields are: {', '.join(known)[:400]}" if missing else
                   "; a rule must cover at least one graded request -- check the values against the table")]
    if res["contra_same"] or res["contra_other"]:
        same = [_case_brief(by_id[i], fields) for i in res["contra_same"][-3:]]
        other = [_case_brief(by_id[i], fields) for i in res["contra_other"][-3:]]
        return ["contradicted by graded requests inside the conditions"
                + (f" -- took this decision and scored below 100: {'; '.join(same)}" if same else "")
                + (f" -- took another decision and scored 100: {'; '.join(other)}" if other else "")
                + ". Narrow `when` (add the condition that separates them) or change the decision. since_t is for a "
                  "policy that CHANGED and is accepted only when a request in the same situation scored 100 with a "
                  "decision before it and, from it on, scored below 100 with that decision or 100 with another"]
    return _list_issues(rule, live, res, by_id)[0] + _bound_issues(rule, live)


def contradictions(rule: dict[str, Any], res: dict[str, Any], cases: list[dict[str, Any]], fields: list[str],
                   limit: int = 2) -> list[dict[str, Any]]:
    """The newest contradicting cases of a rule, in the form stored with it and shown to executor and learner."""
    by_id = {c["id"]: c for c in cases}
    both = sorted([(by_id[i]["t"], "same", i) for i in res["contra_same"]]
                  + [(by_id[i]["t"], "other", i) for i in res["contra_other"]])[-limit:]
    return [_shown(by_id[i], fields, kind) for _, kind, i in both]


def _shown(c: dict[str, Any], fields: list[str], kind: str) -> dict[str, Any]:
    return {"id": c["id"], "t": c["t"], "kind": kind, "score": round(100 * c["score"]),
            "facts": {f: c["facts"][f] for f in fields if f in c["facts"]}, "decision": decision_text(c)}


# ================================================================================================ policy change
def _repeating_entities(cases: list[dict[str, Any]]) -> set[str]:
    """Entity fields (``case_of``: a looked-up field whose value was itself the argument of a lookup) whose values
    REPEAT across the graded cases: the entities that requests share, as opposed to the objects of one request
    (its own id, a one-off account). Two cases about different such entities are not 'the same situation'."""
    vals: dict[str, list[str]] = {}
    for c in cases:
        for f in c.get("entities") or []:
            if f in c["facts"]:
                vals.setdefault(f, []).append(str(c["facts"][f]).strip().lower())
    return {k for k, vs in vals.items() if len(vs) >= 2 and len(set(vs)) <= len(vs) / 2}


def same_situation(when: list[dict[str, Any]], b: dict[str, Any], a: dict[str, Any], ent: set[str]) -> bool:
    """Is the later case ``a`` in the situation of the earlier case ``b``, as far as the rule and the lookups can
    tell? Both are inside ``when``, and
      * they are about the same shared entities (``ent``, where both looked the field up);
      * they have the same value of every field ``when`` conditions on with a list or an exclusion (two different
        members of one list are two situations);
      * ``a`` is not further inside any numeric bound of ``when`` than ``b`` (a case further inside can differ
        because the true bound lies between the two, not because anything changed).
    Fields the rule does not condition on and that name no shared entity are NOT compared: no two requests agree
    on everything (holders, dates, accounts differ), and which of them matter is what the rule itself claims."""
    for f in ent:
        if f in b["facts"] and f in a["facts"] and not _same(b["facts"][f], a["facts"][f]):
            return False
    for c in when:
        xb, xa = values_of(c["field"], b["facts"]), values_of(c["field"], a["facts"])
        if not xb or not xa:
            return False
        if c["op"] in _NUM_OPS:
            nb, na = _num(xb[0]), _num(xa[0])
            if nb is None or na is None or (na > nb if c["op"] in (">", ">=") else na < nb):
                return False
        elif c["op"] != "=" and not _same(xb[0], xa[0]):
            return False
    return True


def change_evidence(when: list[dict[str, Any]], cases: list[dict[str, Any]], since: int, limit: int = 3
                    ) -> list[tuple[str, str]]:
    """Pairs (earlier case id, later case id) that show the policy CHANGED inside ``when`` around ``since``: the
    earlier case (t < since) took a decision and scored 100; the later (t >= since), in the same situation, took
    that decision and scored below 100, or took another and scored 100."""
    ins = [c for c in cases if matches(when, c["facts"])]
    cat = _repeating_entities(cases)
    key = lambda c: json.dumps(c["decisions"], sort_keys=True, default=str)  # noqa: E731
    out = []
    for b in (c for c in ins if c["t"] < since and c["score"] >= 1.0 and c["decisions"]):
        for a in (c for c in ins if c["t"] >= since):
            if ((key(a) == key(b) and a["score"] < 1.0) or (key(a) != key(b) and a["score"] >= 1.0)) \
                    and same_situation(when, b, a, cat):
                out.append((b["id"], a["id"]))
                if len(out) >= limit:
                    return out
    return out


def erased_by(rule: dict[str, Any], cases: list[dict[str, Any]], since: int, fields: list[str], limit: int = 3
              ) -> tuple[int, list[dict[str, Any]]]:
    """What ``valid_from = since`` removes from the check: the graded cases before it that contradict the rule.
    -> (how many, the newest ``limit`` in the form shown to learner and executor)."""
    res = _tally({**rule, "valid_from": 0}, cases)
    by_id = {c["id"]: c for c in cases}
    gone = sorted([(by_id[i]["t"], "same", i) for i in res["contra_same"] if by_id[i]["t"] < since]
                  + [(by_id[i]["t"], "other", i) for i in res["contra_other"] if by_id[i]["t"] < since])
    return len(gone), [_shown(by_id[i], fields, kind) for _, kind, i in gone[-limit:]]


__all__ = ["CASE_V", "MIN_SUPPORT", "OPS", "combo_check", "combo_judge", "combo_predict", "combo_text",
           "composite_member", "part_cases", "intent_model", "intent_of", "intent_label", "closing_tool", "words_of",
           "agrees", "ambiguous_fields", "call_text", "case_of", "change_evidence",
           "check", "cond_text", "contradictions", "decision_args", "decision_text", "erased_by", "holds", "inside",
           "kind_of", "kind_spec", "rare_members", "known_fields", "matches", "nested_facts", "normalize_when", "own_arg_pairs", "relevant_fields", "same_situation",
           "settle_issues", "values_of", "when_text", "write_errors"]
