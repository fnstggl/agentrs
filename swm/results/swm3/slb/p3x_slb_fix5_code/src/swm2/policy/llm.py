"""The LLM learner's part in policy induction: ONE focused, structured call (no tools, no turns to run out of).

The deterministic learner has the table. The model is asked only for what counting cannot do, for the request kinds
that still have an unsettled situation:
* ``proposals``  a hypothesis ``if <condition over looked-up fields> -> <decision>`` for a situation in which
                 everything tried so far scored 0, read off the policy texts the agent saw (which decision / reason
                 value fits) -- the trial the executor is pointed at next;
* ``names``      the condition of a rule in business terms.
Every proposal is checked against the logged (context, decision, score) rows (``PolicyStore.check_proposal``): it is
accepted only if, tried before the current table, it gets no more rows wrong than the table does. A rejected proposal
is kept in the state with the reason and is never shown.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .induce import failed_here
from .render import table_text, when_text
from .store import PolicyStore

SYSTEM = (
    "You help an operations agent learn a business policy that is NOT fully written down. After each request the "
    "agent only gets a score (full or 0). You are given, per request kind, the decision table induced so far from "
    "those scores, the situations in which every decision tried scored 0, a few logged rows, and the policy texts "
    "the agent read (they can be incomplete or outdated). Reply with ONE JSON object and nothing else:\n"
    '{"proposals": [{"kind": "<kind label exactly as given>", "when": [{"feature": "<field exactly as given>", '
    '"op": "eq" | "gt" | "le", "value": <value>}], "decision": "<operation>(<arg>=<value>, ...)", '
    '"why": "<one short sentence>"}], "names": {"<rule id>": "<the condition in business terms, <= 8 words>"}, '
    '"fields": ["<field exactly as given>", ...], '
    '"trials": {"<situation id>": ["<operation>(<arg>=<value>)", ...]}}\n'
    '"trials": for EVERY unsettled situation listed, the decisions worth trying next, most plausible first (up to 4), '
    'none of which already scored 0 there: read the policy texts for the reason code or operation that names this '
    'situation.\n'
    '"fields": the looked-up fields that, according to the policy texts and common sense about this business, '
    'could plausibly decide a request (amounts, categories, statuses, levels, the identity of a counterparty a '
    'roster or list could name ...); leave out fields that merely identify the request or its customer (case or '
    'account ids, personal names, dates, home regions) unless a text says they matter.\n'
    "Rules: propose only for the unsettled situations listed; at most 2 proposals per situation, the most plausible "
    "first; the decision must be an operation the agent has (listed) with argument values the texts or the tool "
    "list allow, and must differ from every decision that already scored 0 there; conditions use only the listed "
    "fields. Do not restate what the table already settles.")


def _rows_text(rows: list[dict[str, Any]], feats: list[str], limit: int = 10) -> str:
    out = []
    for r in rows[-limit:]:
        f = ", ".join(f"{k}={r['feats'][k]}" for k in feats if k in r["feats"])
        out.append(f"  t={r['t']} {f} -> {r['decision']} : {'FULL' if r['full'] else 'score 0'}")
    return "\n".join(out)


def material(store: PolicyStore, scope: str) -> tuple[str, list[str]]:
    """(the user message, the kinds it asks about); ('', []) when nothing is unsettled."""
    blocks, kinds = [], []
    for kind, t in sorted(store.tables().get(scope, {}).items()):
        open_ = [a for a in t["avoid"] if a.get("then") is None]
        if not open_:
            continue
        kinds.append(kind)
        rows = store.kind_rows(scope).get(kind, [])
        var = [f for f in sorted({f for r in rows for f in r["feats"]})
               if 1 < len({json.dumps(r["feats"].get(f), default=str) for r in rows}) <= max(12, len(rows) // 2)
               or f in t["features"]]
        eps = {e for a in open_ for e in a["evidence"]}
        shown = [r for r in rows if r["episode"] in eps] + [r for r in rows if r["full"]][-6:]
        sits = "\n".join(f"  situation {a['id']}: when {when_text(a['when'])} -- scored 0: "
                         + ", ".join(f"{d} ({n}x)" for d, n in failed_here(rows, [a]).items()) for a in open_)
        blocks.append(f"### kind: {kind}\n{table_text(t, max_tokens=500)}\nunsettled situations:\n{sits}\n"
                      f"fields: {', '.join(var[:24])}\n"
                      f"rule ids: {', '.join(g['id'] for g in t['rules'])}\nlogged rows:\n"
                      + _rows_text(sorted(shown, key=lambda r: r['t']), var[:10], 16))
    if not blocks and (store.state.get("plausible") or {}).get(scope):
        return "", []
    if not blocks:   # nothing unsettled yet: the call is still needed once, for the plausible fields
        fs = sorted({f for r in store.scope_rows(scope) for f in r["feats"]})
        blocks.append("### no unsettled situation yet; answer \"fields\" only\nfields: " + ", ".join(fs[:60]))
    acts = store.state.get("actions") or {}
    tools = "\n".join(f"- {n}({', '.join(f'{a}: {v}' for a, v in sorted(spec.items()))})" for n, spec in sorted(acts.items()))
    docs = str((store.state.get("docs") or {}).get(scope, ""))[:3500]
    return ("\n\n".join(blocks) + f"\n\n### decisions seen so far\n{', '.join(store.scope_decisions(scope)[:20])}"
            + (f"\n\n### write operations\n{tools}" if tools else "")
            + (f"\n\n### policy texts the agent read\n{docs}" if docs else "")), kinds


def _decision(d: str) -> str:
    """Canonical ``op(arg=value)``: quotes and spaces around ``=`` removed, placeholder arguments dropped."""
    d = re.sub(r"\s*=\s*", "=", d.strip().replace('"', "").replace("'", ""))
    m = re.fullmatch(r"(\w+)\((.*)\)", d)
    if not m:
        return d
    args = [a.strip() for a in m.group(2).split(",") if "=" in a and "<" not in a]
    return f"{m.group(1)}({', '.join(args)})" if args else m.group(1)


def parse(text: str, kinds: list[str]) -> tuple[list[dict[str, Any]], dict[str, str], str]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return [], {}, "no JSON object"
    try:
        d = json.loads(m.group(0))
    except ValueError as e:
        return [], {}, f"invalid JSON: {e}"
    out = []
    for p in (d.get("proposals") or [])[:12] if isinstance(d, dict) else []:
        try:
            when = []
            for c in p.get("when") or []:
                op = str(c["op"])
                if op == "eq":
                    when.append({"f": str(c["feature"]), "op": "eq", "v": c["value"]})
                elif op in ("gt", "le"):
                    v = float(c["value"])
                    when.append({"f": str(c["feature"]), "op": op, "thr": v, "lo": v, "hi": v, "named": True})
                else:
                    raise ValueError(op)
            if str(p["kind"]) in kinds and when and str(p["decision"]).strip():
                out.append({"kind": str(p["kind"]), "when": when,
                            "decision": _decision(str(p["decision"])),
                            "why": str(p.get("why") or "")})
        except (KeyError, TypeError, ValueError):
            continue
    names = {str(k): str(v)[:80] for k, v in (d.get("names") or {}).items()} if isinstance(d, dict) and isinstance(
        d.get("names"), dict) else {}
    if isinstance(d, dict) and isinstance(d.get("trials"), dict):
        names["__trials__"] = json.dumps({str(k): [_decision(str(x)) for x in v][:6]
                                          for k, v in d["trials"].items() if isinstance(v, list)})
    if isinstance(d, dict) and isinstance(d.get("fields"), list):
        names["__fields__"] = json.dumps([str(f) for f in d["fields"]][:40])
    return out, names, ""


def propose(store: PolicyStore, scope: str, llm: Any, *, t: int) -> dict[str, Any]:
    """One call; proposals validated against the rows. -> a record for the journal / trace."""
    mat, kinds = material(store, scope)
    if not mat:
        return {"called": False, "reason": "nothing unsettled"}
    rec: dict[str, Any] = {"called": True, "kinds": kinds, "material_chars": len(mat)}
    try:
        res = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": mat}],
                       purpose="policy", max_tokens=int(store.opts["llm_max_tokens"]), json_mode=True)
    except TypeError:
        res = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": mat}],
                       purpose="policy", max_tokens=int(store.opts["llm_max_tokens"]))
    except Exception as e:  # noqa: BLE001 -- a failed learner call costs its proposals, not the task
        return {**rec, "error": f"{type(e).__name__}: {e}"[:300]}
    for kind in kinds:   # what was asked about, so that the same question is not put twice
        rows = store.kind_rows(scope).get(kind, [])
        for a in store.tables()[scope][kind]["avoid"]:
            if a.get("then") is None:
                store.state.setdefault("asked", {})[a["id"]] = len(failed_here(rows, [a]))
    props, names, err = parse(getattr(res, "text", "") or "", kinds)
    store.state["llm"]["calls"] = int(store.state["llm"].get("calls", 0)) + 1
    store.state["llm"]["at"] = int(t)
    trials = json.loads(names.pop("__trials__", "{}"))
    ids = {a["id"] for ks in store.tables().get(scope, {}).values() for a in ks["avoid"]}
    store.state.setdefault("trials", {}).update({k: v for k, v in trials.items() if k in ids and v})
    rec["trials"] = sum(1 for k in trials if k in ids)
    fields = json.loads(names.pop("__fields__", "[]"))
    have = {f for r in store.scope_rows(scope) for f in r["feats"]}
    fields = sorted(f for f in fields if f in have)
    if len(fields) >= 2:   # candidate fields for the induction (used only where the table fits as well: store.tables)
        store.state.setdefault("plausible", {})[scope] = fields
        store._tables = None
    rec["fields"] = len(fields)
    known = {g["id"] for ks in store.tables().get(scope, {}).values() for g in ks["rules"]}
    store.state["names"].update({k: v for k, v in names.items() if k in known})
    checked = store.add_proposals(scope, props, t=t)
    store._append("llm_calls.jsonl", {"t": int(t), "scope": scope, "material": mat, "reply": (getattr(res, "text", "") or "")[:6000],
                                      "parse_error": err, "checked": checked})
    return {**rec, "parse_error": err, "proposed": len(props),
            "accepted": sum(1 for c in checked if c["status"] == "accepted"),
            "rejected": [{"decision": c["decision"], "check": c["check"]} for c in checked if c["status"] == "rejected"]}


def needed(store: PolicyStore, scope: str) -> bool:
    """Is there an unsettled situation (>= 2 failures) without an untried trial suggestion?"""
    tr = store.state.get("trials") or {}
    for kind, t in store.tables().get(scope, {}).items():
        rows = store.kind_rows(scope).get(kind, [])
        for a in t["avoid"]:
            if a.get("then") is None and a["n"] >= 2:
                failed = failed_here(rows, [a])
                if not any(d not in failed for d in tr.get(a["id"], [])) and \
                        (store.state.get("asked") or {}).get(a["id"]) != len(failed):
                    return True   # (asked again only after something new failed there)
    return False


__all__ = ["SYSTEM", "material", "needed", "parse", "propose"]
