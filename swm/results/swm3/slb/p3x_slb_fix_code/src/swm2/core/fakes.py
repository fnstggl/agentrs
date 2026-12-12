"""Scripted fake LLMs for free, deterministic end-to-end runs ("mechanics only, not evidence").

None of them carries knowledge about any environment: every decision is a generic procedure over what the model is
given (the task text, tool results, notes, the world model's own rules in the learner material). What ends up in the
repository is therefore derived from the run's own data, never hand-authored.

* ``ScriptedToyExecutor`` -- a generic "check-then-act" agent for request lists ("order <id>: ... $<amount>"):
  look the item up; if ``wm_predict`` is offered, ask it before writing; avoid writes predicted to fail; follow a
  note's ``try: <tool>`` suggestion; on an error without a suggestion, give up on that item (no retry).
* ``ScriptedL1`` -- the cheap in-task learner: proposes the action default and single-feature rules for the
  surprising outcome (the world model's gate decides), and a note suggesting an untried alternative write tool.
* ``ScriptedL2`` -- the post-task learner: writes a worked example, promotes supported world-model rules to
  repository entries, supersedes/contradicts entries whose rule was refuted, confirms entries with new support.
* ``ScriptedABExecutor`` -- a fixed AutomationBench call script (search, list, a missing route twice) for free
  mechanics tests on AB.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from swm.llm import ChatResult, Usage
from swm2.runtime.loop import BUDGET_HEADER
from swm2.wm import classify_obs
from swm2.wm.features import is_read_action

NOTE_MARK = "[note from your world model]"
_ORDER_RE = re.compile(r"order (\S+?): .*?\$([0-9.]+)")
_TRY_RE = re.compile(r"try: ([A-Za-z_][A-Za-z0-9_]*)")


def _usage(prompt: str, out: str) -> Usage:
    return Usage(prompt_tokens=len(prompt) // 4, completion_tokens=max(1, len(out) // 4), calls=1)


def _result(text: str = "", calls: list[tuple[str, dict[str, Any]]] | None = None, prompt: str = "") -> ChatResult:
    tcs = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
           for i, (n, a) in enumerate(calls or [])]
    return ChatResult(text, "", _usage(prompt, text + json.dumps(calls or [])),
                      {"choices": [{"message": {"content": text}}]}, tcs)


def find_json(text: str, marker: str) -> Any:
    """Decode the JSON value that follows ``marker`` (the material may continue after it)."""
    i = text.rfind(marker)
    if i < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(text, i + len(marker))[0]
    except json.JSONDecodeError:
        return None


def _conv_key(messages: list[dict[str, Any]]) -> str:
    user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    return hashlib.sha256(str(user).encode()).hexdigest()


# ================================================================================================ executor
class _ToyConv:
    def __init__(self, text: str) -> None:
        self.orders = [(o, float(a)) for o, a in _ORDER_RE.findall(text)]
        self.i = 0
        self.searched = False
        self.alt_for: dict[str, str] = {}  # error class -> suggested alternative tool
        self.last: tuple[str, dict[str, Any]] | None = None
        self.reset()

    def reset(self) -> None:
        self.fetched = False
        self.pred: dict[str, Any] | None = None
        self.pred_alt: dict[str, Any] | None = None
        self.tried: set[str] = set()
        self.pending_alt: str | None = None
        self.done = False


class ScriptedToyExecutor:
    def __init__(self, search_first: bool = True, write_tools: tuple[str, ...] = ("refund", "escalate"),
                 trust: float = 0.8) -> None:
        self.search_first = search_first
        self.trust = trust
        self.primary, self.alternative = write_tools[0], write_tools[1]
        self.convs: dict[str, _ToyConv] = {}
        self.decisions: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], *, purpose: str = "act", tools: list[dict[str, Any]] | None = None,
             max_tokens: int = 0, meta: dict[str, Any] | None = None, **kw: Any) -> ChatResult:
        key = _conv_key(messages)
        user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        st = self.convs.setdefault(key, _ToyConv(user))
        names = {t["function"]["name"] for t in tools or []}
        if messages and messages[-1].get("role") == "tool" and st.last is not None:
            content = str(messages[-1].get("content", "")).split("\n\n" + BUDGET_HEADER, 1)[0]  # R2.0 budget line
            self._handle(st, st.last, content, names)
        call = self._next(st, names)
        st.last = call
        prompt = json.dumps(messages[-1:], default=str)
        if call is None:
            return _result("done", None, prompt)
        return _result("", [call], prompt)

    @staticmethod
    def _err_class(text: str) -> str:
        return classify_obs(text.split("\n\n" + NOTE_MARK)[0])[0]

    def _handle(self, st: _ToyConv, call: tuple[str, dict[str, Any]], content: str, names: set[str]) -> None:
        name, args = call
        if name == "get_order":
            st.fetched = True
        elif name == "wm_predict":
            try:
                p = json.loads(content)
            except json.JSONDecodeError:
                p = {}
            if args.get("action") == self.primary:
                st.pred = p
            else:
                st.pred_alt = p
        elif name in (self.primary, self.alternative):
            st.tried.add(name)
            if not content.startswith("Error"):
                st.done = True
                return
            cls = self._err_class(content)
            m = _TRY_RE.findall(content.split(NOTE_MARK, 1)[1]) if NOTE_MARK in content else []
            sugg = next((s for s in m if s in names and s not in st.tried), None)
            if sugg:
                st.alt_for[cls] = sugg
                st.pending_alt = sugg
            else:
                st.done = True  # naive: no retry

    @staticmethod
    def _top(p: dict[str, Any] | None) -> tuple[str, float]:
        dist = (p or {}).get("outcome_dist") or {}
        if not dist:
            return "", 0.0
        k = max(dist, key=lambda x: (dist[x], str(x)))
        return str(k), float(dist[k])

    def _bad(self, p: dict[str, Any] | None) -> tuple[bool, str]:
        top, pr = self._top(p)
        if top.startswith("err") and pr >= self.trust:
            return True, top
        if p and p.get("feedback") == 0.0 and float(p.get("confidence") or 0) >= self.trust:
            return True, "feedback:0"
        return False, ""

    def _next(self, st: _ToyConv, names: set[str]) -> tuple[str, dict[str, Any]] | None:
        if self.search_first and not st.searched and "wm" in names:
            st.searched = True
            return "wm", {"name": "search", "args": {"query": "refund escalate order"}}
        while st.i < len(st.orders):
            oid, amt = st.orders[st.i]
            args = {"order_id": oid, "amount": amt}
            if st.done:
                st.i += 1
                st.reset()
                continue
            if not st.fetched:
                return "get_order", {"order_id": oid}
            if st.pending_alt:
                alt, st.pending_alt = st.pending_alt, None
                self.decisions.append({"order": oid, "action": alt, "why": "note suggestion"})
                return alt, args
            if "wm_predict" in names and st.pred is None:
                return "wm_predict", {"action": self.primary, "args": args}
            bad, cls = self._bad(st.pred)
            if bad:
                alt = st.alt_for.get(cls)
                if alt is None and "wm_predict" in names and self.alternative in names:
                    if st.pred_alt is None:
                        return "wm_predict", {"action": self.alternative, "args": args}
                    bad_alt, _ = self._bad(st.pred_alt)
                    top, _ = self._top(st.pred_alt)
                    if not bad_alt and top == "ok" and st.pred_alt.get("feedback") == 1.0:
                        alt = self.alternative
                if alt and alt not in st.tried:
                    self.decisions.append({"order": oid, "action": alt, "why": f"predicted {cls}"})
                    return alt, args
                self.decisions.append({"order": oid, "action": "skip", "why": f"predicted {cls}"})
                st.done = True
                continue
            if self.primary not in st.tried:
                self.decisions.append({"order": oid, "action": self.primary, "why": "default"})
                return self.primary, args
            st.done = True
        return None


class ScriptedABExecutor:
    """Fixed AB call script: api_search, one list call, a missing route twice (the same error twice -> L1)."""

    SCRIPT = [("api_search", {"query": "gmail list messages", "top_k": 3}),
              ("api_fetch", {"method": "GET", "url": "https://gmail.googleapis.com/gmail/v1/users/me/messages",
                             "params": "{\"maxResults\": 5}"}),
              ("api_fetch", {"method": "GET", "url": "https://gmail.googleapis.com/gmail/v1/users/me/profile"}),
              ("api_fetch", {"method": "GET", "url": "https://gmail.googleapis.com/gmail/v1/users/me/profile"})]

    def __init__(self) -> None:
        self.n: dict[str, int] = {}

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> ChatResult:
        key = _conv_key(messages)
        i = self.n.get(key, 0)
        self.n[key] = i + 1
        if i >= len(self.SCRIPT):
            return _result("done")
        return _result("", [self.SCRIPT[i]])


# ================================================================================================ L1
class ScriptedL1:
    def __init__(self, max_feature_rules: int = 4) -> None:
        self.max_feature_rules = max_feature_rules
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> ChatResult:
        self.calls += 1
        prompt = str(messages[-1].get("content", ""))
        ctx = find_json(prompt, "CONTEXT_JSON: ") or {}
        a, target, obs = ctx.get("action", ""), ctx.get("target", "status"), ctx.get("observed")
        feats = ctx.get("features") or {}
        hyps = [{"when": [["eq", "action", a]], "then": obs, "why": "default for this action"}]
        cats = [(k, v) for k, v in sorted(feats.items()) if isinstance(v, str) and not re.search(r"\d", v)]
        for k, v in cats[: self.max_feature_rules]:
            hyps.append({"when": [["eq", "action", a], ["eq", k, v]], "then": obs, "why": f"{k} = {v}"})
        nums_a = [k for k, v in feats.items() if k.startswith("arg") and isinstance(v, (int, float))]
        nums_s = [k for k, v in feats.items() if not k.startswith(("arg", "#", "t")) and isinstance(v, (int, float))]
        for x in sorted(nums_a)[:2]:
            for y in sorted(nums_s)[:2]:
                if feats[x] > feats[y]:
                    hyps.append({"when": [["eq", "action", a], ["gtp", x, y]], "then": obs, "why": f"{x} > {y}"})
        tried = {(t[0], json.dumps(t[1], sort_keys=True)) for t in ctx.get("tried", [])}
        args_j = json.dumps(ctx.get("args") or {}, sort_keys=True)
        alt = next((t for t in ctx.get("tools", []) if t != a and not is_read_action(t)
                    and (t, args_j) not in tried), None)
        note = f"{a} gave {obs}. " + (f"try: {alt} (an untried alternative with the same arguments)." if alt
                                      else "Do not repeat this call with the same arguments.")
        text = json.dumps({"hypotheses": hyps, "note": note})
        return _result(text, None, prompt)


# ================================================================================================ L2
class ScriptedL2:
    wants_structured = True

    def __init__(self, max_promotions: int = 3, min_support: int = 3, max_confirms: int = 2) -> None:
        self.max_promotions = max_promotions
        self.max_confirms = max_confirms
        self.min_support = min_support
        self.sessions: dict[str, int] = {}

    def chat(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
             json_mode: bool = False, **kw: Any) -> ChatResult:
        key = _conv_key(messages)
        turn = self.sessions.get(key, 0)
        self.sessions[key] = turn + 1
        if turn > 0:
            return _result("Recorded the episode, promoted supported rules, revised refuted ones.")
        text = str(next((m.get("content", "") for m in messages if m.get("role") == "user"), ""))
        mat = find_json(text, "STRUCTURED_JSON: ")
        if not isinstance(mat, dict):
            return _result(json.dumps({"calls": [], "summary": "no structured material"}) if json_mode
                           else "no structured material")
        if tools:
            names = {t["function"]["name"] for t in tools}
        else:  # E1: the tool catalogue is in the prompt
            names = set(re.findall(r"^- ([A-Za-z_][A-Za-z0-9_]*): ", text, re.M))
        calls = self._plan(mat, names)
        if json_mode:
            return _result(json.dumps({"calls": [{"tool": n, "args": a} for n, a in calls],
                                       "summary": f"{len(calls)} calls"}), None, text)
        if not calls:
            return _result("nothing to record")
        return _result("", calls, text)

    def _plan(self, mat: dict[str, Any], names: set[str]) -> list[tuple[str, dict[str, Any]]]:
        calls: list[tuple[str, dict[str, Any]]] = []
        trs, fb = mat.get("transitions", []), mat.get("feedback", {})
        tids = {t["id"] for t in trs}
        acts = list(dict.fromkeys(t["action"] for t in trs if not is_read_action(t["action"])))
        outs = list(dict.fromkeys(("ok" if t["ok"] else "error") for t in trs if not is_read_action(t["action"])))
        full = float(fb.get("score", 1.0 if fb.get("success") else 0.0) or 0.0) >= 1.0
        if trs and full and "kn_add" in names:
            brief = (f"Worked example: {' then '.join(acts) or 'reads only'} with outcomes {', '.join(outs) or '-'}; "
                     f"reviewer verdict {'success' if fb.get('success') else 'failure'}")
            calls.append(("kn_add", {"kind": "example", "brief": brief, "evidence": [fb["id"]] + [t["id"] for t in trs][:4],
                                     "body": " | ".join(f"{t['action']} {json.dumps(t['args'], sort_keys=True)} -> "
                                                        f"{t['obs'][:80]}" for t in trs)[:1500]}))
        elif trs and not full and "kn_add" in names:
            # R2.4 / P3B: part-scored episodes write behavioral facts, not questions.
            # L0 (write_docket) already opens questions for genuine WM surprises; L2 never does.
            calls.append(("kn_add", {"kind": "fact",
                "brief": f"{acts[0] if acts else 'action'} call sequence observed on this task",
                "evidence": [fb["id"]] + [t["id"] for t in trs][:4]}))
        rules = {r["id"]: r for r in mat.get("rules", [])}
        entries = mat.get("entries", [])
        referenced = {e["wm_hypothesis"] for e in entries}
        # revise entries whose rule no longer holds
        for e in entries:
            r = rules.get(e["wm_hypothesis"])
            if r is None or e["status"] == "retired" or r["status"] not in ("refuted", "retired"):
                continue
            repl = sorted((x for x in rules.values() if x["target"] == r["target"] and x["action"] == r["action"]
                           and x["status"] == "supported" and x["id"] not in referenced and x["n"] >= self.min_support
                           and x["c"] == x["n"]), key=lambda x: (-x["n"], x["id"]))
            ev = r["counterexample_ids"][:4] or [fb["id"]]
            if repl and "kn_supersede" in names:
                calls.append(("kn_supersede", {"old_id": e["id"], "brief": repl[0]["text"][:290], "evidence": ev,
                                               "hypothesis_id": repl[0]["id"], "note": "rule refuted by new cases"}))
                referenced.add(repl[0]["id"])
            elif "kn_contradict" in names:
                calls.append(("kn_contradict", {"id": e["id"], "evidence": ev, "demote": True}))
        # promote supported rules that no entry references yet
        n_prom = 0
        # simplest first (fewest conditions), then best supported -- Occam, no domain knowledge
        for r in sorted(rules.values(), key=lambda x: (x["text"].count(" AND "), -x["c"], x["id"])):
            if n_prom >= self.max_promotions or r["id"] in referenced or r["status"] != "supported" \
                    or r["n"] < self.min_support or r["c"] != r["n"] or "kn_add" not in names:
                continue
            kind = "rule" if r["target"] == "reward" else ("fact" if r["target"] == "status" else "mechanism")
            calls.append(("kn_add", {"kind": kind, "brief": r["text"][:290], "hypothesis_id": r["id"],
                                     "evidence": r["support_ids"][:4],
                                     "body": f"World-model rule {r['id']}: {r['c']}/{r['n']} cases correct."}))
            referenced.add(r["id"])
            n_prom += 1
        # confirm entries whose rule was supported again in this episode
        n_conf = 0
        for e in entries:
            r = rules.get(e["wm_hypothesis"])
            if n_conf >= self.max_confirms:
                break
            if r and e["status"] == "hypothesis" and r["status"] in ("live", "supported"):
                new = [x for x in r["support_ids"] if x in tids]
                if new and "kn_confirm" in names:
                    calls.append(("kn_confirm", {"id": e["id"], "evidence": new, "promote": r["n"] >= 5}))
                    n_conf += 1
        if rules and "wm_retrieve" in names:
            r = sorted(rules.values(), key=lambda x: (-x["n"], x["id"]))[0]
            calls.append(("wm_retrieve", {"action": r["action"] or "", "k": 5}))
        return calls


class ScriptedBlockLearner:
    """Fake model of the block-level learner (``swm2.learner.block``), mechanics only: in the first turn of a
    session it writes one rule per decision that scored 0 in the block, at most two -- situation = the facts of the
    request's first lookup as machine conditions (so it covers that request), decision = another decision tool seen
    in the table (derived from the material, nothing hand-authored); in the second turn it finishes. ``sessions``
    keeps the material of every session it was given."""
    wants_structured = False
    _EP = re.compile(r"^(\*?)\[(\S+)\] t=(\d+) (\d+) \| (.*?) \| (.*?) \| (.*)$", re.M)
    _FACTS = re.compile(r"\w+\{(.*?)\}")

    def __init__(self) -> None:
        self.sessions: list[str] = []

    def chat(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
             **kw: Any) -> ChatResult:
        if any(m.get("role") == "tool" for m in messages):
            return _result("Recorded what scored 0 in this block.")
        text = str(next((m.get("content", "") for m in messages if m.get("role") == "user"), ""))
        self.sessions.append(text)
        table = text[text.find("ALL GRADED REQUESTS SO FAR"):]
        rows = self._EP.findall(table)
        names = {str((t.get("function") or t).get("name")) for t in tools or []}
        if "notes_write" in names:  # the notes baseline (swm2.learner.notes_block): one free-text document
            zeros = [(req, dec) for star, _e, _t, score, req, _f, dec in rows if int(score) < 100]
            if not zeros:
                return _result("Nothing scored 0 so far.")
            doc = "\n".join(f"- (tentative) requests like '{' '.join(req.split()[:6])}': {dec.partition('(')[0].strip()}"
                            " scored 0; try another decision." for req, dec in zeros[-6:])
            return _result("", [("notes_write", {"text": doc})], text)
        seen = list(dict.fromkeys(d.partition("(")[0].strip() for *_, d in rows if "(" in d))
        calls = []
        for star, eid, _t, score, req, facts, dec in rows:
            if star and int(score) < 100 and len(calls) < 2:
                name = dec.partition("(")[0].strip()
                other = next((x for x in seen if x != name), None)
                m = self._FACTS.search(facts)
                when = [{"field": k.strip(), "op": "=", "value": v.strip()} for k, _, v in
                        (kv.partition("=") for kv in (m.group(1).split(", ") if m else [])) if k.strip() and v.strip()]
                if other is None or not when:
                    continue
                calls.append(("rule_set", {"applies_to": f"requests like: {' '.join(req.split()[:6])}",
                                           "rule": f"{name} scored 0 here; try {other}",
                                           "when": when[:8], "decision_action": other, "evidence": [eid]}))
        if not calls:
            return _result("Nothing scored 0 in this block.")
        return _result("", calls, text)
