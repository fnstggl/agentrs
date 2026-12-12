"""L3 of the software map: an optional prose summary per service, written by the builder LLM.

PORTED (MIT; see ``NOTICE``) from SkillWeaver (OSU-NLP), commit f2a63d6:

* ``skillweaver/templates/kb_semantic_update.md`` -> ``SEMANTIC_UPDATE_TEMPLATE`` below. The prompt is kept: a
  feature-centric knowledge base, the CURRENT content passed in, "reason about what you have observed", return the
  WHOLE updated document, "make sure to not leave out things that previously existed", Markdown, no Python code.
  Adapted, and only here: "website" -> "the <service> API of a software environment"; SkillWeaver's ``{task}`` and
  ``{actions}`` slots (the task text and the trajectory) are replaced by ONE slot, the service's L0 map rendered as
  text (``observations``), because the map holds no task text (P2 brief, Team MAP: leakage); two sentences ask for
  pitfalls / required ordering and forbid record values; a word cap is added.
* ``skillweaver/knowledge_base/knowledge_base.py``, the semantic part of ``KnowledgeBase``: one free-text
  ``semantic_knowledge`` document kept next to the procedural knowledge, passed back in on every update, saved and
  loaded with it. Here: ``payload["l3"]["text"]`` of each service map entry, versioned by the knowledge repository.
  (At f2a63d6 the template is shipped but ``KnowledgeBase.update`` no longer calls it --
  ``semantic_update_diagnostics = None``; this port restores the update as the template describes it.)

New glue: the call goes through ``swm2.skills.synthesis.call_logged`` (hash-chained ``LLMCallLog`` record per attempt,
nonce + origin in the call's meta so a live call is matched to its cost-ledger row; a truncated answer is retried
once), output checks (``check_summary``: no identifiers, emails, code or over-long text; refused output keeps the
previous summary), a call cap, and a $0 guard: a live model (``llmlog.origin_of(llm) == "live"``) is refused unless
``allow_live=True`` (round 3 runs fakes only). ``ScriptedMapSummarizer`` is the fake.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from swm2.knowledge.hygiene import identifier_tokens
from swm2.knowledge.schema import approx_tokens
from swm2.skills.llmlog import LLMCallLog, origin_of
from swm2.skills.synthesis import call_logged

from .l0 import value_like_tokens
from .render import render_markdown
from .store import MapStore, l0_digest

PURPOSE = "map_semantic_update"
L3_AUTHOR = "consolidation:L3-map"
MAX_WORDS = 120

# Adapted from SkillWeaver skillweaver/templates/kb_semantic_update.md (MIT, OSU-NLP, f2a63d6); see module docstring.
SEMANTIC_UPDATE_TEMPLATE = """You are learning how to use the {service} API of a software environment. You maintain a 'knowledge base' of content about this API. Your knowledge base should be feature-centric: each section should describe a feature of the API. Make sure to describe all features that you interact with, even if they seem obvious. Be concise.

Here is the current content of the knowledge base:
<semantic_knowledge>
{semantic_knowledge}
</semantic_knowledge>

Agents used the API in earlier episodes. Here is what they observed, summarised from their own calls and responses (routes, argument fields, response fields, errors and what fixed them, and which response fields supplied the values of later calls):
<observations>
{observations}
</observations>

Please reason about what you have observed. Consider whether there is any new information that you feel you should add to the knowledge base, above all pitfalls (errors and what fixed them) and required ordering (which call must come first because it supplies a value). Then, write an updated version of the knowledge base including your new information. Use Markdown, and pretend that you are writing professional documentation. The highest level of heading should be the name of the service. Make sure to not leave out things that previously existed in the knowledge base. That is, you should respond with the content of the new knowledge base in its entirety, in at most {max_words} words. Do not include any Python code in your knowledge base! Do not include record identifiers, email addresses, names or other values; describe routes and fields only."""


def observations_text(payload: Mapping[str, Any], max_chars: int = 6000) -> str:
    """The L0 map of one service as the prompt's observations (no L3 section, no task text)."""
    p = {k: v for k, v in payload.items() if k != "l3"}
    txt = render_markdown(p)
    return txt if len(txt) <= max_chars else txt[:max_chars].rsplit("\n", 1)[0] + "\n(... more observations cut)"


def build_messages(payload: Mapping[str, Any], *, max_words: int = MAX_WORDS) -> list[dict[str, Any]]:
    prev = str((payload.get("l3") or {}).get("text", "")).strip()
    user = SEMANTIC_UPDATE_TEMPLATE.format(service=payload["service"], semantic_knowledge=prev,
                                           observations=observations_text(payload), max_words=max_words)
    return [{"role": "system", "content": "You write concise technical documentation of software APIs."},
            {"role": "user", "content": user}]


def parse_summary(text: str) -> str | None:
    """The knowledge-base text of an answer (code fences stripped); None when empty."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:markdown|md)?\s*\n", "", t)
    t = re.sub(r"\n```\s*$", "", t).strip()
    return t or None


_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")
_CODE = re.compile(r"```|^\s*(def|import|from|class)\s+\w", re.M)


def check_summary(text: str, *, max_tokens: int, forbidden: Iterable[str] = ()) -> list[str]:
    """Reasons to refuse a summary (empty list: accepted): Python code (the template forbids it), an email address,
    record identifiers (``swm2.knowledge.hygiene.identifier_tokens``), over ``max_tokens``, or any ``forbidden``
    string (e.g. task-text shingles a caller holds)."""
    why = []
    if _CODE.search(text):
        why.append("code")
    if _EMAIL.search(text):
        why.append("email")
    ids = [t for t, _ in identifier_tokens(text) if not t.startswith("{")] + value_like_tokens(text)
    if ids:
        why.append(f"identifiers {ids[:3]}")
    if approx_tokens(text) > max_tokens:
        why.append(f"{approx_tokens(text)} tokens > {max_tokens}")
    low = text.lower()
    hit = [f for f in forbidden if f and f.lower() in low]
    if hit:
        why.append("forbidden text")
    return why


class MapConsolidator:
    """L3 over a ``MapStore``: one logged builder call per service whose L0 map changed since its last summary."""

    def __init__(self, llm: Any, log: LLMCallLog, *, learner_run: str = "map-L3", max_words: int = MAX_WORDS,
                 max_summary_tokens: int = 220, budget: int = 900, retry_budget: int = 1800,
                 max_calls: int | None = 20, allow_live: bool = False) -> None:
        if origin_of(llm) == "live" and not allow_live:
            raise PermissionError("map L3 with a live model needs allow_live=True (round 3 is $0: fakes only)")
        self.llm = llm
        self.log = log
        self.learner_run = learner_run
        self.max_words = max_words
        self.max_summary_tokens = max_summary_tokens
        self.budget = budget
        self.retry_budget = retry_budget
        self.max_calls = max_calls

    def run(self, store: MapStore, *, env: str | None = None, t: int | None = None,
            services: Iterable[str] | None = None, forbidden: Iterable[str] = (), force: bool = False) -> dict[str, Any]:
        pays = store.payloads(env)
        names = sorted(services) if services is not None else sorted(pays)
        forbidden = list(forbidden)
        rep: dict[str, Any] = {"services": {}, "calls": 0, "cost_usd": 0.0, "commit": None}
        changed: dict[str, dict[str, Any]] = {}
        for s in names:
            p = pays.get(s)
            if p is None:
                continue
            dig = l0_digest(p)
            if not force and (p.get("l3") or {}).get("l0_digest") == dig:
                rep["services"][s] = {"status": "up to date"}
                continue
            if self.max_calls is not None and rep["calls"] >= self.max_calls:
                rep["services"][s] = {"status": "skipped: call cap"}
                continue
            msgs = build_messages(p, max_words=self.max_words)
            status, text, ids, cost, err = call_logged(self.llm, self.log, msgs, purpose=PURPOSE,
                                                       learner_run=self.learner_run, budget=self.budget,
                                                       retry_budget=self.retry_budget,
                                                       meta={"service": s, "l0_digest": dig}, parse=parse_summary)
            rep["calls"] += len(ids)
            rep["cost_usd"] += cost
            if status != "ok" or not text:
                rep["services"][s] = {"status": f"failed: {err}"[:200], "call_ids": ids}
                continue
            why = check_summary(text, max_tokens=self.max_summary_tokens, forbidden=forbidden)
            if why:
                rep["services"][s] = {"status": "refused", "reasons": why, "call_ids": ids}
                continue
            p["l3"] = {"text": text, "call_ids": ids, "origin": origin_of(self.llm), "l0_digest": dig, "t": t,
                       "purpose": PURPOSE, "learner_run": self.learner_run}
            changed[s] = p
            rep["services"][s] = {"status": "updated", "call_ids": ids, "tokens": approx_tokens(text)}
        if changed:
            rep["commit"] = store.write(changed, message=f"L3 map summaries ({len(changed)} services)", t=t,
                                        author=L3_AUTHOR)
        rep["cost_usd"] = round(rep["cost_usd"], 6)
        return rep


class ScriptedMapSummarizer:
    """Fake builder model for the L3 prompt ("mechanics only, not evidence"): a generic procedure over the prompt
    it is given. It keeps the previous knowledge base, then adds one line per error fix, per error never fixed and
    per data-flow edge found in the observations (in their order), up to ``max_lines``. ``leak`` appends a value
    that ``check_summary`` must refuse (tests)."""
    alias = "fake-map-summarizer"

    def __init__(self, max_lines: int = 5, leak: str = "") -> None:
        self.max_lines = max_lines
        self.leak = leak
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], *, purpose: str = "", max_tokens: int = 0,
             meta: dict[str, Any] | None = None, **kw: Any) -> Any:
        from swm2.core.fakes import _result  # noqa: PLC0415 -- the shared fake ChatResult builder
        self.calls += 1
        user = str(next((m.get("content", "") for m in messages if m.get("role") == "user"), ""))
        prev = _between(user, "<semantic_knowledge>", "</semantic_knowledge>").strip()
        obs = _between(user, "<observations>", "</observations>")
        svc = re.search(r"use the (\S+) API", user)
        lines = [ln for ln in prev.splitlines() if ln.strip() and not ln.startswith("# ")]
        for ln in obs.splitlines():
            ln = ln.strip()
            if len(lines) >= self.max_lines:
                break
            if ln.startswith("fix: "):
                lines.append("- Pitfall: " + ln[5:])
            elif ln.startswith("error: "):
                lines.append("- Known failure: " + ln[7:])
            elif ln.startswith("flow: "):
                lines.append("- Ordering: " + ln[6:])
        lines = list(dict.fromkeys(lines))
        text = f"# {svc.group(1) if svc else 'service'}\n" + "\n".join(lines) + (f"\n{self.leak}" if self.leak else "")
        res = _result(text, None, user)
        res.raw.setdefault("choices", [{}])[0]["finish_reason"] = "stop"
        return res


def _between(text: str, a: str, b: str) -> str:
    i = text.find(a)
    j = text.find(b, i + len(a)) if i >= 0 else -1
    return text[i + len(a):j] if i >= 0 and j >= 0 else ""


__all__ = ["SEMANTIC_UPDATE_TEMPLATE", "PURPOSE", "MapConsolidator", "ScriptedMapSummarizer", "build_messages",
           "check_summary", "observations_text", "parse_summary", "L3_AUTHOR"]
