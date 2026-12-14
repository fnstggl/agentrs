"""Fair free-text notes baseline of the block learner (arms R1B / R1BS; ``SWMConfig.l2_block_mode = "notes"``).

Everything the block learner (``swm2.learner.block``) gets, the notes learner gets too: the same model and settings
(the L2 client, ``l2_max_tokens`` per call, ``l2_block_max_turns`` turns), one session per block of N served tasks
with a flush at the end of a stream, the same material text (``block.build_material``: documents, the block in
full, one line per graded request so far) and the same reasoning guidance (``block.INTRO`` + ``block.REASONING``).
What it does NOT get is the structure: there is ONE tool, ``notes_write(text)``, which REPLACES a free-text
document of at most ``budget`` tokens. No ``when``, no computed status, no recheck after every task, no guard. The
document is shown to the executor at turn 0 under the same header as the rulebook (``block.HEAD_COMMON``).

State: ``state["l2_block"]["notes"] = {"text", "version"}`` next to the pending block and the episode list
(checkpointed with everything else); session records go to ``<root>/rules/blocks/bNNN.json`` and every write to
``<root>/rules/history.jsonl`` like the rulebook's.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from swm2.knowledge.schema import approx_tokens
from swm2.runtime.loop import BasePlugin, ToolResult, ToolSpec

from . import block as B
from .engine import AgentEngine, LearnBudget, LearnSession, exhaustion

NOTES_TOOLS = """
The notes document. It is free text of at most {budget} tokens that you write as a whole: notes_write(text)
REPLACES the document (what you do not write again is gone), so carry over everything that still holds. Nothing
checks it for you: before writing, test every rule of it yourself against the listed requests. Mark a rule as
tentative when it is a best guess after failures, and take out or correct what newer requests refute.

Tool: notes_write (replace the whole document). At most {max_writes} writes; request ids appear in the material (for
example {ep_example}) -- they are for your reasoning, not for the document. When finished, reply with a
one-paragraph summary and no tool call."""

INSTRUCTIONS = (B.INTRO.replace("{what}", "notes document").replace("{shape}", "free text") + B.REASONING
                + NOTES_TOOLS)


def notes_of(st: dict[str, Any] | None) -> dict[str, Any]:
    return (st or {}).get("notes") or {"text": "", "version": 0}


def render(st: dict[str, Any] | None) -> str:
    """The executor's briefing: ``""`` without notes; the shared header, then the document."""
    text = str(notes_of(st).get("text") or "").strip()
    return f"{B.HEAD_COMMON}\n{text}" if text else ""


class NotesDocPlugin(BasePlugin):
    """Puts the notes document into the executor's system prompt (turn 0). No tool, no later notes."""

    name = "rules"

    def __init__(self, st: dict[str, Any], budget_tokens: int, trace: dict[str, Any] | None = None,
                 explore: bool = False) -> None:
        self.st, self.budget, self.trace = st, int(budget_tokens), trace if trace is not None else {}
        self.explore = bool(explore)

    def brief(self, task: Any) -> str:
        text = render(self.st)
        if self.explore and self.st.get("focus") and self.st.get("explore"):   # the same exploration as the rules arm
            from . import analysis as an_  # noqa: PLC0415
            text = "\n".join([text or B.HEAD_COMMON, B.EXPLORE_HEAD] + an_.agenda_lines(self.st["explore"]))
        self.trace.update(tokens=approx_tokens(text) if text else 0, budget=self.budget, rules=0, settled=0,
                          contradicted=0, notes=True, version=int(notes_of(self.st).get("version", 0)),
                          sha256=hashlib.sha256(text.encode()).hexdigest()[:16] if text else "")
        return text


class NotesBook:
    """The write side of one session: the single tool over the state dict."""

    def __init__(self, st: dict[str, Any], *, budget_tokens: int, max_writes: int, block: int,
                 history: list[dict[str, Any]]) -> None:
        self.st, self.budget, self.max_writes = st, int(budget_tokens), int(max_writes)
        self.block, self.history, self.writes = int(block), history, 0

    def notes_write(self, s: Any, a: dict[str, Any]) -> ToolResult:
        if self.writes >= self.max_writes:
            return ToolResult(False, f"write budget of {self.max_writes} for this session is used up; finish with "
                                     "a summary")
        text = str(a.get("text") or "").strip()
        if not text:
            return ToolResult(False, "text is required (the whole document)")
        tok = approx_tokens(text)
        if tok > self.budget:
            return ToolResult(False, f"not written: the document would take {tok} tokens, the budget is "
                                     f"{self.budget}. State it more compactly")
        old = notes_of(self.st)
        self.writes += 1
        self.st["notes"] = {"text": text, "version": int(old.get("version", 0)) + 1}
        self.history.append({"block": self.block, "version": self.st["notes"]["version"], "op": "notes_write",
                             "tokens": tok, "text": text, "previous_sha256": hashlib.sha256(
                                 str(old.get("text") or "").encode()).hexdigest()[:16]})
        return ToolResult(True, f"document replaced ({tok}/{self.budget} tokens)")

    def tools(self) -> list[ToolSpec]:
        return [ToolSpec("notes_write", "Replace the whole notes document with this text.",
                         {"type": "object", "properties": {"text": {
                             "type": "string", "description": f"the complete document (<= {self.budget} tokens)"}},
                          "required": ["text"]}, self.notes_write)]


FOCUS_NOTES = """
This session is about ONE request type: [{kind}]. The notes document has one SECTION per request type;
notes_write(text) REPLACES the section of this type (what you do not write again is gone), the other sections stay
as they are. The whole document may take at most {budget} tokens. Nothing checks the notes for you.

How to work -- keep your reasoning SHORT: the comparisons are already made in the PRE-ANALYSIS (computed
mechanically from every graded request of this type). Verify and write.
1. Section B lists conditions that separate the full scores of the decisions. Put into the notes every one that
   says something the documents do NOT say (a bound other than the documented one, a decision the documents do not
   prescribe there, a sum of two fields); skip what restates the documents and what is an accident of very few
   requests.
2. Sections C and D: where everything tried scored below 100, note the situation, what failed, and the ONE
   untried decision the agent should try next (marked tentative).
3. Take out or correct what newer requests refute. Prefer general attributes to lists of ids. The policy can
   change over time (t orders the requests).

Tool: notes_write (replace this type's section). At most {max_writes} writes; request ids (for example
{ep_example}) are for your reasoning, not for the notes. When finished, reply with a one-paragraph summary and no
tool call."""


def _joined(sections: dict[str, str]) -> str:
    return "\n".join(f"## [{k}]\n{v}" for k, v in sections.items() if str(v).strip())


class SectionBook(NotesBook):
    """Focus mode: ``notes_write`` replaces the section of one request type; the budget is the whole document's."""

    def __init__(self, st: dict[str, Any], kind: str, **kw: Any) -> None:
        super().__init__(st, **kw)
        self.kind = kind

    def notes_write(self, s: Any, a: dict[str, Any]) -> ToolResult:
        if self.writes >= self.max_writes:
            return ToolResult(False, f"write budget of {self.max_writes} for this session is used up; finish with "
                                     "a summary")
        text = str(a.get("text") or "").strip()
        if not text:
            return ToolResult(False, "text is required (the whole section of this request type)")
        old = notes_of(self.st)
        sections = {**(old.get("sections") or {}), self.kind: text}
        doc = _joined(sections)
        tok = approx_tokens(doc)
        if tok > self.budget:
            return ToolResult(False, f"not written: the document would take {tok} tokens, the budget is "
                                     f"{self.budget}. State this section more compactly")
        self.writes += 1
        self.st["notes"] = {"text": doc, "version": int(old.get("version", 0)) + 1, "sections": sections}
        self.history.append({"block": self.block, "version": self.st["notes"]["version"], "op": "notes_write",
                             "kind": self.kind, "tokens": tok, "text": text})
        return ToolResult(True, f"section replaced (document {tok}/{self.budget} tokens)")


def run_focus(root: Path, state: dict[str, Any], llm: Any, *, domain: str, budget_tokens: int, max_turns: int,
              max_tool_calls: int, max_tokens: int, max_writes: int, flush: bool = False) -> dict[str, Any]:
    """The fair counterpart of ``block.run_focus``: the same sub-sessions (one per request type that is due), the
    same material (documents, mechanical pre-analysis, the block's requests of the type), the same limits and the
    same handling of an exhausted reply -- writing a free-text section instead of checked rules. No machine check,
    no repair/retire by the system, no exploration list."""
    st = B.state_of(state, create=True)
    ids = list(st["pending"])
    if not ids:
        return {"block": None, "stopped": "empty", "episodes": []}
    recs = {i: r for i in st["episodes"] if (r := B.load_record(root, i)) is not None}
    cases = B.cases_of(root, st)
    block = [recs[i] for i in ids if i in recs]
    n = int(st["n_blocks"]) + 1
    summary: dict[str, Any] = {"block": n, "episodes": ids, "n": len(block), "flush": bool(flush), "mode": "notes",
                               "focus": True, "sessions": [], "usage_attempts": [],
                               "mean_score": round(sum(r["score"] for r in block) / max(1, len(block)), 4)}
    detail: dict[str, Any] = {"block": n, "episodes": ids, "notes_before": copy.deepcopy(notes_of(st)),
                              "sessions": []}
    tot = {"turns": 0, "tool_calls": 0, "ok_calls": 0, "writes": 0, "exhausted": 0, "forced": 0,
           "forced_with_calls": 0}
    stops: list[str] = []
    if llm is None or not block or st.get("kind_spec") is None:
        summary.update(stopped="no learner" if llm is None else "no records" if not block else "no request types yet")
    else:
        due, left = B.focus_kinds(st, cases, set(ids), rules_mode=False)
        summary.update(kinds=due, kinds_left_out=left)
        for kind in due:
            doc = str(notes_of(st).get("text") or "")
            sec = str((notes_of(st).get("sections") or {}).get(kind) or "")
            current = [f"NOTES SECTION OF THIS TYPE (shown to the agent before every request; the whole document "
                       f"uses {approx_tokens(doc) if doc else 0} of {budget_tokens} tokens):", sec or "(empty)"]
            material, ex = B.build_focus_material(kind, block, recs, cases, st, domain=domain,
                                                  budget_tokens=budget_tokens, n=n, current=current)
            instr = ((B.INTRO.replace("{what}", "notes document").replace("{shape}", "free text") + FOCUS_NOTES)
                     .format(domain=domain or "operations", budget=budget_tokens, max_writes=max_writes, kind=kind,
                             ep_example=ex["ep_example"]))
            before = copy.deepcopy(notes_of(st))
            rep, book, history, attempt = None, None, [], 0
            for attempt in (1, 2):
                st["notes"] = copy.deepcopy(before)
                history = []
                book = SectionBook(st, kind, budget_tokens=budget_tokens, max_writes=max_writes, block=n,
                                   history=history)
                session = LearnSession("L2B", material, book.tools(),
                                       LearnBudget(max_turns=max_turns, max_tool_calls=max_tool_calls,
                                                   max_tokens=max_tokens),
                                       meta={"block": n, "attempt": attempt, "kind": kind})
                rep = AgentEngine(llm).learn(session, instr)
                summary["usage_attempts"].append(rep.usage.as_dict())
                if rep.stopped != "error":
                    break
            B._log_history(root, history)
            tools = [e for e in rep.log if e.get("kind") == "tool"]
            one = {"kind": kind, "stopped": rep.stopped, "turns": rep.turns, "tool_calls": rep.tool_calls,
                   "ok_calls": rep.ok_calls, "writes": book.writes, "attempts": attempt, **exhaustion(rep.log),
                   "material_chars": len(material), "usage": rep.usage.as_dict(),
                   "refused": [B._cut(str(e.get("result")), 200) for e in tools if not e.get("ok")][:6],
                   "errors": [B._cut(str(e.get("error")), 200) for e in rep.log if e.get("kind") == "error"][:3],
                   "final": rep.final[:600]}
            summary["sessions"].append(one)
            detail["sessions"].append({"kind": kind, "instructions": instr, "material": material, "log": rep.log,
                                       "history": history, "summary": one})
            stops.append(rep.stopped)
            for k in tot:
                tot[k] += int(one[k])
        summary.update(stopped=("error" if "error" in stops else "exhausted" if "exhausted" in stops
                                else "final" if stops else "nothing due"), attempts=1, **tot,
                       ops={"notes_write": tot["writes"]},
                       refused=[x for o in summary["sessions"] for x in o["refused"]][:6],
                       errors=[x for o in summary["sessions"] for x in o["errors"]][:3],
                       final=" | ".join(f"[{o['kind']}] {o['final'][:300]}" for o in summary["sessions"])[:1500],
                       material_chars=sum(o["material_chars"] for o in summary["sessions"]))
    st["pending"] = []
    st["n_blocks"] = n
    text = render(st)
    summary.update(rules=0, settled=0, tentative=0, contradicted=0, briefing_tokens=approx_tokens(text) if text else 0,
                   version=int(notes_of(st).get("version", 0)))
    detail.update(summary=summary, notes_after=copy.deepcopy(notes_of(st)), briefing=text)
    d = Path(root) / "rules" / "blocks"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"b{n:03d}.json").write_text(json.dumps(detail, ensure_ascii=False, default=str, indent=1))
    return summary


def run_block(root: Path, state: dict[str, Any], llm: Any, *, domain: str, budget_tokens: int, max_turns: int,
              max_tool_calls: int, max_tokens: int, max_writes: int, flush: bool = False,
              focus: bool = False) -> dict[str, Any]:
    """One notes session over the pending episodes (exactly those), then the block is closed -- the counterpart of
    ``block.run_block`` with the same session limits, retry rule and records."""
    st = B.state_of(state, create=True)
    if focus:
        st["focus"] = True
        return run_focus(root, state, llm, domain=domain, budget_tokens=budget_tokens, max_turns=max_turns,
                         max_tool_calls=max_tool_calls, max_tokens=max_tokens, max_writes=max_writes, flush=flush)
    ids = list(st["pending"])
    if not ids:
        return {"block": None, "stopped": "empty", "episodes": []}
    recs = {i: r for i in st["episodes"] if (r := B.load_record(root, i)) is not None}
    block = [recs[i] for i in ids if i in recs]
    earlier = [recs[i] for i in st["episodes"] if i in recs and i not in set(ids)]
    n = int(st["n_blocks"]) + 1
    summary: dict[str, Any] = {"block": n, "episodes": ids, "n": len(block), "flush": bool(flush), "mode": "notes",
                               "mean_score": round(sum(r["score"] for r in block) / max(1, len(block)), 4)}
    detail: dict[str, Any] = {"block": n, "episodes": ids, "notes_before": copy.deepcopy(notes_of(st))}
    if llm is None or not block:
        summary.update(stopped="no learner" if llm is None else "no records")
    else:
        cur = str(notes_of(st).get("text") or "")
        current = [f"CURRENT NOTES DOCUMENT (shown to the agent before every request; {approx_tokens(cur) if cur else 0}"
                   f" of {budget_tokens} tokens used):", cur or "(empty)"]
        material, ex = B.build_material(block, earlier, st, domain=domain, budget_tokens=budget_tokens,
                                        current=current)
        instr = INSTRUCTIONS.format(domain=domain or "operations", budget=budget_tokens, max_writes=max_writes,
                                    ep_example=ex["ep_example"])
        before = copy.deepcopy(notes_of(st))
        rep, book, history, attempt = None, None, [], 0
        for attempt in (1, 2):
            st["notes"] = copy.deepcopy(before)
            history = []
            book = NotesBook(st, budget_tokens=budget_tokens, max_writes=max_writes, block=n, history=history)
            session = LearnSession("L2B", material, book.tools(),
                                   LearnBudget(max_turns=max_turns, max_tool_calls=max_tool_calls,
                                               max_tokens=max_tokens), meta={"block": n, "attempt": attempt})
            rep = AgentEngine(llm).learn(session, instr)
            summary.setdefault("usage_attempts", []).append(rep.usage.as_dict())
            if rep.stopped != "error":
                break
        tools = [e for e in rep.log if e.get("kind") == "tool"]
        summary.update(stopped=rep.stopped, turns=rep.turns, tool_calls=rep.tool_calls, ok_calls=rep.ok_calls,
                       ops={"notes_write": sum(1 for e in tools if e.get("ok"))}, writes=book.writes,
                       attempts=attempt,
                       refused=[B._cut(str(e.get("result")), 160) for e in tools if not e.get("ok")][:6],
                       errors=[B._cut(str(e.get("error")), 200) for e in rep.log if e.get("kind") == "error"][:3],
                       final=rep.final[:1500], material_chars=len(material), **exhaustion(rep.log),
                       material_sha=hashlib.sha256(material.encode()).hexdigest()[:16])
        detail.update(instructions=instr, material=material, log=rep.log, history=history)
        B._log_history(root, history)
    st["pending"] = []
    st["n_blocks"] = n
    text = render(st)
    summary.update(rules=0, settled=0, tentative=0, contradicted=0, briefing_tokens=approx_tokens(text) if text else 0,
                   version=int(notes_of(st).get("version", 0)))
    detail.update(summary=summary, notes_after=copy.deepcopy(notes_of(st)), briefing=text)
    d = Path(root) / "rules" / "blocks"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"b{n:03d}.json").write_text(json.dumps(detail, ensure_ascii=False, default=str, indent=1))
    return summary


__all__ = ["INSTRUCTIONS", "SectionBook", "run_focus", "NotesBook", "NotesDocPlugin", "notes_of", "render", "run_block"]
