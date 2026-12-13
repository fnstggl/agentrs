"""Block reasoning learner for the Continual Learning Bench adapter.

The same session machinery as ``swm2.learner.block`` / ``notes_block`` (one ``AgentEngine`` session per block of N
served requests; bounded turns, tool calls and writes; the learner sees only what the agent saw; its writes go
through tools into token-bounded stores; every session is written to ``<root>/blocks/bNNN.json``), with instructions
for ENVIRONMENT knowledge instead of hidden decision policy.

What the learner writes: the MAP, the durable KNOWLEDGE, and short NOTES about single requests (a bounded scratch
list with eviction). It does not write skills: those are mined mechanically from verified actions (``stores``).
A durable write that overflows its budget is kept, and ``compact`` then runs a second session whose only job is to
bring the store back under its budget (merge, shorten, move single-request content to a note); only if that fails
are the oldest entries evicted, and the evicted keys are logged. Nothing is refused silently for size.

After an observed change of the environment (``stores.mark_changed``) the session is told so: the stale entries
are listed and it has to rebuild them from what the block shows.

The instructions are generic: they name no benchmark task, table, column or answer.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from swm2.learner.engine import AgentEngine, LearnBudget, LearnSession
from swm2.runtime.loop import ToolResult, ToolSpec

from .stores import KINDS, NOTES_MAX, Stores

OBS_CHARS = 6000        # per observation in the block detail
EPISODE_CHARS = 30000   # per request in the block detail
REQUEST_CHARS = 14000   # head and tail are kept (a long request often ends with the feedback on the previous one)
ACTION_CHARS = 6000
LINE_CHARS = 260
TABLE_MAX_LINES = 80

INSTRUCTIONS = """You maintain the persistent MEMORY of an agent that serves a long stream of requests in ONE
persistent environment. After each block of served requests you get them exactly as the agent saw them: the request,
every action with its result, and the final feedback. The agent will NOT see this material again. Before every
future request it is shown only the memory; it then has to finish the request with as few exploratory actions as
possible and must not get the final result wrong. Future requests differ from past ones but concern the same
environment, so what pays off is knowledge of the environment, not the answers to past requests.

You write three stores:
- MAP (map_set, map_del): structure. One entry per entity of the environment (a table, endpoint, file, object type
  ...): its exact name, which part of the environment it belongs to, ALL its fields as observed (exact names, type,
  meaning), how it links to other entities (keys), and its size when seen. Copy identifiers exactly. When a result
  showed the structure of several entities at once, write an entry for EVERY one of them, not only those the
  request needed: a complete map saves an inspection action in every later request.
- KNOWLEDGE (know_set, know_del): DURABLE facts about the environment that hold for any request: value formats,
  units and encodings (with an observed example value); differences between parts of the environment that look
  alike; things that are missing; how a kind of result has to be computed or written, once feedback has CONFIRMED
  it. One entry per topic; a fact is stated once, as a fact, without the story of how it was found.
- NOTES (note_add): what concerns ONE request and is not yet a fact: "a request asking for <kind of result> was
  answered with <approach> and was wrong (correct value was ...); untested: <the alternative>". Only the newest
  {notes_max} notes are kept, the oldest is dropped automatically, so a note costs nothing. When a later request
  settles what a note left open, write the settled fact to KNOWLEDGE. Never put the outcome of a single request
  into KNOWLEDGE.
A fourth store, VERIFIED PIECES (text shared by actions that worked in several requests), is kept by the system
itself; you cannot edit it and need not repeat it.{code_note}

How to work:
- Go through the block action by action: what did the agent have to find out by exploring? Each such thing belongs
  in the memory, so that no later request has to explore for it again. Then check the current memory against the
  block: what in it was missing, misleading or wrong?
- Record only what the material shows; mark a guess "(unverified)". Prefer exact observed values over descriptions.
- A fact observed on one entity is not a fact about its look-alikes. Scope every format, unit and encoding fact to
  the entity it was observed on. When structure is first seen, compare look-alike entities field by field and
  record each difference in name or type (a field that is a whole number in one and a decimal in another, an extra
  twin field, a text flag against a numeric one) in KNOWLEDGE as "differs -- check values before use" until a
  request has checked it; then replace it by what was found.
- When the feedback says the result was wrong and shows the correct one, work out from the observations which
  assumption was wrong (a unit, a format, a filter, the wrong entity, duplicates, a stale or half-filled field, the
  form of the result). If the observations PROVE the cause, correct the fact in KNOWLEDGE or the MAP. If they do
  not, add a NOTE.
- Entries marked STALE were written before the environment was observed to change. Rebuild them from this block:
  rewrite (map_set) every entity whose current structure the block shows -- compare it field by field with the old
  entry and say in the entry what is new, renamed or gone; delete (map_del) what no longer exists; correct
  KNOWLEDGE entries the new observations contradict. Rewriting an entry clears its STALE mark. An entity the block
  does not show stays STALE; do not rewrite it from memory.
- Writing an existing key replaces the entry: keep entries current instead of adding near-duplicates. Dense text,
  no narrative, no request ids. A write that takes a store over its budget is kept, but you must then bring the
  store back under the budget in this session: merge entries, shorten them, move single-request content to a note.

At most {max_writes} writes in this session; issue several tool calls in one turn. When finished, reply with a
one-line summary and no tool call."""

CODE_NOTE = """
So is CODE SKILLS: files the agent wrote in its persistent workspace that ran and preceded a good outcome, with
their outcomes so far. For a CODE SKILL you can write the description the agent is shown -- skill_doc(path, text):
what the file does, its arguments and the data files it reads, its output, how to call it, and its known limits,
in one or two lines. Do this whenever a skill is new, changed, or FLAGGED (then say what in it probably caused the
worse outcome and what to repair, as far as the material shows)."""

COMPACT = """You maintain the persistent MEMORY of an agent that serves a long stream of requests in one
environment (see the stores below). The {kinds} store(s) are OVER their token budget. Your only job now: bring
them under the budget WITHOUT losing durable facts about the environment.
- Merge entries about the same topic; state each fact once, densely; drop narrative and the history of how a fact
  was found.
- What concerns a single past request (it was answered so, the correct value was that) is not a durable fact:
  move what is still unresolved to note_add (one short note; only the newest {notes_max} notes are kept) and
  delete it from the store.
- Never shorten by dropping field names from a MAP entry.
Use map_set / map_del / know_set / know_del / note_add. Each result tells you the store's size. Stop (reply with one
line, no tool call) as soon as every store is within its budget. If you stop while a store is still over, its
oldest entries are removed."""


def _cut(s: str, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 20] + f" ...[+{len(s) - n + 20} chars]"


def _cut_mid(s: str, n: int) -> str:
    s = str(s)
    if len(s) <= n:
        return s
    h = int(n * 0.55)
    return s[:h] + f"\n ...[{len(s) - n} chars left out]...\n" + s[-(n - h):]


def _one_line(s: str) -> str:
    return " ".join(str(s).split())


def episode_text(rec: dict[str, Any]) -> str:
    lines = [f"[request t={rec['t']}] REQUEST:\n{_cut_mid(rec['request'], REQUEST_CHARS)}", "ACTIONS:"]
    used = 0
    for i, s in enumerate(rec["steps"], 1):
        obs = _cut(s.get("obs", ""), OBS_CHARS)
        if used + len(obs) > EPISODE_CHARS:
            obs = _cut(obs, 300)
        used += len(obs)
        lines.append(f"({i}) {_cut_mid(json.dumps(s['action'], ensure_ascii=False), ACTION_CHARS)}\n -> {obs}")
    if len(rec["steps"]) == 0:
        lines.append("(none)")
    lines.append(f"FINAL FEEDBACK: {_cut(rec.get('feedback', ''), 1200)}")
    return "\n".join(lines)


def table_line(rec: dict[str, Any]) -> str:
    return _cut(f"t={rec['t']} | {len(rec['steps'])} actions | {_one_line(rec.get('feedback', ''))[:110]} | "
                f"{_one_line(rec['request'])}", LINE_CHARS)


def _sizes(stores: Stores) -> str:
    return ", ".join(f"{k} {stores.tokens(k)}/{stores.budgets[k]}" for k in ("map", "knowledge"))


def build_material(stores: Stores, block: list[dict[str, Any]]) -> str:
    st = stores.state
    lines = [f"## Block {st['n_blocks'] + 1}: {len(block)} served request(s), stream position "
             f"t={block[0]['t']}..{block[-1]['t']}", ""]
    stale = {k: [n for n, e in st[k].items() if e.get("stale")] for k in ("map", "skills")}
    if st["changes"] and stale["map"]:
        c = st["changes"][-1]
        lines += [f"CHANGE OBSERVED at t={c['t']}: {c['evidence']}",
                  f"STALE map entries (not re-observed since; rebuild those this block shows): {stale['map']}", ""]
    lines += [f"CURRENT MEMORY (exactly what the agent is shown; tokens used / budget: {_sizes(stores)}):",
              stores.render() or "(empty)", "",
              "EARLIER REQUESTS, oldest first (stream position | actions | feedback | request):"]
    lines += (st["episodes"][-TABLE_MAX_LINES:] or ["(none)"])
    lines += ["", "THIS BLOCK in full (action -> result):", "\n\n".join(episode_text(r) for r in block)]
    return "\n".join(lines)


class MemoryTools:
    """The write side of one session."""

    def __init__(self, stores: Stores, t: int, *, max_writes: int, history: list[dict[str, Any]]) -> None:
        self.stores, self.t, self.max_writes, self.history, self.writes = stores, t, max_writes, history, 0

    def _done(self, op: str, key: str, ok: bool, msg: str, entry: dict[str, Any] | None = None) -> ToolResult:
        if ok:
            self.writes += 1
            self.history.append({"t": self.t, "op": op, "key": key, "entry": entry})
        return ToolResult(ok, msg)

    def _text(self, kind: str, op: str, a: dict[str, Any], key_arg: str) -> ToolResult:
        if self.writes >= self.max_writes:
            return ToolResult(False, f"write budget of {self.max_writes} for this session is used up; finish")
        text = _one_line(a.get("text") or "")
        if not text:
            return ToolResult(False, "text is required")
        entry = {"text": text, "t": self.t}     # a rewritten entry is current: no stale mark
        ok, msg = self.stores.put(kind, a.get(key_arg), entry)
        return self._done(op, str(a.get(key_arg)), ok, msg, entry)

    def map_set(self, s: Any, a: dict[str, Any]) -> ToolResult:
        return self._text("map", "map_set", a, "entity")

    def know_set(self, s: Any, a: dict[str, Any]) -> ToolResult:
        return self._text("knowledge", "know_set", a, "key")

    def _del(self, kind: str, op: str, key: Any) -> ToolResult:
        ok, msg = self.stores.delete(kind, key)
        return self._done(op, str(key), ok, msg)

    def map_del(self, s: Any, a: dict[str, Any]) -> ToolResult:
        return self._del("map", "map_del", a.get("entity"))

    def know_del(self, s: Any, a: dict[str, Any]) -> ToolResult:
        return self._del("knowledge", "know_del", a.get("key"))

    def note_add(self, s: Any, a: dict[str, Any]) -> ToolResult:
        text = _one_line(a.get("text") or "")
        if not text:
            return ToolResult(False, "text is required")
        return self._done("note_add", text[:40], True, self.stores.add_note(text, self.t), {"text": text})

    def skill_doc(self, s: Any, a: dict[str, Any]) -> ToolResult:
        from .codeskills import same_file
        reg = self.stores.state.get("code", {})
        key = next((k for k in reg if same_file(k, str(a.get("path") or ""))), None)
        text = _one_line(a.get("text") or "")[:400]
        if key is None or not text:
            return ToolResult(False, f"no such code skill (registered: {sorted(reg)}) or empty text; skills are "
                                     "registered by the system only")
        reg[key].update(text=text, doc_by_learner=True)
        return self._done("skill_doc", key, True, "description updated", {"text": text})

    def tools(self) -> list[ToolSpec]:
        def spec(name: str, desc: str, props: dict[str, str], handler: Any) -> ToolSpec:
            return ToolSpec(name, desc, {"type": "object", "properties": {
                k: {"type": "string", "description": v} for k, v in props.items()}, "required": list(props)}, handler)
        return [
            spec("map_set", "Add or replace the MAP entry of one entity.",
                 {"entity": "exact name of the entity", "text": "the complete entry"}, self.map_set),
            spec("map_del", "Delete a MAP entry.", {"entity": "exact name"}, self.map_del),
            spec("know_set", "Add or replace one durable KNOWLEDGE entry.",
                 {"key": "short topic name", "text": "the complete entry"}, self.know_set),
            spec("know_del", "Delete a KNOWLEDGE entry.", {"key": "topic name"}, self.know_del),
            spec("note_add", "Add a short note about a single request (the oldest notes are dropped automatically).",
                 {"text": "the note, at most two sentences"}, self.note_add)] + ([] if not getattr(self.stores, "code_on", True) else [
            spec("skill_doc", "Set the description of a registered CODE SKILL.",
                 {"path": "the skill's path as listed", "text": "what it does, inputs, outputs, how to call, limits"},
                 self.skill_doc)])


def _session(stores: Stores, llm: Any, instr: str, material: str, t: int, *, max_turns: int, max_tool_calls: int,
             max_tokens: int, max_writes: int, meta: dict[str, Any]) -> tuple[Any, list[dict[str, Any]], int, list[Any]]:
    st = stores.state
    before = copy.deepcopy({k: st[k] for k in KINDS})
    rep, history, attempt, usages = None, [], 0, []
    for attempt in (1, 2):   # a session that ends with a model error is retried once from the memory as it was
        st.update(copy.deepcopy(before))
        history = []
        book = MemoryTools(stores, t, max_writes=max_writes, history=history)
        session = LearnSession("L2B", material, book.tools(),
                               LearnBudget(max_turns=max_turns, max_tool_calls=max_tool_calls, max_tokens=max_tokens),
                               meta={**meta, "attempt": attempt})
        rep = AgentEngine(llm).learn(session, instr)
        usages.append(rep.usage.as_dict())
        if rep.stopped != "error":
            break
    return rep, history, attempt, usages


def compact(stores: Stores, llm: Any, t: int, *, max_tokens: int = 4096) -> dict[str, Any]:
    """Bring the durable stores back under their budgets: one session that may only reorganise; then, if a store is
    still over, eviction of its oldest entries (logged). -> what happened."""
    over = stores.over()
    out: dict[str, Any] = {"over_before": {k: stores.tokens(k) for k in over}, "usage_attempts": [], "evicted": {}}
    if not over:
        return out
    material = (f"Budgets: {_sizes(stores)}. Over budget: {over}.\n\nCURRENT MEMORY:\n{stores.render()}")
    rep, history, _, usages = _session(
        stores, llm, COMPACT.format(kinds=" and ".join(k.upper() for k in over), notes_max=NOTES_MAX), material, t,
        max_turns=5, max_tool_calls=40, max_tokens=max_tokens, max_writes=40, meta={"compact": True})
    out.update(usage_attempts=usages, stopped=rep.stopped, ops=len(history))
    for k in stores.over():
        out["evicted"][k] = stores.evict_to_budget(k)
    out["after"] = {k: stores.tokens(k) for k in over}
    return out


def run_block(stores: Stores, llm: Any, block: list[dict[str, Any]], *, max_turns: int = 6, max_tool_calls: int = 30,
              max_tokens: int = 4096, max_writes: int = 24) -> dict[str, Any]:
    """One learner session over ``block`` (episode records), compaction if a store overflowed, then the block is
    closed and the stores are saved."""
    st = stores.state
    n = int(st["n_blocks"]) + 1
    t = block[-1]["t"]
    rebuilding = bool(stores.n_stale()["map"])
    material = build_material(stores, block)
    instr = INSTRUCTIONS.format(max_writes=max_writes + (12 if rebuilding else 0), notes_max=NOTES_MAX,
                                code_note=CODE_NOTE if getattr(stores, "code_on", True) else "")
    before = copy.deepcopy({k: st[k] for k in KINDS})
    rep, history, attempt, usages = _session(
        stores, llm, instr, material, t, max_turns=max_turns + (2 if rebuilding else 0), max_tool_calls=max_tool_calls + 12,
        max_tokens=max_tokens, max_writes=max_writes + (12 if rebuilding else 0), meta={"block": n})
    comp = compact(stores, llm, t, max_tokens=max_tokens)
    usages += comp["usage_attempts"]
    tools = [e for e in rep.log if e.get("kind") == "tool"]
    ops: dict[str, int] = {}
    for e in tools:
        if e.get("ok"):
            ops[e["tool"]] = ops.get(e["tool"], 0) + 1
    summary = {"block": n, "t": [r["t"] for r in block], "stopped": rep.stopped, "turns": rep.turns,
               "tool_calls": rep.tool_calls, "ok_calls": rep.ok_calls, "ops": dict(sorted(ops.items())),
               "attempts": attempt, "rebuilding": rebuilding,
               "refused": [_cut(str(e.get("result")), 160) for e in tools if not e.get("ok")],
               "errors": [_cut(str(e.get("error")), 200) for e in rep.log if e.get("kind") == "error"][:3],
               "final": rep.final[:600], "material_chars": len(material),
               "material_sha": hashlib.sha256(material.encode()).hexdigest()[:16], "usage_attempts": usages,
               "compaction": {k: v for k, v in comp.items() if k != "usage_attempts"} if comp["over_before"] else None,
               **{f"{k}_after": v for k, v in stores.counts().items()}}
    st["episodes"] += [table_line(r) for r in block]
    st["pending"] = []
    st["n_blocks"] = n
    st["t"] = t
    stores.save()
    d = Path(stores.root) / "blocks"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"b{n:03d}.json").write_text(json.dumps(
        {"summary": summary, "instructions": instr, "material": material, "log": rep.log, "history": history,
         "memory_before": before, "memory_after": {k: st[k] for k in KINDS}},
        ensure_ascii=False, default=str, indent=1))
    return summary


__all__ = ["COMPACT", "INSTRUCTIONS", "MemoryTools", "build_material", "compact", "episode_text", "run_block",
           "table_line"]
