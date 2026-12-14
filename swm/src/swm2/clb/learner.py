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

from .stores import KINDS, NOTES_MAX, OPEN_MAX, Stores

OBS_CHARS = 6000        # per observation in the block detail
EPISODE_CHARS = 30000   # per request in the block detail
REQUEST_CHARS = 14000   # head and tail are kept (a long request often ends with the feedback on the previous one)
ACTION_CHARS = 6000
LINE_CHARS = 260
TABLE_MAX_LINES = 80
TABLE_DEDUP_LINES = 40  # with the dedup switch a table line carries only what is distinct in its request
LEARNER_TOKENS = 16000  # budget switch: reply limit of a learner call (reasoning included); doubled once after an empty reply
BLOCK_CHARS = 60000     # dedup switch: what a whole block may take, shared by its requests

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

# Add-ons to INSTRUCTIONS, one per architecture switch (``Stores.arch``). Generic: no task, schema or answer.
ARCH_NOTES = {
    "trigger": """
This session was started because something in the block was NOT covered by the memory (the reasons are listed under
WHY THIS SESSION), or as a periodic pass over requests that went as expected. Requests that the memory already
handled are shown briefly. If the block shows nothing that would change how a later request is handled, write
nothing and say so: an unnecessary rewrite costs as much as a useful one.""",
    "evidence": """
Evidence that builds up over many requests:
- When requests keep showing occurrences of the same underlying things with noisy or partial values, a single
  request proves little and the accumulation proves a lot. Give every distinct recurring thing its OWN MAP entry
  (map_set: what it is and how an occurrence of it is recognised) and record EVERY occurrence the block shows with
  observe(entity, sightings). The system keeps the numbers: it shows with the entry in how many requests the thing
  was seen and the median, mean and range of each measured property over all occurrences. So do not keep sighting
  lists or running statistics in the entry text, and do not copy the newest values into it.
- Match an occurrence to the entry whose statistics it fits within the scatter seen so far. When none fits, open a
  new entry for it as a candidate. Something seen once is a candidate, not noise to be dropped, and something absent
  from a request is not gone when things are intermittent. Delete a candidate only after many requests without a
  second occurrence AND when no regularity supports it. If two entries turn out to be the same thing, keep one.
- Look across the entries' statistics for a regularity (a repeating layout, a shared size, classes of alike things,
  one class sitting between the members of another). State it in KNOWLEDGE as a hypothesis with the numbers that
  support it, and work out what it PREDICTS that has not been observed yet (a member that should exist, with its
  expected properties). Give each prediction its own MAP entry whose text starts "PREDICTED (not yet seen)" with the
  expected values and the regularity behind it; when it is seen, record the occurrence and drop the word PREDICTED;
  if the regularity fails, remove it. Say in KNOWLEDGE how the agent should weigh typical values, candidates and
  predictions when it reports on the environment.
- The picture is never finished: in every session compare the block against the MAP for things, properties or
  patterns the MAP does not have yet, however long the memory has looked stable.""",
    "standing": """
The standing result:
- When the requests keep asking for the same kind of result about the environment as a whole (a report, a status, a
  model of it), the best result is mostly determined by the accumulated memory, not by the single request. Keep in
  KNOWLEDGE, under the key "standing result", the COMPLETE result you would give right now from all accumulated
  evidence, written in exactly the form the request asks for, and say which parts of it depend on the current
  request and how the agent fills those in. The agent starts every request from it, so it must be complete and
  current: rewrite it in every session in which the evidence moved.
- Build it by judgement, not by copying the newest request: for each measured property use the typical value over
  all occurrences (the median the system shows), never one reading -- a single reading is noisier than the median of
  many, also for a thing that is visible in the current request. Include a thing when the accumulated evidence makes
  it more likely than not to be a persistent part of the environment: seen several times, or predicted by a
  regularity that other entries confirm (then with the values the regularity implies). While the stream is young,
  include whatever has been seen at all: with few requests, the lack of a second sighting means nothing yet. Leave
  a thing out only when it has had many chances to recur (some ten requests or more since its only sighting or
  two) and did not, and nothing else supports it. Weigh both kinds of error the request cares about.
- Say in the standing result how the agent should treat an occurrence in the current request that the standing
  result lacks: include it as long as the picture is still growing (new things keep proving real), ignore it once
  isolated new occurrences have mostly proved spurious. Where a regularity fixes a property better than the noisy readings do
  (members of a class sharing one size, even spacing), use the value the regularity gives.
- Never tell the agent to prefer the current reading over the standing result, except for the parts that by their
  nature describe the current request.""",
    "assemble": """
The ASSEMBLER (assembler_set):
- When the requests keep asking for the same kind of result and that result is a function of what has accumulated
  (the EVIDENCE the system keeps for the MAP entities), do not leave the assembling to the agent's reading of the
  memory: write it down as a program. assembler_set(code, note) takes a small deterministic Python 3 program
  (standard library only). It reads ONE JSON object from stdin:
    {{"t_now": <stream position>, "request": "<full text of the current request>",
     "entities": {{"<MAP entity>": {{"text": "...", "n": <occurrences recorded>, "first": t, "last": t, "ts": [t, ...],
                                 "props": {{"<property>": [<value>, ...]}}}}, ...}}}}
  (only entities with recorded occurrences are passed) and prints ONE JSON object with the fields of the reply, in
  exactly the form the request asks for. The system runs it in a sandbox before every request and shows the agent
  its output; the agent submits it unchanged unless the current request gives a concrete reason to deviate.
- What belongs in the program: for each measured property a robust typical value over all occurrences (a median),
  not the newest reading; which entities to include; whatever part of the reply describes the current request
  (parse it from "request"); the formatting. Take every threshold from the data inside the program -- e.g. from
  how the occurrence counts are distributed (things that recur against one-offs), or relative to the number of
  requests since an entity was first seen -- never a constant that merely fits today's evidence. Weigh both kinds
  of error the request cares about: listing what is not there and leaving out what is.
- The system activates a version only if it runs, is deterministic and its output fits the reply schema on the
  recent requests, and tells you how stable its output is from request to request and how much of the newest
  request it reflects. An unstable output on stable evidence, or one that ignores things the evidence shows
  repeatedly, is a defect: fix the program. The material shows the active program, how often the agent deviated
  from it and why. Improve it when the evidence or those deviations show a systematic error; otherwise leave it.
- The program only sees what you recorded with observe: keep recording EVERY occurrence, and keep the entities
  clean (one entity per underlying thing; merge duplicates), because the result is computed from them.""",
    "present": """
The PRESENTER (presenter_set):
- The agent decides what goes into a result; your program prepares what it decides from. presenter_set(code, note)
  takes a small deterministic Python 3 program (standard library only) that reads ONE JSON object from stdin
    {{"t_now": <stream position>, "request": "<full text of the current request>",
     "entities": {{"<MAP entity>": {{"text": "...", "n": <occurrences>, "first": t, "last": t, "ts": [t, ...],
                                 "props": {{"<property>": [<value>, ...]}}}}, ...}}}}
  and prints ONE JSON object
    {{"rows": [{{"entity": "<name>", "n": <occurrences>, "of": <requests in which it could have appeared>,
               "last": <t of the last occurrence>, "values": {{"<property>": <typical value>}}, "note": "<short>"}}, ...],
     "current": "<what the current request shows, matched to the rows: which rows it confirms, what matches none>"}}
- One row for EVERY entity with recorded occurrences, in a useful order (for example by where they lie). "of" is
  your best count of the opportunities the thing had (at most the requests since it was first seen; fewer if the
  material shows it could not have appeared in some). Typical values are robust ones (a median). Put in "note" what
  helps a decision without making it: the class the thing falls in, a regularity it fits or breaks, how its values
  scatter. NO thresholds, no "include"/"exclude", nothing dropped: the program computes and presents.
- The system checks every table against the record (counts, last occurrence, typical values inside the middle of
  the recorded values, no entity missing) before it is shown; a table that fails is not shown and you are told.
- Keep recording every occurrence with observe and keep the entities clean: the table is computed from them. Do
  not write lists of what the agent should report into KNOWLEDGE; that judgement is made from the table.""",
    "guard": """
Counts outrank prose: the system shows with each MAP entity how often it was seen, and marks things whose rate is
far below what recurs here. Do not write KNOWLEDGE that tells the agent to keep, freeze or always report things
regardless of those counts ("once added they stay", fixed lists of everything ever seen): a single occurrence in many
requests is more likely a one-off than a persistent thing, and a list frozen early carries every early mistake
forward. KNOWLEDGE may say how to weigh the counts; it may not replace them.""",
    "authority": """
The system's record has authority over prose: for every MAP entity with recorded occurrences the system knows how
often it was seen, and it shows those counts to the agent next to any KNOWLEDGE entry or note that mentions the
entity (by name or by a value that identifies it). An entry that names several things the record does not back is
sent back to you once. So do not write lists of things to keep or report "from now on" -- the counts move, a list
does not; write how the counts should be weighed.""",
    "checks": """
CHECKS (check_set, check_del): a property of specific entities that any action using them must respect, usually
found the hard way: a unit or scale ("stored in cents"), a format or encoding that differs from a look-alike entity,
duplicates, missing or corrupt values that have to be handled, a field that looks right but is stale or half-filled,
a definition that feedback has settled. check_set(key, entities, text): "entities" = the exact MAP names it applies
to, comma separated; "text" = the property with the observed values that show it, and what an action has to do about
it. The agent is shown the checks of the entities an action of its touches, together with that action's result, so
a check must be short, specific and true. When the first profile of an entity shows nothing special, say so in its
MAP entry (value range, format) instead. Remove or correct a check that an observation contradicts.
When a block shows a profile of an entity's fields (ranges, formats, counts), copy what it shows into that entity's
MAP entry field by field: the agent profiles an entity only once, so what is not written down then is lost.""",
    "recover": """
After a change (entries marked STALE are quarantined: the agent may not answer from them):
- The block that follows a change contains the agent's re-inspection: the entities that exist now with their
  fields, and a profile of the values the quarantined entries talked about. Rebuild from it, completely, in this
  session: rewrite (map_set) EVERY entity the re-inspection shows under its current name, with what is renamed, new
  or gone and with the value ranges and formats the profile shows; delete (map_del) entries of entities that no
  longer exist, saying in the entry of the successor where the old one went.
- Then go through every STALE KNOWLEDGE entry and CHECK one by one and settle it against the profile: still true
  under the current names -> write it again with the current names and the values that show it (rewriting clears
  the mark); changed (another unit, scale, encoding, another field carries it now) -> write the new fact and say
  what it replaced; not shown by this block -> leave it STALE (the agent will re-check it) and never rewrite it
  from memory. A fact carried over unchecked after a change is the most expensive error you can make here.
- Do not keep answers, row counts or example values from before the change anywhere.""",
    "semantic": __import__("swm2.clb.semantic", fromlist=["LEARNER_NOTE"]).LEARNER_NOTE,
    "repair": __import__("swm2.clb.semantic", fromlist=["LEARNER_NOTE_REPAIR"]).LEARNER_NOTE_REPAIR,
    "open": """
OPEN QUESTIONS (open_add, open_del): when the material leaves something about the environment unsettled that a later
request may depend on (an untested alternative, a look-alike not yet compared, a thing predicted but not seen, a
part of the environment never inspected), record it with open_add: the question and the ONE cheap action or
observation that would settle it. The agent is asked to settle an open question when a request touches it. When a
block settles one, write the answer to KNOWLEDGE or the MAP and remove the question with open_del. At most {open_max}
are kept.""",
    "support": """
KNOWLEDGE entries show how graded results have used them: "confirmed Nx", "unconfirmed", or "DISPUTED" (a result
that relied on the entry was rejected). A DISPUTED entry must not stay as it is: work out from the block whether it
is wrong, incomplete or was only misapplied, and rewrite it (rewriting clears the mark), narrowing it to what the
observations support and saying what remains to be checked.""",
}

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


def distinct_part(request: str, prev: str) -> str:
    """The lines of ``request`` that ``prev`` does not contain (tasks repeat their instructions in every request)."""
    if not prev:
        return request
    old = {ln.strip() for ln in prev.splitlines()}
    return "\n".join(ln for ln in request.splitlines() if ln.strip() and ln.strip() not in old)


def episode_text(rec: dict[str, Any], prev_request: str = "", scale: float = 1.0) -> str:
    """One served request for the learner. ``prev_request`` (dedup switch): only the lines that request did not
    already contain are shown. ``scale`` < 1 shrinks the per-request allowances (large blocks)."""
    req = rec["request"]
    if prev_request:
        d = distinct_part(req, prev_request)
        if len(d) < 0.8 * len(req):
            req = "(same wording as the request before, except:)\n" + d
    head = f"[request t={rec['t']}]" + (f" (noted: {', '.join(rec['surprise'])})" if rec.get("surprise") else "")
    lines = [f"{head} REQUEST:\n{_cut_mid(req, int(REQUEST_CHARS * scale))}", "ACTIONS:"]
    if rec.get("gaps"):
        lines.insert(1, "THE AGENT REPORTED AS NOT COVERED BY ITS MEMORY: " + "; ".join(rec["gaps"])[:600])
    used = 0
    for i, s in enumerate([x for x in rec["steps"] if not x.get("system")], 1):
        obs = _cut(s.get("obs", ""), int(OBS_CHARS * scale))
        if used + len(obs) > EPISODE_CHARS * scale:
            obs = _cut(obs, 300)
        used += len(obs)
        held = "".join(f"\n   [the system HELD an earlier form of this action once: {h}]" for h in s.get("held", []))
        via = f"\n   [through {', '.join(f'{n} v{v}' for n, v in s['views'].items())}]" if s.get("views") else ""
        lines.append(f"({i}) {_cut_mid(json.dumps(s['action'], ensure_ascii=False), ACTION_CHARS)}{held}{via}\n -> {obs}")
    if len(rec["steps"]) == 0:
        lines.append("(none)")
    lines.append(f"FINAL FEEDBACK: {_cut(rec.get('feedback', ''), 1200)}")
    return "\n".join(lines)


def table_line(rec: dict[str, Any], prev_request: str = "") -> str:
    req = distinct_part(rec["request"], prev_request) if prev_request else rec["request"]
    return _cut(f"t={rec['t']} | {len(rec['steps'])} actions | {_one_line(rec.get('feedback', ''))[:110]} | "
                f"{_one_line(req)}", LINE_CHARS)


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
    arch = getattr(stores, "arch", set())
    if "trigger" in arch:
        why = [f"t={r['t']}: {', '.join(r['surprise'])}" for r in block if r.get("surprise")]
        lines += ["WHY THIS SESSION: " + ("; ".join(why) if why else "periodic pass (nothing unexpected was noted)"), ""]
    if "assemble" in arch:
        from .assembler import status_text
        lines += [status_text(stores), ""]
    if "present" in arch:
        from .assembler import presenter_status
        lines += [presenter_status(stores), ""]
    if "semantic" in arch:
        from .semantic import Layer
        lines += [Layer(stores).status_text(), ""]
    lines += [f"CURRENT MEMORY (exactly what the agent is shown; tokens used / budget: {_sizes(stores)}):",
              stores.render() or "(empty)", "",
              "EARLIER REQUESTS, oldest first (stream position | actions | feedback | request):"]
    dedup = "dedup" in arch
    lines += (st["episodes"][-(TABLE_DEDUP_LINES if dedup else TABLE_MAX_LINES):] or ["(none)"])
    if dedup:      # repeated wording is shown once; a large block shares one allowance
        scale = min(1.0, BLOCK_CHARS / (EPISODE_CHARS * max(1, len(block))))
        parts, prev = [], st.get("last_request", "")
        for r in block:
            parts.append(episode_text(r, prev, scale))
            prev = r["request"]
        if st.get("last_request") and parts:
            lines += ["", "(Requests repeat much of their wording; the full text of the latest earlier request, for "
                          "reference:)", _cut_mid(st["last_request"], REQUEST_CHARS)]
    else:
        parts = [episode_text(r) for r in block]
    lines += ["", "THIS BLOCK in full (action -> result):", "\n\n".join(parts)]
    return "\n".join(lines)


class MemoryTools:
    """The write side of one session."""

    def __init__(self, stores: Stores, t: int, *, max_writes: int, history: list[dict[str, Any]]) -> None:
        self.stores, self.t, self.max_writes, self.history, self.writes = stores, t, max_writes, history, 0
        self._sent_back: set[str] = set()

    def _against_record(self, kind: str, key: str, text: str) -> str:
        """Authority switch, at write time: a KNOWLEDGE entry or note that names three or more things whose recorded
        rate is far below what recurs is sent back ONCE with the counts ("" = write it). A second identical attempt is
        written: the entry may be describing them as doubtful, and the agent sees the counts beside it either way."""
        st = self.stores
        if "authority" not in getattr(st, "arch", set()):
            return ""
        rates, typical = st.rates(self.t)
        low = [k for k in st.mentions(text) if k in rates and st.is_low(*rates[k], typical)]
        tag = f"{kind}:{key}:{len(low)}"
        if len(low) < 3 or tag in self._sent_back:
            return ""
        self._sent_back.add(tag)
        return ("NOT written yet. This text names " + str(len(low)) + " things that the system's own record does not "
                "back as persistent: " + ", ".join(f"{k} (seen {rates[k][0]} of {rates[k][1]} requests)" for k in low[:10])
                + f"; the things that recur here are seen about once in {max(1, round(1 / typical))} requests. An entry "
                "must not tell the agent to keep, freeze or always report things regardless of that record: a list "
                "fixed now carries every one-off forward. Rewrite it so that it says how to weigh the counts, or "
                "leave those things out of it. If the text only describes them as doubtful, send it again unchanged "
                "-- the agent is shown the system's counts next to it in any case.")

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
        if kind == "knowledge":
            back = self._against_record(kind, str(a.get(key_arg)), text)
            if back:
                return ToolResult(False, back)
        entry = {"text": text, "t": self.t}     # a rewritten entry is current: no stale mark
        old = self.stores.state[kind].get(" ".join(str(a.get(key_arg) or "").split())[:80])
        if old and old.get("obs"):              # the accumulated observations belong to the entity, not to its text
            entry["obs"] = old["obs"]
        if old and old.get("ok") and old.get("last") != "bad":   # confirmations survive a rewrite, a dispute is cleared
            entry.update(ok=old["ok"], last="ok")
        ok, msg = self.stores.put(kind, a.get(key_arg), entry)
        if ok and kind == "knowledge" and {"semantic", "cover"} <= getattr(self.stores, "arch", set()):
            from .semantic import Layer
            u = Layer(self.stores).uncovered(text)
            if u:      # written; but a fact about a raw field acts only when it is a definition
                msg += (". NOTE: this entry states something about " + ", ".join(u[:5]) + ", and no canonical view "
                        "covers those fields. As text it will not reliably change what the agent does. If it is a "
                        "unit, format, encoding, 'missing' value, completeness or look-alike fact, propose it with "
                        "view_set in THIS session (all look-alike entities together)")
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
        back = self._against_record("notes", "note", text)
        if back:
            return ToolResult(False, back)
        return self._done("note_add", text[:40], True, self.stores.add_note(text, self.t), {"text": text})

    def observe(self, s: Any, a: dict[str, Any]) -> ToolResult:
        ok, msg = self.stores.observe(a.get("entity"), a.get("sightings") or "", self.t)
        if ok:
            self.history.append({"t": self.t, "op": "observe", "key": str(a.get("entity")), "entry": None})
        return ToolResult(ok, msg)

    def assembler_set(self, s: Any, a: dict[str, Any]) -> ToolResult:
        from .assembler import propose
        ok, msg = propose(self.stores, a.get("code") or "", a.get("note") or "", self.t)
        if ok:
            self.history.append({"t": self.t, "op": "assembler_set", "key": "assembler", "entry": None})
        return ToolResult(ok, msg)

    def presenter_set(self, s: Any, a: dict[str, Any]) -> ToolResult:
        from .assembler import propose_presenter
        ok, msg = propose_presenter(self.stores, a.get("code") or "", a.get("note") or "", self.t)
        if ok:
            self.history.append({"t": self.t, "op": "presenter_set", "key": "presenter", "entry": None})
        return ToolResult(ok, msg)

    def _sem(self, op: str, a: dict[str, Any]) -> ToolResult:
        from .semantic import Layer
        L = Layer(self.stores)
        if op in ("view_set", "trap_set") and self.writes >= self.max_writes:
            return ToolResult(False, f"write budget of {self.max_writes} for this session is used up; finish")
        ok, msg = {"view_set": lambda: L.propose_view(a, self.t), "view_del": lambda: L.delete_view(a.get("name"), self.t),
                   "trap_set": lambda: L.propose_trap(a, self.t), "trap_del": lambda: L.delete_trap(a.get("key"), self.t)}[op]()
        return self._done(op, str(a.get("name") or a.get("key")), ok, msg)

    def check_set(self, s: Any, a: dict[str, Any]) -> ToolResult:
        ents = [x.strip() for x in str(a.get("entities") or "").split(",") if x.strip()]
        known = [x for x in ents if x in self.stores.state["map"]]
        text = _one_line(a.get("text") or "")[:400]
        if not known or not text:
            return ToolResult(False, f"entities must be exact MAP names (have: {sorted(self.stores.state['map'])[:40]}) "
                                     "and text is required")
        entry = {"text": text, "t": self.t, "entities": known}
        ok, msg = self.stores.put("checks", a.get("key"), entry)
        return self._done("check_set", str(a.get("key")), ok, msg, entry)

    def check_del(self, s: Any, a: dict[str, Any]) -> ToolResult:
        return self._del("checks", "check_del", a.get("key"))

    def open_add(self, s: Any, a: dict[str, Any]) -> ToolResult:
        msg = self.stores.add_open(a.get("key"), a.get("text") or "", self.t)
        return self._done("open_add", str(a.get("key")), True, msg) if msg else ToolResult(False, "key and text are required")

    def open_del(self, s: Any, a: dict[str, Any]) -> ToolResult:
        return self._del("open", "open_del", a.get("key"))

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
                 self.skill_doc)]) + ([] if "open" not in getattr(self.stores, "arch", set()) else [
            spec("open_add", "Record an OPEN QUESTION about the environment (or replace the one with this key).",
                 {"key": "short topic name", "text": "the question and the one cheap check that would settle it"},
                 self.open_add),
            spec("open_del", "Remove an OPEN QUESTION (settled or no longer relevant).", {"key": "topic name"},
                 self.open_del)]) + ([] if "assemble" not in getattr(self.stores, "arch", set()) else [
            spec("assembler_set", "Install a new version of the ASSEMBLER program (validated in a sandbox first).",
                 {"code": "the complete Python 3 program (stdin JSON -> stdout JSON reply)",
                  "note": "one line: what changed and why"}, self.assembler_set)]) + (
            [] if "present" not in getattr(self.stores, "arch", set()) else [
            spec("presenter_set", "Install a new version of the PRESENTER program (its table is checked against the "
                                  "recorded evidence first).",
                 {"code": "the complete Python 3 program (stdin JSON -> stdout JSON table)",
                  "note": "one line: what changed and why"}, self.presenter_set)]) + (
            [] if "checks" not in getattr(self.stores, "arch", set()) else [
            spec("check_set", "Add or replace a CHECK keyed to MAP entities.",
                 {"key": "short name", "entities": "exact MAP names, comma separated",
                  "text": "the property (with observed values) and what an action must do about it"}, self.check_set),
            spec("check_del", "Remove a CHECK.", {"key": "name"}, self.check_del)]) + (
            [] if "semantic" not in getattr(self.stores, "arch", set()) else [
            ToolSpec("view_set", "Propose a version of a canonical VIEW; the system verifies it against the live "
                                 "environment before the agent sees it.",
                     {"type": "object", "properties": {
                         "name": {"type": "string", "description": "v_<what it is>"},
                         "base": {"type": "string", "description": "the raw entity it is one-row-per-row over, or \"\""},
                         "sql": {"type": "string", "description": "one SELECT (SQLite), no WHERE that drops rows of the base"},
                         "fields": {"type": "string", "description": "every exposed field, one per line: <field> = <meaning, unit, format> [replaces <raw field>, ...]"},
                         "checks": {"type": "string", "description": "one SELECT per line, each returning 1 when a stated property holds on the live data"},
                         "fixes": {"type": "string", "description": "optional: t=<t>: <value the feedback gave> for a REJECTED replayable result this version corrects"},
                         "note": {"type": "string", "description": "one line: what changed and on what evidence"}},
                      "required": ["name", "base", "sql", "fields", "checks"]}, lambda s, a: self._sem("view_set", a)),
            spec("view_del", "Delete a definition that has no verified version.", {"name": "the view"},
                 lambda s, a: self._sem("view_del", a)),
            spec("trap_set", "Propose a TRAP entry for entity.fields that no definition can remove; verified by its check.",
                 {"key": "short name", "entity": "exact raw entity", "fields": "raw field(s), comma separated",
                  "text": "the fact and what to do, one sentence", "check": "one SELECT returning 1 while the trap is real"},
                 lambda s, a: self._sem("trap_set", a)),
            spec("trap_del", "Delete a trap that is not verified.", {"key": "name"}, lambda s, a: self._sem("trap_del", a))]) + (
            [] if "evidence" not in getattr(self.stores, "arch", set()) else [
            spec("observe", "Record occurrences of one MAP entity seen in this block; the system keeps counts and "
                            "statistics. Does not count as a write.",
                 {"entity": "exact name of an existing MAP entry",
                  "sightings": 'one per occurrence, separated by ";": "t=<stream position of the request>: '
                               '<property>=<number>, <property>=<number>" (same property names every time)'},
                 self.observe)])


def _session(stores: Stores, llm: Any, instr: str, material: str, t: int, *, max_turns: int, max_tool_calls: int,
             max_tokens: int, max_writes: int, meta: dict[str, Any]) -> tuple[Any, list[dict[str, Any]], int, list[Any]]:
    st = stores.state
    before = copy.deepcopy({k: st[k] for k in (*KINDS, "sem") if k in st})
    rep, history, attempt, usages = None, [], 0, []
    roomy = True             # (was the "budget" switch; a bug fix, on for every system since round 2)
    if roomy:                # a reasoning learner needs room: its reasoning counts against the reply's token limit
        max_tokens = max(max_tokens, LEARNER_TOKENS)
    for attempt in (1, 2):   # a session that ends with a model error is retried once from the memory as it was
        st.update(copy.deepcopy(before))
        history = []
        book = MemoryTools(stores, t, max_writes=max_writes, history=history)
        session = LearnSession("L2B", material, book.tools(),
                               LearnBudget(max_turns=max_turns, max_tool_calls=max_tool_calls, max_tokens=max_tokens),
                               meta={**meta, "attempt": attempt})
        rep = AgentEngine(llm).learn(session, instr)
        usages.append(rep.usage.as_dict())
        if roomy and rep.stopped != "error" and not rep.tool_calls and not str(rep.final).strip():
            max_tokens *= 2  # the reply was empty (all of the limit went into reasoning): once more, with more room
            continue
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
    arch = getattr(stores, "arch", set())
    instr += "".join("\n" + ARCH_NOTES[k].format(open_max=OPEN_MAX) for k in ("trigger", "evidence", "assemble", "present", "guard", "authority", "standing", "checks", "recover", "semantic", "repair", "open", "support")
                     if k in arch)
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
               "attempts": attempt, "rebuilding": rebuilding, "n_requests": len(block),
               "why": [x for r in block for x in r.get("surprise", [])],
               "refused": [_cut(str(e.get("result")), 160) for e in tools if not e.get("ok")],
               "errors": [_cut(str(e.get("error")), 200) for e in rep.log if e.get("kind") == "error"][:3],
               "final": rep.final[:600], "material_chars": len(material),
               "material_sha": hashlib.sha256(material.encode()).hexdigest()[:16], "usage_attempts": usages,
               "compaction": {k: v for k, v in comp.items() if k != "usage_attempts"} if comp["over_before"] else None,
               **{f"{k}_after": v for k, v in stores.counts().items()}}
    if "dedup" in arch:
        prev = st.get("last_request", "")
        for r in block:
            st["episodes"].append(table_line(r, prev))
            prev = r["request"]
        st["last_request"] = block[-1]["request"]
    else:
        st["episodes"] += [table_line(r) for r in block]
    st["pending"] = []
    st["n_blocks"] = n
    st["t"] = t
    stores.save()
    d = Path(stores.root) / "blocks"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"b{n:03d}.json").write_text(json.dumps(
        {"summary": summary, "instructions": instr, "material": material, "log": rep.log, "history": history,
         "memory_before": before, "memory_after": {k: st[k] for k in KINDS},
         **({"sem_after": copy.deepcopy(st["sem"])} if "semantic" in arch else {})},
        ensure_ascii=False, default=str, indent=1))
    return summary


__all__ = ["COMPACT", "INSTRUCTIONS", "MemoryTools", "build_material", "compact", "episode_text", "run_block",
           "table_line"]
