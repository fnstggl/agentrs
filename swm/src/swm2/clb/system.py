"""SWM as a Continual Learning Bench system (github.com/pgasawa/continual-learning-bench, ``src/interface.py``).

``make_system_class(Base, Response, UsageEvent)`` returns a ``ContinualLearningSystem`` subclass (the benchmark's
classes are passed in, so this module imports nothing of the benchmark and can be tested without it).

What persists across task instances is ONLY the stores (``swm2.clb.stores``: map, knowledge, verified actions):
  * ``respond(query)``: the executor (our ``LLMClient``) sees a generic system prompt, the rendered stores, and the
    conversation of the CURRENT instance only (request, its own actions, their results). Earlier instances are not in
    the context. The reply is one JSON object validated against ``query.response_schema``.
  * ``observe(observation, next_query)``: the result is appended to the instance's conversation; when the instance
    is complete, the episode (request, actions with results, final feedback -- what the agent saw, nothing else)
    is queued and, every ``block`` instances, the block reasoning learner (``swm2.clb.learner``) rewrites the stores.
    No session runs after the last instance of a run (``next_query is None``): nothing would be served from it.
  * ``reset()``: the stores are wiped (a new empty store directory; the old one stays on disk as a record).

The benchmark's stateless baseline (a fresh system / a reset per instance) is therefore the same executor with an
empty memory and no learner call.

Generic by construction: the adapter knows the interface (prompt, response schema, observation text, instance
boundaries). It never reads ``query.metadata`` (which for some tasks carries environment handles), and its prompts
name no task, schema or answer.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from .learner import run_block
from . import archive as arc
from . import codeskills as cs
from . import repair as rep
from . import semantic as sem
from .stores import KINDS, Stores, looks_like_error, structural_error, verdict

SYSTEM = """You are an agent that serves a long stream of requests in ONE persistent environment: the same systems,
data and conventions underlie every request. A request is handled as a sequence of structured actions; after each
action you are shown its result.

Reply with ONE JSON object and nothing else:
{reply_shape}
"plan" comes first: one or two sentences on what you already know and what this action is for. "uses" lists the
MEMORY entries this action relies on, as "map:<entry>", "knowledge:<entry>", "piece:<name>" or "code:<path>" ([]
when none).

Rules:
- Every exploratory action has a cost, and a wrong final result costs the most. Take the fewest actions that still
  make you sure of the final result. Prefer one action that reveals a lot (the whole structure at once, a compound
  lookup) to several narrow ones, and when you have what you need, finish.
- MEMORY (below, when there is one) is what was learned from earlier requests in this environment. Use it instead
  of re-discovering: do not inspect again what it already describes, and write your action with the VERIFIED PIECES
  wherever one fits, exactly as written (they are known to work here; your own variant may not). RECENT NOTES are
  about single requests: hints on what went wrong before, not facts.
{code_rules}{arch_rules}- An entry marked STALE describes the environment as it was before an observed change. Do not rely on it: one
  action that re-inspects the current structure comes first, then proceed from what that shows.
  If the request says the environment may have changed, or a result contradicts the memory, trust what you observe
  now and re-check only what your next action depends on. Where the memory is silent, or says "unverified" or
  "check", about a format, unit or encoding that your result depends on, check it first: one more action costs far
  less than a wrong final result.
- Give a final result in exactly the form the request asks for (a bare value when a value is asked)."""

CODE_RULES = """- Where you can run code and a result consists of many values derived from data, compute it with code in a file
  that prints the result in the form required, and copy the printed values; do not work many values out by hand.
- CODE SKILLS (in MEMORY, when present) are files you wrote in the persistent workspace in earlier requests; they
  ran and preceded a good outcome, and they are still there. A skill is CALLED, not edited: run it with this
  request's values as arguments, or write the values that changed to the data file it reads and then run it. Edit
  a skill's code only to fix or extend what it does -- in place (same path), never as a versioned copy -- and when
  a skill still has request-specific values typed into its code, the first edit is to turn them into arguments or
  a data file. Repair a FLAGGED skill before relying on it. When you write code that later requests will need
  again, make it a function of its inputs from the start: everything that changes from request to request (dates,
  names, the newest data, parameters you re-estimate) is read from arguments or from a data file, and none of it
  is typed into the code; give it a header comment saying what it does, its arguments, the files it reads, its
  output and how to call it; and run it from that file, so that it can become a skill.
"""

# Executor rules added by architecture switches (``arch``); generic.
ARCH_RULES = {
    "support": """- KNOWLEDGE entries show how graded results have used them. "confirmed Nx": N results that relied on the entry
  were confirmed -- use it directly and do not re-check it. "unconfirmed": written from what was observed, but no
  confirmed result has relied on it yet. "DISPUTED": a result that relied on it was rejected. When your final
  result depends on an unconfirmed or DISPUTED entry, or on a reading of the request that the memory does not
  settle (which of two look-alike fields, which unit, which definition of a term), check exactly that point with
  ONE cheap action before the final result. Do not spend actions on what confirmed entries already say.
""",
    "open": """- OPEN QUESTIONS (in MEMORY, when present) are things not yet known about this environment. If this request
  touches one and ONE cheap extra action would settle it, take that action (at most one such action per request)
  and report what you found in "gaps". Never spend more than that on them.
""",
    "evidence": """- A MAP entry may carry EVIDENCE: in how many requests the thing was seen, and the median, mean and range of its
  measured properties over all occurrences. What was seen repeatedly is there even when the current request does
  not show it. For such a thing use the typical value from the statistics, not the single noisy reading of the
  current request, and state each thing once. Weigh a candidate seen once, or a PREDICTED thing not yet seen, by
  how well the stated regularity supports it.
""",
    "standing": """- If KNOWLEDGE holds a "standing result" for this kind of request, start from it: it is the result worked out from
  everything observed so far. Copy it, fill in only the parts it says depend on the current request, and do not
  replace its values by the current request's single readings. For what the current request shows beyond
  it, follow what the standing result says about such occurrences (when it says nothing: include them).
""",
    "assemble": """- When the request comes with an ASSEMBLED RESULT, that is the result your assembler skill computed from all the
  evidence accumulated so far and from this request. It is your default reply: answer {"plan": "<short>",
  "assembled": "accept"} and it is submitted exactly as shown. Deviate (give the complete reply yourself, with the
  reason in "plan") only when THIS request shows something concrete that the assembled result gets wrong; a single
  new reading is not such a reason.
""",
    "checks": """- CHECKS (in MEMORY, and repeated with the result of an action that touches their entities) are properties every
  action on those entities must respect. When a check applies to an action you took and the action did not respect
  it, correct the action before giving a final result.
""",
}
ARCH_RULES["present"] = """- When the request comes with an EVIDENCE TABLE, decide from it: for each thing, how often it was seen out of the
  requests in which it could have appeared, how recently, and its typical values. The table leaves nothing out and
  makes no decision; what belongs in the result is your judgement of those rates, weighing both kinds of error the
  request cares about. Use the table's typical values, not single readings.
"""
ARCH_RULES["guard"] = """- The EVIDENCE counts are kept by the system from the record; KNOWLEDGE entries are written prose. Where the two
  disagree about whether a thing is persistent -- a KNOWLEDGE entry lists it or says to keep it, and its EVIDENCE
  says it is far below what recurs here -- the counts decide.
"""
ARCH_RULES["authority"] = """- A KNOWLEDGE entry or note may end with a [system record: ...]: the counts the system itself keeps for the things
  that entry mentions (seen k of n requests; LOW = far below what recurs here). The entry is written prose, the
  record is counted. Where they disagree about whether a thing is persistent, the record decides: do not keep or
  report a thing marked LOW because an entry lists it.
"""
ARCH_RULES["recover"] = """- After an observed change, entries marked STALE are QUARANTINED: they describe the environment as it was and
  are kept only to tell you what has to be looked at again. Never give a final result that rests on a STALE entry
  -- not on its names, not on its units, formats or encodings, not on its counts. If the request needs something a
  STALE entry talks about, look at exactly that in the current environment first.
"""
ARCH_RULES["semantic"] = sem.EXECUTOR_RULE
ARCH_RULES["archive"] = arc.EXECUTOR_RULE
ASM_RAN = ("The system ran your assembler skill (version {v}) as the first action of this request; its result is "
           "above. Its output is your default final result: finish the request in the way this environment requires, "
           "and when you are asked for the final result reply {{\"plan\": \"<short>\", \"assembled\": \"accept\"}} -- it "
           "is then submitted exactly as printed. Take further actions or deviate (with the reason in \"plan\") only "
           "if this request shows something concrete that the output gets wrong.")
ASM_FAILED = ("The system ran your assembler skill (version {v}) as the first action of this request and it did not "
              "produce a usable result (above); it has been withdrawn. Handle this request yourself.")
RECOVER = ("RECOVERY -- the environment changed (see MEMORY). Before any final result, in this order: (1) ONE action "
           "that lists every entity that exists now with all its fields; (2) ONE action that profiles the current "
           "values of the fields the quarantined entries talk about{fields} -- smallest, largest and typical values, "
           "formats and encodings, look-alikes side by side -- under whatever names those entities and fields have "
           "now. Only then work on the request. Do not answer from a STALE entry.")
FIRST_USE = ("Before this final result goes out: this request used {what}, which no earlier request has used{since}. "
             "MEMORY holds no profile of their values, so nothing says in which unit, scale, format or encoding they "
             "are stored, or whether they contain duplicates, missing or corrupt values -- and look-alike entities "
             "often differ in exactly that. If the result depends on any of it, take ONE action that profiles the "
             "value fields of these entities -- all of them, not only the ones this request needs, so that no later "
             "request has to do it again -- (smallest, largest and typical values, the distinct formats, distinct "
             "against total counts; look-alikes side by side in the same action) and then give the final result. If "
             "the results already shown in this request settle it, send the same final result again.")
GAPS_FIELD = ('"gaps" lists, in a few words each, what THIS request has shown so far (in the request or in the results '
              'of your actions) that MEMORY does not contain or gets wrong and that LATER requests would need, or '
              'that settles an open question ([] when MEMORY already covered it; values that matter only for this '
              'request do not count).')

REVIEW = """Before this final result is submitted: a wrong final result costs far more than one more action. Go through what
the result depends on: which entity and field is the right one among look-alikes; the unit, scale, format or encoding
of every value that was compared, filtered or computed with; duplicates, missing or corrupt values; the exact
definition of what the request asks for; the form of the result. An assumption is SAFE when a MEMORY entry states it
for exactly this entity (and the entry is not marked unverified, unconfirmed, DISPUTED or STALE) or when a result
shown in this request demonstrates it. A value copied from a result is not thereby safe: the action that produced it
may rest on an unsafe assumption. Do not check for the sake of checking: a check is worth its cost only when you can
name a concrete alternative reading (another unit, another field, another definition, uncleaned values) that would
CHANGE the result and that nothing seen so far rules out.
Reply with ONE JSON object and nothing else, in the same form as before:
- if every assumption is safe: the same final action again, with "plan": "submit";
- otherwise: "plan" naming the one assumption most likely to be wrong, and ONE action that tests exactly it as
  cheaply as possible (for look-alikes: put them side by side in one action -- typical, smallest and largest values,
  formats, distinct against total counts). Not a final result."""

RETRY = ("Your reply was not carried out ({why}). Reply with ONE JSON object with the fields described in the "
         "system message and nothing else.")
_counter = itertools.count()


def reply_shape(schema: type, gaps: bool = False) -> tuple[str, list[str]]:
    js = schema.model_json_schema()
    props = js.get("properties", {})
    fields = list(props)
    lines = ['{"plan": "<text>", "uses": [<entries>], ' + ('"gaps": [<text>], ' if gaps else "") + ", ".join(f'"{f}": <{props[f].get("type", "value")}>' for f in fields) + "}"]
    for f in fields:
        d = props[f].get("description", "")
        if props[f].get("type") not in ("string", "integer", "number", "boolean"):   # a structured field: its schema
            d += " JSON schema: " + json.dumps({**{k: v for k, v in props[f].items() if k != "description"},
                                                "$defs": js.get("$defs", {})}, ensure_ascii=False)[:6000]
        lines.append(f'  "{f}": {d}')
    if gaps:
        lines.append(GAPS_FIELD)
    return "\n".join(lines), fields


def continuation(prev: str, new: str) -> str:
    """The lines of ``new`` that differ from ``prev`` (tasks repeat the whole request at every step)."""
    if not prev or new == prev:
        return ""
    old = set(prev.splitlines())
    diff = [ln for ln in new.splitlines() if ln.strip() and ln not in old]
    return "\n".join(diff) if len(diff) <= 12 else new


def reuse_of(steps: list[dict[str, Any]], start: dict[str, Any]) -> dict[str, Any]:
    """What an instance's actions took from the memory it STARTED with, counted from the actions themselves: the
    verified pieces contained in an executed action (``Stores.applied``: the test that admitted the piece), per
    action, and the map entities named."""
    per_action, ents = [], set()
    for s in steps:
        if s.get("skipped") or s.get("system"):
            continue
        per_action.append(Stores.applied(s["action"], start["skills"]))
        text = " ".join(str(v) for v in s["action"].values())
        ents |= {k for k in start["map"] if re.search(r"(?<![A-Za-z0-9_])" + re.escape(k) + r"(?![A-Za-z0-9_])", text)}
    return {"skills_applied": sorted({k for a in per_action for k in a}),
            "skill_applications": sum(len(a) for a in per_action),
            "actions_with_a_piece": sum(1 for a in per_action if a), "map_entities_named": sorted(ents)}


# a sentence of a request that says the environment is no longer what it was (generic wording, any domain)
_THING = r"(schema|environment|database|system|structure|data|contents?|api|interface|configuration|layout)"
_AUX = r"(?:has|have|had|was|were|is|are|been|may have|might have|could have)"
_MOVED = r"(?:changed|migrated|updated|modified|altered|restructured|replaced)"
CHANGE_RE = re.compile(
    rf"[^.\n]*\b{_THING}\b[^.\n]{{0,80}}\b{_AUX}\s+(?:\w+\s+){{0,2}}{_MOVED}\b[^.\n]*"
    rf"|[^.\n]*\b(?:change|changes|migration|update)\s+(?:to|in|of)\s+(?:the\s+|your\s+)?(?:\w+\s+){{0,2}}{_THING}\b[^.\n]*",
    re.I)
INSPECT_FIRST = ("The environment was observed to change (see MEMORY). Before a final result, your first action in "
                 "this request must re-inspect the CURRENT structure of the whole environment in one action (every "
                 "entity with its fields), so that the memory can be rebuilt from it.")


def change_notice(request: str, earlier: list[str]) -> str:
    """A sentence of ``request`` announcing a change that no earlier request contained ("" when there is none)."""
    old = re.sub(r"\d+", "#", " ".join("\n".join(earlier).split()))   # the same sentence with another number is not new
    for m in CHANGE_RE.finditer(request):
        sent = " ".join(m.group(0).split())
        if sent and "?" not in sent and re.sub(r"\d+", "#", sent) not in old:   # a question is not a notice
            return sent
    return ""


def parse_only(spec: str) -> set[int] | None:
    """"1-10,21-30" -> the 1-based stream positions to serve (None = all)."""
    if not str(spec or "").strip():
        return None
    out: set[int] = set()
    for part in str(spec).split(","):
        a, _, b = part.strip().partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


_TRANSIENT = re.compile(r"Error code: (5\d\d|429|408)|overloaded|Internal server error|timed? ?out|Connection|"
                        r"HTTP (5\d\d|429|408)|IncompleteRead|RemoteDisconnected|reset by peer|EOF occurred", re.I)


class Retrying:
    """The model client with patience: a call that fails with a transient provider error (5xx, 429, overload,
    timeout, connection) after the client's own retries is repeated up to ``tries`` more times, 10 s, 20 s, 40 s ...
    apart. A safeguard refusal (a classifier declining the request; stochastic false positives occur, and
    claude-haiku-5-5 has no server-side fallback) is repeated up to ``refusal_tries`` times without waiting.
    Anything else (a spend cap, a bad request) is raised at once. One 500 must not end a 40-instance run."""

    def __init__(self, llm: Any, tries: int = 5, base_s: float = 10.0) -> None:
        self._llm, self._tries, self._base = llm, tries, base_s
        self.retries = 0
        self.refusals = 0
        self.refusal_tries = 3

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)

    def chat(self, *a: Any, **kw: Any) -> Any:
        refused = 0
        for k in range(self._tries + self.refusal_tries + 1):
            try:
                return self._llm.chat(*a, **kw)
            except Exception as e:  # noqa: BLE001
                if "model refused the request" in str(e) and refused < self.refusal_tries:
                    refused += 1
                    self.refusals += 1
                    continue
                if k >= self._tries or not _TRANSIENT.search(str(e)) or type(e).__name__ == "BudgetExceeded":
                    raise
                self.retries += 1
                time.sleep(self._base * 2 ** k)


def make_system_class(Base: type, Response: type, UsageEvent: type, *, plain: bool = False,
                      baseline: bool = True) -> type:
    class SWMCLSystem(Base):  # type: ignore[misc, valid-type]
        parallel_safe = False   # one process: the stores of an instance are a directory, and the VM is small
        # the plain system has no state: one pass is its stateless result; ``baseline=False`` registers the full
        # system without the runner's baseline pass (for a run whose stateless numbers already exist)
        supports_baseline = baseline and not plain

        def __init__(self, model: str = "claude-haiku-5-5", root: str = "", run_id: str = "p3x_clb_adhoc",
                     cap_usd: float = 0.5, block: int = 1, thinking: str = "default", effort: str = "",
                     only: str = "", code_skills: str = "on", learner_thinking: str = "", learner_model: str = "",
                     learner_cap_usd: float = 0.0, arch: str = "",
                     max_interval: int = 8, max_reviews: int = 1, map_budget: int = 3000, knowledge_budget: int = 1500,
                     skills_budget: int = 1500, max_tokens: int = 4096,
                     name: str = "plain_cl" if plain else "swm_cl") -> None:
            self._name = name
            self.block, self.learn_on, self.max_tokens = int(block), not plain, int(max_tokens)
            # code skills (registry of files that ran and preceded a good outcome, and the rules about them): "off"
            # leaves the stores (map, knowledge, notes, pieces) and everything else as they are
            self.code_on = self.learn_on and str(code_skills).lower() not in ("off", "false", "0", "no")
            # architecture switches (comma separated; "" = the round-6 system): trigger (learn on surprise + sparse
            # periodic pass), dedup (repeated request wording shown once to the learner), support (graded-use
            # counts on knowledge entries + when-to-verify rule), open (open questions), evidence (accumulating
            # evidence per recurring thing, hypotheses and predictions), assemble (the learner's sandboxed program
            # computes the default reply from the evidence), checks (learner-written properties keyed to entities,
            # shown with the result of an action that touches them), profile (a final result that rests on an
            # entity no request has used before is sent back once for a value profile), standing (the learner keeps the complete
            # current result for a recurring kind of request; the executor starts from it), review (a second look,
            # with reasoning, at a proposed final result)
            self.arch = {x.strip() for x in str(arch or "").replace("+", ",").split(",") if x.strip()} if self.learn_on else set()
            self.max_interval = max(1, int(max_interval))
            self.max_reviews = max(1, int(max_reviews))   # "review" switch: second looks at a proposed final result, per request
            self._step_template: dict[str, Any] = {}
            self.sem_on = "semantic" in self.arch     # learned semantic layer + holds (swm2.clb.semantic)
            self.iface = sem.SqlInterface()
            # round 8 (need ``semantic``): repair = the system searches, by batched probes, for the reading that
            # reproduces the value a rejection stated; sysprofile = one batched profile probe per newly touched entity
            self.rep_on = self.sem_on and "repair" in self.arch
            self.prof_on = self.sem_on and "sysprofile" in self.arch
            # round 9: verified solution archive (swm2.clb.archive): graded requests as tests, verified queries as
            # worked examples, the final result read off a one-cell query by the system ("nohold": no hold for it)
            self.arc_on = "archive" in self.arch
            self._arc_reqs: list[str] = []
            self.only = parse_only(only)   # serve only these stream positions; the rest get the last final action
            self._seen = 0                 # again, without a model call (they are not part of any result)
            self._last_final: Any = None
            self._fin: dict[str, set[str]] = {}     # field -> values seen in the action that completed an instance
            self._nonfin: dict[str, set[str]] = {}  # field -> values seen in actions that did not
            self._requests: list[str] = []
            if str(model).startswith("claude-"):
                from swm2.llm_anthropic import AnthropicChat
                self.llm: Any = AnthropicChat(model, run_id=run_id, run_cap_usd=float(cap_usd), effort=effort or None,
                                               cache_last=True)
                self.llm._fallbacks = False   # no server-side model fallback on a refusal: a refused request is
                #                               repeated as it is (Retrying) and otherwise ends the run
            else:
                from swm.llm import LLMClient
                think = {"default": None, "on": True, "off": False}[str(thinking)]
                self.llm = LLMClient(model, run_id=run_id, run_cap_usd=float(cap_usd), thinking=think,
                                     effort=effort or None)
            # the learner may think where the executor does not (OpenAI-compatible providers only): its own client,
            # same model, same run id and cap
            self.learner_llm: Any = None
            if learner_thinking and not str(model).startswith("claude-"):
                from swm.llm import LLMClient as _LC
                self.learner_llm = Retrying(_LC(model, run_id=run_id, run_cap_usd=float(cap_usd),
                                                thinking={"on": True, "off": False}[str(learner_thinking)]))
            # a different (stronger) model for the learner's sessions only: its own client, its own cap
            self.learner_model_id = ""
            if learner_model and not plain:
                if str(learner_model).startswith("claude-"):
                    from swm2.llm_anthropic import AnthropicChat as _AC
                    self.learner_llm = Retrying(_AC(learner_model, run_id=run_id + "_learner",
                                                    run_cap_usd=float(learner_cap_usd or cap_usd), cache_last=True))
                else:
                    from swm.llm import LLMClient as _LC2
                    self.learner_llm = Retrying(_LC2(learner_model, run_id=run_id + "_learner",
                                                     run_cap_usd=float(learner_cap_usd or cap_usd), thinking=True))
                self.learner_model_id = f"{self.learner_llm.provider}/{self.learner_llm.model}"
            self.llm = Retrying(self.llm)
            self.model_id = f"{self.llm.provider}/{self.llm.model}"
            self.base = Path(root or os.path.join(os.path.expanduser("~"), "swm", "runs", "clb", run_id))
            self.budgets = {"map": map_budget, "knowledge": knowledge_budget, "skills": skills_budget}
            self.stores: Stores = None  # type: ignore[assignment]
            self.learn_log: list[dict[str, Any]] = []
            self._new_stores()
            self._clear_instance()

        # ------------------------------------------------------------------ state
        def _new_stores(self) -> None:
            d = self.base / f"stores_{time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}_{next(_counter):04d}"
            self.stores = Stores(d, self.budgets)
            self.stores.arch = set(self.arch)
            self.learn_log = []
            self.instance_log: list[dict[str, Any]] = []

        def _clear_instance(self) -> None:
            self._iid: Any = None
            self._messages: list[dict[str, Any]] = []
            self._steps: list[dict[str, Any]] = []
            self._request = ""
            self._last_prompt = ""
            self._pending_obs: str | None = None
            self._skip = False
            self._cited: list[str] = []
            self._start: dict[str, Any] = {k: {} for k in KINDS}
            self._start_counts: dict[str, Any] = {}
            self._events: list[str] = []
            self._must_inspect = False
            self._code: Any = None
            self._gaps: list[str] = []
            self._reviews = 0
            self._assembled: Any = None
            self._asm_running: Any = None
            self._sys_action: Any = None
            self._recover_pushes = 0
            self._gated = False
            self._checks_shown: set[str] = set()
            self._held: set[str] = set()
            self._hold_open: Any = None
            self._probe_state: Any = None
            self._sem_rebuild = False
            self._sem_notes: list[str] = []
            self._rep_n = 0
            self._arc_kinds: list[str] = []
            self._arc_first = False
            self._arc_row: dict[str, Any] = {}
            self._inst_usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}

        def reset(self) -> None:
            self._new_stores()
            self._clear_instance()

        @property
        def name(self) -> str:
            return self._name

        # ------------------------------------------------------------------ usage
        def _usage(self, u: Any, call_type: str) -> None:
            self.record_usage_event(UsageEvent(
                call_type=call_type, model=self.model_id, provider=self.llm.provider,
                input_tokens=u.prompt_tokens, output_tokens=u.completion_tokens,
                total_tokens=u.prompt_tokens + u.completion_tokens, reasoning_tokens=u.reasoning_tokens,
                cached_input_tokens=u.cached_tokens, cost_usd=u.cost_usd, pricing_source="swm ledger price table",
                metadata={"calls": u.calls}))

        # ------------------------------------------------------------------ semantic layer: probes
        def _system_text(self, shape: str) -> str:
            memory = self.stores.render()
            self._memory_tokens = len(memory) // 4
            return SYSTEM.format(reply_shape=shape, code_rules=CODE_RULES if self.code_on else "",
                                 arch_rules="".join(ARCH_RULES[k] for k in ("support", "open", "evidence", "standing", "assemble", "present", "guard", "authority", "checks", "recover", "semantic", "archive")
                                                    if k in self.arch)
                                 + (sem.EXECUTOR_RULE_REPAIR if self.rep_on or self.prof_on else "")) + ("\n\n" + memory if memory else "") + (
                "\n\n" + INSPECT_FIRST if self._must_inspect else "")

        def _t_now(self) -> int:
            return len(self.stores.state["episodes"]) + len(self.stores.state["pending"]) + 1

        def _sem_plan(self) -> None:
            """Queue the verification of what the learner proposed / of everything after an observed change."""
            L = sem.Layer(self.stores, self.iface)
            tgs = L.targets()
            if not tgs:
                return
            if not self._step_template or self.iface.action_text(self._step_template) is None:
                return                                   # no action of this interface has worked yet: nothing to model a probe on
            def urgent(g: tuple[str, str, int]) -> bool:   # a verified entry awaiting re-verification
                return (g[0] == "trap" and L.s["traps"][g[1]]["status"] == "verified") or (
                    g[0] == "view" and L.s["defs"][g[1]].get("active") == g[2])

            def age(g: tuple[str, str, int]) -> int:
                return self._t_now() - int((L.s["traps"][g[1]] if g[0] == "trap" else L.version(g[1], g[2]))["t"])
            # a probe costs the request an action: lone proposals wait one request so that proposals share a probe
            if not any(urgent(g) for g in tgs) and len(tgs) < 3 and max(age(g) for g in tgs) < 2 and not self._probe_state:
                return
            done = self._probe_state["n"] if self._probe_state else 0
            # after a change the active entries come first: nothing unverified should serve the request
            tgs.sort(key=lambda g: 0 if (g[0] == "trap" and L.s["traps"][g[1]]["status"] == "verified")
                     or (g[0] == "view" and L.s["defs"][g[1]].get("active") == g[2]) else 1)
            self._probe_state = {"mode": "batch", "todo": tgs, "n": done, "replays": True}

        def _sem_next_probe(self, query: Any) -> Any:
            ps = self._probe_state
            if not ps or not ps["todo"] or ps["n"] >= sem.MAX_PROBES:
                return None
            L = sem.Layer(self.stores, self.iface)
            tgs = ps["todo"] if ps["mode"] == "batch" else ps["todo"][:1]
            text, ids = L.probe_for(tgs, replays=ps["replays"])
            field = self.iface.action_text(self._step_template)[0]
            try:
                act = query.response_schema.model_validate({**self._step_template, field: text})
            except Exception:  # noqa: BLE001 -- this request's replies have another form: no probe now
                return None
            ps["cur"], ps["n"] = (tgs, ids), ps["n"] + 1
            L.s["probes"] += 1
            self._events.append(f"probe:{ps['mode']}:{len(tgs)}")
            self._steps.append({"action": act.model_dump(), "plan": "system: probe", "obs": "", "system": True, "probe": True})
            self._last_action = act
            return Response(action=act, metadata={"system_type": self._name, "probe": True})

        def _rep_next_probe(self, query: Any) -> Any:
            """The next probe of the system's own search / profile (at most two per request; none when the request
            has already used half of what a request may spend, or before any action of this interface has worked)."""
            if not (self.rep_on or self.prof_on) or self._rep_n >= 2 or len(self._steps) >= 8:
                return None
            if not self._step_template or self.iface.action_text(self._step_template) is None:
                return None
            R = rep.Repair(self.stores, self.iface)
            own = [s for s in self._steps if not s.get("system")]
            touched: set[str] = set()
            for s in own:
                at = self.iface.action_text(s["action"])
                if at and not looks_like_error(s.get("obs", "")):
                    touched |= self.iface.reads(at[1])
            tok = R.next_probe(self._t_now(), touched, not own)
            if tok is None:
                return None
            field = self.iface.action_text(self._step_template)[0]
            try:
                act = query.response_schema.model_validate({**self._step_template, field: tok.pop("sql")})
            except Exception:  # noqa: BLE001 -- this request's replies have another form: no probe now
                return None
            self._rep_n += 1
            self._events.append(f"rprobe:{tok['kind']}")
            self._steps.append({"action": act.model_dump(), "plan": "system: probe", "obs": "", "system": True, "probe": True, "rprobe": tok})
            self._last_action = act
            return Response(action=act, metadata={"system_type": self._name, "probe": True})

        # ------------------------------------------------------------------ archive (round 9)
        def _arc_question(self, request: str) -> str:
            lines = [ln for ln in str(request).splitlines() if not (CHANGE_RE.search(ln) and "?" not in ln)]
            return arc.question_of("\n".join(lines), self._arc_reqs)

        def _arc_next_probe(self, query: Any) -> Any:
            """The archive's next probe of this request, before the executor's first call (at most four per request:
            the structure after a change, re-runs of verified queries, one batch of the solver's candidates)."""
            if any(not s.get("system") for s in self._steps) or len(self._arc_kinds) >= 4:
                return None
            if not self._step_template or self.iface.action_text(self._step_template) is None:
                return None
            tok = arc.Archive(self.stores).next_probe(self._arc_kinds)
            if tok is None:
                return None
            field = self.iface.action_text(self._step_template)[0]
            try:
                act = query.response_schema.model_validate({**self._step_template, field: tok["sql"]})
            except Exception:  # noqa: BLE001 -- this request's replies have another form: no probe now
                return None
            self._arc_kinds.append(tok["kind"])
            self._events.append(f"aprobe:{tok['kind']}:{len(tok.get('items', [])) or 1}")
            self._steps.append({"action": act.model_dump(), "plan": "system: probe", "obs": "", "system": True, "probe": True,
                                "aprobe": {k: v for k, v in tok.items() if k != "sql"}})
            self._last_action = act
            return Response(action=act, metadata={"system_type": self._name, "probe": True})

        def _arc_final(self, action: Any, query: Any) -> Any:
            """A proposed final result against the executor's last query of this request: the action with the cell
            (when the last result is one cell that agrees with it), a hold text (once), or None (as proposed)."""
            ad = action.model_dump()
            at_t = self.iface.action_text(self._step_template) if self._step_template else None
            own = [s for s in self._steps if not s.get("system") and not s.get("skipped")]
            last = next((s for s in reversed(own) if self.iface.action_text(s["action"]) and not looks_like_error(s.get("obs", ""))), None)
            row = self._arc_row
            if at_t is None or at_t[0] not in ad or last is None:
                row["final"] = "no_query"
                return None
            ans = str(ad[at_t[0]])
            rows, cols, cells = arc.cells_of(last.get("obs", ""))
            cell = arc.scalar_of(last.get("obs", ""))
            if cell is not None:
                if arc.same(cell, ans):                  # the cell itself (machine-formatted) is submitted
                    row["final"] = "cell"
                    try:
                        return query.response_schema.model_validate({**ad, at_t[0]: cell})
                    except Exception:  # noqa: BLE001
                        return None
                if arc.agrees(cell, ans):                # the cell, rounded by the executor as the request asks
                    row["final"] = "cell_rounded"
                    return None
                if "scalar_diff" not in self._held:
                    self._held.add("scalar_diff")
                    self._events.append("scalar:diff_hold")
                    row["diff_hold"] = True
                    return arc.DIFF_HOLD.format(cell=cell, ans=ans)
                row["final"] = "own_after_diff"
                return None
            if len(cells) > arc.HOLD_CELLS and "scalar" not in self._held and "nohold" not in self.arch:
                self._held.add("scalar")
                self._events.append("scalar:hold")
                row["hold"] = True
                return arc.SCALAR_HOLD.format(shape=f"{rows} row(s) x {cols} column(s)")
            row["final"] = "larger_result" if cells else "no_result"
            return None

        def _sem_probe_result(self, content: str) -> None:
            ps = self._probe_state
            tgs, ids = ps.pop("cur")
            L = sem.Layer(self.stores, self.iface)
            vals, err = self.iface.read_probe(content, ids)
            t = self._t_now()
            self._sem_rebuild = True
            if err and len(tgs) > 1:
                m = re.search(r"no such (?:table|column):\s*([\w.]+)", err)
                ident = m.group(1).split(".")[-1].lower() if m else ""

                def text_of(g: tuple[str, str, int]) -> str:
                    if g[0] == "trap":
                        return L.s["traps"][g[1]]["check"]
                    x = L.version(g[1], g[2])
                    return " ".join([x["sql"], *x.get("checks", []), *(f["name"] for f in x["fields"]),
                                     *(r for f in x["fields"] for r in f.get("replaces", []))])
                bad = [g for g in tgs if ident and ident in sem.sql_idents(text_of(g))]
                if bad and len(bad) < len(tgs):         # the error names what broke: those fail, the rest is probed again
                    for g in bad:
                        self._sem_notes.append(L.settle(g, {}, err, t))
                    ps["todo"] = [g for g in ps["todo"] if g not in bad]
                else:
                    ps["mode"] = "single"
                return
            if err and ps["replays"] and any(".fix" in i or ".reg" in i for i in ids):
                ps["replays"] = False                   # a replayed action failed under the new version: probe it without
                return
            for g in tgs:
                self._sem_notes.append(L.settle(g, vals, err, t))
            ps["todo"] = [g for g in ps["todo"] if g not in tgs]
            ps["replays"] = True

        # ------------------------------------------------------------------ act
        def respond(self, query: Any) -> Any:
            shape, fields = reply_shape(query.response_schema, gaps="trigger" in self.arch)
            self._last_fields = fields
            prompt = query.prompt or "(no content)"
            new_instance = self._iid is None or query.instance_id != self._iid
            if self.sem_on and not new_instance and not self._skip:
                probe = self._sem_next_probe(query) or self._rep_next_probe(query)
                if probe is not None:
                    self._last_prompt = prompt
                    return probe
            if self.arc_on and not new_instance and not self._skip:
                probe = self._arc_next_probe(query)
                if probe is not None:
                    self._last_prompt = prompt
                    return probe
            if self._iid is None or query.instance_id != self._iid:
                self._clear_instance()
                self._iid = query.instance_id
                self._request = prompt
                self._seen += 1
                self._skip = bool(self.only is not None and self._seen not in self.only and self._last_final is not None)
                if self.learn_on and not self.stores.empty():   # evidence of change 1: the request says so
                    said = change_notice(prompt, self._requests)
                    if said:
                        self.stores.mark_changed(self._seen, f"the request said: {said}", everything=True)
                        self._events.append("change:notice")
                        if self.arc_on:
                            arc.Archive(self.stores).on_change()
                self._requests = (self._requests + [prompt])[-3:]
                ch = self.stores.state.get("change")
                self._must_inspect = bool(ch and not ch["inspected"])
                self._start = {k: json.loads(json.dumps(self.stores.state[k])) for k in KINDS}
                self._start_counts = self.stores.counts()
                self._code = cs.InstanceCode(self.stores.state.get("code", {}))
                table = None
                if "present" in self.arch and not self._skip and not self.stores.state.get("shell"):
                    from . import assembler as asm
                    table, why_no = asm.present(self.stores, prompt, self._seen)
                    if table is None and (self.stores.state.get("presenter") or {}).get("code"):
                        self._events.append("presenter:failed")
                    elif table is not None:
                        self._events.append("presenter:shown")
                self.stores.table_shown = table is not None
                system = self._system_text(shape)
                self.stores.table_shown = False
                self.stores.code_on = self.code_on
                self.stores.reply_schema = (query.response_schema, fields)
                first = prompt
                if table is not None:
                    first += ("\n\nEVIDENCE TABLE (computed for this request by your presenter skill from everything "
                              "recorded so far; the system checked its counts and typical values against the record. "
                              "It lists everything and decides nothing):\n" + table)
                if "assemble" in self.arch and not self._skip and not self.stores.state.get("shell"):
                    from . import assembler as asm
                    out, why_not = asm.assemble(self.stores, prompt, self._seen, query.response_schema, fields)
                    if out is not None:
                        self._assembled = out
                        first = (prompt + "\n\nASSEMBLED RESULT (computed by your assembler skill, version "
                                 f"{self.stores.state['assembler']['active']}, from the accumulated evidence and this "
                                 "request):\n" + json.dumps(out, ensure_ascii=False))
                    elif self.stores.state.get("assembler", {}).get("active"):
                        self._events.append("assembler:failed")
                if "recover" in self.arch and ch and not (ch["inspected"] and ch.get("profiled")):
                    first += "\n\n" + self._recovery_text()
                self._messages = [{"role": "system", "content": system}, {"role": "user", "content": first}]
                self._sys_action = None
                if "assemble" in self.arch and not self._skip and self.stores.state.get("shell") \
                        and self._step_template and not (ch and not ch["inspected"]):
                    from . import assembler as asm
                    cc = asm.container_command(self.stores, prompt, self._seen)
                    if cc is not None:
                        tpl = dict(self._step_template)
                        # the field the environment executes: by its usual names, else the longest string field
                        # (round 4, first sales run: "longest" picked the reasoning field and the program never ran)
                        key = next((k for k in ("command", "cmd", "code", "query", "input") if isinstance(tpl.get(k), str)),
                                   max(tpl, key=lambda k: len(str(tpl[k]))))
                        for k in tpl:
                            if isinstance(tpl[k], str):
                                tpl[k] = cc[0] if k == key else "run the assembler skill"
                        try:
                            self._sys_action = (query.response_schema.model_validate(tpl), cc[1])
                        except Exception:  # noqa: BLE001 -- this request's replies have another form: no system action
                            self._sys_action = None
                self._shape = shape
                self._arc_first = self.arc_on and not self._skip
                if self.arc_on and not self._skip:
                    probe = self._arc_next_probe(query)
                    if probe is not None:
                        self._last_prompt = prompt
                        return probe
                if self.sem_on and not self._skip:       # verification probes come before the executor's first call
                    self._sem_plan()
                    probe = self._sem_next_probe(query) or self._rep_next_probe(query)
                    if probe is not None:
                        self._last_prompt = prompt
                        return probe
            elif self._sem_rebuild:                      # probes ran since the messages were built: the memory changed
                self._sem_rebuild = False
                own = [s for s in self._steps if not s.get("system")]
                self._messages[0] = {"role": "system", "content": self._system_text(shape)}
                if not own:                              # nothing by the executor yet: the request starts here
                    self._messages = [self._messages[0], {"role": "user", "content": prompt}]
                else:
                    self._messages.append({"role": "user", "content": (
                        (f"RESULT of your last action:\n{self._pending_obs}\n\n" if self._pending_obs is not None else "")
                        + ("The system probed the live environment (" if any(s.get("rprobe") for s in self._steps) else
                           "The system re-verified the canonical views against the live environment (")
                        + "; ".join(x for x in self._sem_notes[-6:] if x) + "). The SCHEMA in MEMORY is current; continue from it.")})
                self._sem_notes = []
            elif self.arc_on and self._arc_kinds and not any(not x.get("system") for x in self._steps) and len(self._messages) == 2:
                # only system probes so far: the request starts here, with the environment's current frame
                self._messages[1] = {"role": "user", "content": self._messages[1]["content"].replace(self._request, prompt)}
            else:
                parts = []
                if self._pending_obs is not None:
                    parts.append(f"RESULT of your last action:\n{self._pending_obs}")
                cont = continuation(self._last_prompt, prompt)
                if cont:
                    parts.append(cont)
                if shape != getattr(self, "_shape", shape):   # the task now asks for a reply of another form
                    self._shape = shape
                    parts.append("Your reply to THIS message has a different form. Reply with ONE JSON object and "
                                 "nothing else:\n" + shape)
                self._messages.append({"role": "user", "content": "\n\n".join(parts) or prompt})
            self._pending_obs, self._last_prompt = None, prompt
            if self._arc_first:                          # worked examples: after the probes, before the executor's first call
                self._arc_first = False
                A = arc.Archive(self.stores)
                qtext = self._arc_question(self._request)
                text, ids = A.render_examples(qtext)
                dup = A.duplicate(qtext)
                self._arc_row.update(examples=ids, solved_available=len(A.solved_now()), duplicate=bool(dup))
                extra = ("\n\n" + text if text else "") + ("\n\n" + arc.DUP_NOTE.format(cell=dup["value"]) if dup else "")
                if extra and len(self._messages) >= 2 and self._messages[1]["role"] == "user":
                    self._messages[1] = {"role": "user", "content": self._messages[1]["content"] + extra}
            if getattr(self, "_sys_action", None) is not None and not self._steps and not self._skip:
                act, ver = self._sys_action   # the assembler, run in the environment's container: no model call
                self._sys_action = None
                self._asm_running = ver
                self._events.append(f"assembler:run:v{ver}")
                self._messages.append({"role": "assistant", "content": json.dumps(
                    {"plan": "the system runs the assembler skill", **{k: (v if len(str(v)) < 200 else "<assembler program and request, run>")
                                                                        for k, v in act.model_dump().items()}}, ensure_ascii=False)})
                self._steps.append({"action": act.model_dump(), "plan": "system: assembler", "obs": "", "system": True})
                self._last_action = act
                return Response(action=act, metadata={"system_type": self._name, "assembler": ver})
            if self._skip:   # an instance outside ``only``: closed with the previous final action, no model call
                self._steps.append({"action": self._last_final.model_dump(), "plan": "", "obs": "", "skipped": True})
                return Response(action=self._last_final, metadata={"system_type": self._name, "skipped": True})

            action, why, obj = None, "", {}
            for _ in range(4):
                msgs = self._messages + ([{"role": "user", "content": RETRY.format(why=why)}] if why else [])
                try:
                    res = self.llm.chat(msgs, purpose="act", max_tokens=self.max_tokens, json_mode=True,
                                        meta={"instance": str(query.instance_id), "step": len(self._steps)})
                except Exception as e:  # noqa: BLE001 -- the runner recognises this prefix as a system failure
                    raise RuntimeError(f"LLM call failed: {e}") from e
                self._usage(res.usage, "completion")
                iu = self._inst_usage
                iu["calls"] += 1
                iu["input_tokens"] += res.usage.prompt_tokens
                iu["output_tokens"] += res.usage.completion_tokens
                iu["cost_usd"] = round(iu["cost_usd"] + res.usage.cost_usd, 6)
                try:
                    from swm.llm import extract_json
                    obj = extract_json(res.text)
                    if not isinstance(obj, dict):
                        raise ValueError("not a JSON object")
                    if self._assembled is not None and str(obj.get("assembled", "")).lower() == "accept":
                        if not any(f in self._assembled for f in fields):   # not the reply this prompt asks for yet
                            raise ValueError("\"assembled\": \"accept\" is for the prompt that asks for the final "
                                             "result; this reply needs the fields " + ", ".join(fields))
                        obj = {**obj, **self._assembled}
                        self._events.append("assembler:accept")
                    action = query.response_schema.model_validate({f: obj[f] for f in fields if f in obj})
                    if self.arc_on and _ < 3 and self._is_final(action.model_dump()):
                        fixed = self._arc_final(action, query)   # the result is read off the last query by the system
                        if isinstance(fixed, str):
                            self._messages.append({"role": "assistant", "content": json.dumps(
                                {f: obj[f] for f in ["plan", *fields] if f in obj}, ensure_ascii=False)})
                            self._messages.append({"role": "user", "content": fixed + " Reply with ONE JSON object in the same form."})
                            why, action = "", None
                            continue
                        if fixed is not None:
                            action = fixed
                            obj = {**obj, **action.model_dump()}
                    if self.sem_on and _ < 3:             # holds: a mechanical match to a verified entry, once per entry
                        L = sem.Layer(self.stores, self.iface)
                        ad = action.model_dump()
                        if self._is_final(ad):
                            kind, h = "answer", L.answer_hold(self._steps, self._held)
                            if h is None and self.rep_on:       # a way of reading a result off wrongly is about to recur
                                R = rep.Repair(self.stores, self.iface)
                                h = R.misread_hold(self._steps, str(list(ad.values())[-1]), self._held)
                                if h is not None:
                                    R.s["holds"].append({"t": self._t_now(), "key": h[0]})
                        else:
                            at = self.iface.action_text(ad)
                            kind, h = "query", (L.query_hold(at[1], self._held) if at else None)
                        if h is not None:
                            keys = h[0] if isinstance(h[0], list) else [h[0]]
                            self._held |= set(keys)
                            self._hold_open = ([L.log_hold(self._t_now(), kind, k) for k in keys], kind, json.dumps(ad, sort_keys=True))
                            self._events += [f"hold:{kind}:{k}" for k in keys]
                            self._messages.append({"role": "assistant", "content": json.dumps(
                                {f: obj[f] for f in ["plan", *fields] if f in obj}, ensure_ascii=False)})
                            self._messages.append({"role": "user", "content": h[1] + " Reply with ONE JSON object in the same form."})
                            why, action = "", None
                            continue
                    if "profile" in self.arch and not self._gated and self._steps and len(self._steps) <= 3 \
                            and self._is_final(action.model_dump()):
                        new = self._first_use()
                        if new:
                            self._gated = True
                            self._events.append("first_use:" + ",".join(sorted(new)))
                            ch = self.stores.state.get("changes")
                            why, action = FIRST_USE.format(
                                what="; ".join(f"{e} ({', '.join(sorted(f)[:8])})" for e, f in sorted(new.items())),
                                since=" since the environment changed" if ch else ""), None
                            continue
                    if "recover" in self.arch and self._recover_pushes < 3 and self._is_final(action.model_dump()):
                        chg = self.stores.state.get("change")
                        if chg and not (chg["inspected"] and chg.get("profiled")):
                            self._recover_pushes += 1
                            self._events.append("recover:pushed")
                            why, action = "the recovery is not finished: " + self._recovery_text(), None
                            continue
                    if self._must_inspect and not [x for x in self._steps if not x.get("system")] and self._is_final(action.model_dump()) \
                            and "inspect_forced" not in self._events:
                        self._events.append("inspect_forced")   # a final result before any look at the changed world
                        why, action = "the environment changed: " + INSPECT_FIRST, None
                        continue
                    if self.code_on and "edit_guard" not in self._events:    # only VALUES changed in a skill's code
                        reg, files = self.stores.state.get("code", {}), self.stores.state.get("files", {})
                        cmd = max((str(v) for v in action.model_dump().values()), key=len, default="")
                        hit = next((r for p, c in cs.files_written(cmd).items() for r in reg
                                    if reg[r].get("status") != "retired" and cs.same_file(r, p)
                                    and cs.values_only_edit(next((x for f, x in files.items() if cs.same_file(f, r)), ""), c)),
                                   None)
                        if hit is not None:
                            self._events.append("edit_guard")
                            why, action = (f"this rewrites your code skill {hit} only to change values typed into its "
                                           "code. A skill is called, not edited: change it ONCE so that these values come "
                                           "in as arguments or from a data file it reads, then run it with this request's "
                                           "values; from then on no request needs to touch its code. If you are in fact "
                                           "changing what it does, send the edit again unchanged"), None
                            continue
                    if self.code_on and "copy_guard" not in self._events:   # a new file that repeats a code skill
                        reg, files = self.stores.state.get("code", {}), self.stores.state.get("files", {})
                        cmd = max((str(v) for v in action.model_dump().values()), key=len, default="")
                        dup = next(((p, d) for p, c in cs.files_written(cmd).items()
                                    if (d := cs.near_copy(p, c, reg, files)) is not None), None)
                        if dup is not None:
                            self._events.append("copy_guard")
                            why, action = (f"the new file {dup[0]} largely repeats your code skill {dup[1][0]} "
                                           f"(similarity {dup[1][1]:.0%}). Do not make another copy: run {dup[1][0]} as it "
                                           "is if it fits; otherwise edit that file in place so that what changes between "
                                           "requests comes in through its arguments or a data file, and run it. Only if the "
                                           "new file does something else, send it again unchanged"), None
                            continue
                    break
                except Exception as e:  # noqa: BLE001
                    why = f"{type(e).__name__}: {' '.join(str(e).split())[:700]}"
            if action is None:
                raise RuntimeError(f"LLM call failed: no usable reply after 4 attempts ({why})")
            if "review" in self.arch and self._reviews < self.max_reviews and self._is_final(action.model_dump()):
                self._reviews += 1                    # a second look, with reasoning, before a final result goes out
                try:
                    msgs = self._messages + [{"role": "assistant", "content": json.dumps(
                        {f: obj[f] for f in ["plan", *fields] if f in obj}, ensure_ascii=False)},
                        {"role": "user", "content": REVIEW}]
                    res = (self.learner_llm or self.llm).chat(msgs, purpose="review", max_tokens=self.max_tokens,
                                                              json_mode=True, meta={"instance": str(query.instance_id)})
                    self._usage(res.usage, "completion")
                    iu["calls"] += 1
                    iu["input_tokens"] += res.usage.prompt_tokens
                    iu["output_tokens"] += res.usage.completion_tokens
                    iu["cost_usd"] = round(iu["cost_usd"] + res.usage.cost_usd, 6)
                    from swm.llm import extract_json
                    o2 = extract_json(res.text)
                    a2 = query.response_schema.model_validate({f: o2[f] for f in fields if f in o2})
                    if not self._is_final(a2.model_dump()):
                        action, obj = a2, o2
                        self._events.append("review:check")
                    else:
                        self._events.append("review:submit")
                except Exception as e:  # noqa: BLE001 -- the review is optional: the proposed result stands
                    self._events.append(f"review:error:{type(e).__name__}")
            shown = {f: obj[f] for f in ["plan", *fields] if f in obj}
            if isinstance(obj.get("gaps"), list):
                self._gaps += [" ".join(str(g).split())[:160] for g in obj["gaps"] if str(g).strip()][:6]
            self._messages.append({"role": "assistant", "content": json.dumps(shown, ensure_ascii=False)})
            step = {"action": action.model_dump(), "plan": str(obj.get("plan", ""))[:400], "obs": ""}
            if self.sem_on:
                L = sem.Layer(self.stores, self.iface)
                ad = action.model_dump()
                at = None if self._is_final(ad) else self.iface.action_text(ad)
                if self._hold_open is not None:          # what the executor did after the hold
                    recs, kind, before = self._hold_open
                    self._hold_open = None
                    same = before == json.dumps(ad, sort_keys=True)
                    still = set(f"{e}.{f}" for e, f, _, _ in L.raw_hits(self.iface.reads(at[1]))) if at else set()
                    for rec in recs:
                        if kind == "query":
                            rec["outcome"] = "repeated" if same else ("kept_raw" if rec["key"] in still else "changed")
                        else:
                            rec["outcome"] = "repeated" if same else "changed"
                    step["held"] = [f"{rec['key']} ({rec['outcome']})" for rec in recs]
                if at is not None:                       # the verified definitions this action names are supplied
                    sent, used = self.iface.apply(at[1], L.active_sql())
                    if used:
                        act_names = dict(L.active())
                        step["views"] = {n: act_names[n]["v"] for n in used if n in act_names}
                        try:
                            action = query.response_schema.model_validate({**ad, at[0]: sent})
                        except Exception:  # noqa: BLE001 -- sent as the executor wrote it
                            step.pop("views", None)
            step["t0"] = time.monotonic()
            self._steps.append(step)
            self._last_action = action
            uses = obj.get("uses") if isinstance(obj.get("uses"), list) else []
            self._cited += [str(x) for x in uses][:12]
            return Response(action=action, metadata={"system_type": self._name, "model": self.model_id,
                                                     "memory_tokens": self._memory_tokens,
                                                     "stores_t": self.stores.state["t"]})

        def _recovery_text(self) -> str:
            st = self.stores.state
            ids: list[str] = []
            for kind in ("knowledge", "checks", "map"):
                for k, e in st[kind].items():
                    if e.get("stale"):
                        ids += [k] if kind == "map" else re.findall(r"[A-Za-z_][A-Za-z0-9_]*[_.][A-Za-z0-9_.]+", e.get("text", ""))
            ids = list(dict.fromkeys(ids))[:40]
            ch = st.get("change") or {}
            done = (" Step (1) is done; step (2) is next." if ch.get("inspected") and not ch.get("profiled") else "")
            return RECOVER.format(fields=(" (" + ", ".join(ids) + ")") if ids else "") + done

        def _used(self) -> dict[str, set[str]]:
            """MAP entities named in this request's error-free actions -> the identifiers of those actions that the
            entity's entry mentions (its fields, as far as the map knows them)."""
            out: dict[str, set[str]] = {}
            for s in self._steps:
                if s.get("skipped") or s.get("system") or looks_like_error(s.get("obs", "")):
                    continue
                text = " ".join(str(v) for v in s["action"].values())
                ids = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text))
                for k, e in self.stores.state["map"].items():
                    if re.search(r"(?<![A-Za-z0-9_])" + re.escape(k) + r"(?![A-Za-z0-9_])", text):
                        etext = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", e.get("text", "")))
                        out.setdefault(k, set()).update((ids & etext) - {k})
            return out

        def _first_use(self) -> dict[str, set[str]]:
            # entity level: an entity counts as profiled once a request has used it (a field-level rule fired in
            # nearly every request on the dev questions and cost a query each time: round 2, first attempt)
            touched = self.stores.state.setdefault("touched", {})
            return {k: f for k, f in self._used().items() if k not in touched}

        def _is_final(self, a: dict[str, Any]) -> bool:
            """Does this action look like those that completed earlier instances? (a field whose value was the same
            in every completing action and never occurred in another one)"""
            return any(len(v) == 1 and str(a.get(f)) in v and not (v & self._nonfin.get(f, set()))
                       for f, v in self._fin.items()) and bool(self._nonfin)

        def _evidence(self, step: dict[str, Any], obs: str) -> None:
            """Evidence of change 2: an action built on the memory fails. A verified piece that now errors means the
            environment is no longer the one it was verified in; an error on an action naming mapped entities makes
            those entries suspect."""
            if not structural_error(obs):    # a time-out or a refused statement says nothing about structure
                return
            st = self.stores
            pieces = [k for k in Stores.applied(step["action"], self._start["skills"])
                      if not self._start["skills"][k].get("stale")]
            text = " ".join(str(v) for v in step["action"].values())
            ents = [k for k, e in self._start["map"].items() if not e.get("stale")
                    and re.search(r"(?<![A-Za-z0-9_])" + re.escape(k) + r"(?![A-Za-z0-9_])", text)]
            why = f"an action failed: {' '.join(obs.split())[:160]}"
            if pieces:
                st.mark_changed(self._seen, f"verified piece(s) {pieces} now fail; {why}", everything=True)
                self._events.append("change:piece_error")
            elif ents and "recover" in self.arch and any(
                    e in st.state.get("touched", {}) and re.search(r"(?<![A-Za-z0-9_])" + re.escape(e) + r"(?![A-Za-z0-9_])", obs[:600])
                    for e in ents):   # the error names an ENTITY that earlier requests used (not a mistyped field)
                # an entity that earlier requests used without trouble is no longer what the memory says: a change
                st.mark_changed(self._seen, f"entity(ies) {ents} that earlier requests used now fail; {why}", everything=True)
                self._events.append("change:reliable_entry_failed")
            elif ents:
                st.mark_changed(self._seen, why, everything=False, entities=ents)
                self._events.append("suspect:" + ",".join(ents))

        # ------------------------------------------------------------------ learn
        def observe(self, observation: Any, next_query: Any = None) -> None:
            content = str(getattr(observation, "content", "") or "")
            meta = getattr(observation, "metadata", None) or {}
            complete = bool(getattr(observation, "instance_complete", True))
            if "instance_complete" in meta and complete:
                complete = bool(meta["instance_complete"])
            if not complete and self._steps and self._steps[-1].get("probe"):   # the result of a system probe
                self._steps[-1]["obs"] = content[:4000]
                if self._steps[-1].get("aprobe"):
                    arc.Archive(self.stores).probe_result(self._steps[-1]["aprobe"], content)
                    self._steps[-1]["aprobe"] = {"kind": self._steps[-1]["aprobe"]["kind"]}
                elif self._steps[-1].get("rprobe"):
                    self._sem_notes.append(rep.Repair(self.stores, self.iface).probe_result(self._steps[-1]["rprobe"], content, self._t_now()))
                    self._steps[-1]["rprobe"] = {"kind": self._steps[-1]["rprobe"]["kind"]}
                    self._sem_rebuild = True
                else:
                    self._sem_probe_result(content)
                return
            if not complete:
                if self._steps:
                    self._steps[-1]["obs"] = content
                    if "t0" in self._steps[-1]:
                        self._steps[-1]["dt"] = round(time.monotonic() - self._steps[-1].pop("t0"), 3)
                    if self.sem_on and self._steps[-1].get("views") and structural_error(content):
                        # an error from INSIDE a definition (it names nothing the executor wrote): re-verify the layer
                        m = re.search(r"no such (?:table|column):\s*([\w.]+)", content)
                        own_ids = self.iface.reads(" ".join(str(v) for v in self._steps[-1]["action"].values()))
                        if m and m.group(1).split(".")[-1].lower() not in own_ids:
                            L = sem.Layer(self.stores, self.iface)
                            L.suspect(list(self._steps[-1]["views"]), self._t_now(), content)
                            self._sem_plan()
                    for f, v in self._steps[-1]["action"].items():
                        self._nonfin.setdefault(f, set()).add(str(v))
                    if self._code is not None and not self._skip:   # code written / run by this action
                        self._code.action(max((str(v) for v in self._steps[-1]["action"].values()), key=len, default=""),
                                          not looks_like_error(content), self.stores.state.get("files", {}))
                    if self.learn_on and not self._skip:
                        self._evidence(self._steps[-1], content)
                    if "checks" in self.arch and not self._skip and self.stores.state.get("checks"):
                        text = " ".join(str(v) for v in self._steps[-1]["action"].values())
                        hit = [f"- {k} (applies to: {', '.join(c['entities'])}): {c['text']}"
                               for k, c in self.stores.state["checks"].items() if k not in self._checks_shown
                               and any(re.search(r"(?<![A-Za-z0-9_])" + re.escape(x) + r"(?![A-Za-z0-9_])", text)
                                       for x in c.get("entities", []))]
                        if hit:
                            self._checks_shown |= {h.split(" (applies to")[0][2:] for h in hit}
                            content += ("\n\nCHECKS for the entities this action used (if the action did not respect "
                                        "one, correct it before the final result):\n" + "\n".join(hit))
                            self._events.append(f"checks_shown:{len(hit)}")
                    if "<returncode>" in content[:200]:
                        self.stores.state["shell"] = True          # this environment executes the agent's commands
                    if not self._steps[-1].get("system") and not looks_like_error(content):
                        self._step_template = dict(self._steps[-1]["action"])
                    if self._asm_running is not None:                # the result of the system-run assembler
                        from . import assembler as asm
                        ver, self._asm_running = self._asm_running, None
                        out = asm.parse_output(content)
                        bad = asm.fits_final(self.stores, out) if out is not None else ""
                        if bad:
                            asm.withdraw(self.stores, bad)
                            out = None
                            self._events.append("assembler:failed")
                            content += "\n\n" + ASM_FAILED.format(v=ver)
                        elif out is None:
                            asm.withdraw(self.stores, "its run failed: " + " ".join(content.split())[-200:])
                            self._events.append("assembler:failed")
                            content += "\n\n" + ASM_FAILED.format(v=ver)
                        else:
                            self._assembled = out
                            content += "\n\n" + ASM_RAN.format(v=ver)
                    ch = self.stores.state.get("change")
                    if ch and ch["inspected"] and not ch.get("profiled") and not looks_like_error(content) \
                            and "recover" in self.arch:
                        ch["profiled"] = True
                    if ch and not ch["inspected"] and not looks_like_error(content):
                        ch["inspected"] = True
                self._pending_obs = content
                return
            st = self.stores.state
            skipped = self._skip
            if not skipped:
                self._last_final = getattr(self, "_last_action", None)
                if self._steps:
                    for f, v in self._steps[-1]["action"].items():
                        if len(str(v)) <= 24:
                            self._fin.setdefault(f, set()).add(str(v))
            # what this instance started with and what it took from it (kept for the report; the learner never sees it)
            kinds = {"map": "map", "knowledge": "knowledge", "skill": "skills", "piece": "skills", "code": "code"}
            cited = sorted({c for c in self._cited if ":" in c and c.split(":", 1)[1].strip() in
                            self._start.get(kinds.get(c.split(":", 1)[0].strip(), ""), {})})
            if self.sem_on and not skipped:
                L = sem.Layer(self.stores, self.iface)
                own = [x for x in self._steps if not x.get("system")]
                sem_row = {"views_used": sorted({n for x in own for n in (x.get("views") or {})}),
                           "holds": [e for e in self._events if e.startswith("hold:")],
                           "hold_outcomes": [h for x in own for h in x.get("held", [])],
                           "bypassed": L.bypassed(self._steps), "probes": sum(1 for x in self._steps if x.get("probe")),
                           "active_defs": len(L.active()), "queries": sum(1 for x in own if self.iface.action_text(x["action"]))}
                final_value = str(list(own[-1]["action"].values())[-1]) if own else ""
                sem_row["rollback"] = L.record(self._t_now(), self._steps, final_value, verdict(content), content)
                if self.rep_on or self.prof_on:
                    sem_row["rprobes"] = [x["rprobe"]["kind"] for x in self._steps if x.get("rprobe")]
                    sem_row["repair"] = rep.Repair(self.stores, self.iface).graded(
                        self._t_now(), self._request, self._steps, final_value, verdict(content), content)
            if self.arc_on and not skipped and self.learn_on:
                own = [x for x in self._steps if not x.get("system")]
                A = arc.Archive(self.stores)
                tst = A.add(self._t_now(), self._arc_question(self._request), own[:-1],
                            str(list(own[-1]["action"].values())[-1]) if own else "", verdict(content), content)
                self._arc_reqs.append(self._request)
                self._arc_row.update(probes=list(self._arc_kinds), queries=sum(1 for x in own if self.iface.action_text(x["action"])),
                                     test=(tst or {}).get("status", ""), derived=bool((tst or {}).get("derived")))
            row = {"t": self._seen, "instance_id": str(self._iid), "skipped": skipped, "actions": len(self._steps),
                   **({"arc": dict(self._arc_row)} if self.arc_on and not skipped else {}),
                   **({"sem": sem_row} if self.sem_on and not skipped else {}),
                   "feedback": " ".join(content.split())[:200],
                   "verdict": verdict(content), "events": self._events,
                   "memory_at_start": {k: len(self._start[k]) for k in KINDS},
                   "store_tokens_at_start": (self._start_counts or {}).get("tokens", {}),
                   "stale_at_start": (self._start_counts or {}).get("stale", {}),
                   "memory_tokens_at_start": getattr(self, "_memory_tokens", 0), "cited": cited,
                   "act_usage": dict(self._inst_usage), **reuse_of(self._steps, self._start)}
            ic = self._code
            if ic is not None and not skipped:     # code: counted for every system; registered only with stores
                score = cs.outcome_of(content, verdict(content))
                row.update(outcome=score, code_skills_available=len(ic.available), code_skills_called=sorted(ic.called),
                           code_skills_called_unedited=sorted(ic.clean_calls),
                           code_skills_called_after_edit=sorted(ic.edited_calls),
                           new_code_lines=ic.new_lines, new_data_lines=ic.data_lines, inline_code_lines=ic.inline_lines,
                           files_written=len(ic.written), scripts_run=len(ic.ran))
                if self.code_on:
                    row["code_events"] = cs.settle(st, ic, self._seen, score)
            with (self.stores.root / "instances.jsonl").open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.instance_log.append(row)
            if skipped or not self.learn_on:
                self._clear_instance()
                return
            t = len(st["episodes"]) + len(st["pending"]) + 1
            v = verdict(content)
            if getattr(self, "_last_fields", None) and not skipped:
                st["final_fields"] = list(self._last_fields)      # the form of the reply that completes a request
            for k, f in self._used().items():           # these fields have now been used (and seen) by a request
                st.setdefault("touched", {})[k] = sorted(set(st["touched"].get(k, [])) | f)
            st["recent"] = (st.get("recent", []) + [{"t": t, "request": self._request}])[-4:]
            asm_state = st.get("assembler") or {}
            cur = next((x for x in asm_state.get("versions", []) if x["v"] == asm_state.get("active")), None)
            if cur is not None and self._assembled is not None:
                took = "assembler:accept" in self._events
                cur["accepted" if took else "adjusted"] = cur.get("accepted" if took else "adjusted", 0) + 1
                if not took and self._steps:
                    cur["reasons"] = (cur.get("reasons", []) + [self._steps[-1].get("plan", "")[:160]])[-5:]
            if "assemble" in self.arch:
                from . import assembler as asm
                msg = asm.record_outcome(self.stores, "assembler:accept" in self._events, cs.outcome_of(content, v))
                if msg:
                    row["assembler_rollback"] = msg
            if v is True:    # skills: pieces shared by the actions of several confirmed requests
                row["pieces_admitted"] = self.stores.add_verified(t, [x for x in self._steps if not x.get("system")])
            rec = {"t": t, "request": self._request, "steps": [x for x in self._steps if not x.get("system")], "feedback": content}
            if "support" in self.arch and v is not None:   # graded use of the knowledge entries this result cited
                self.stores.credit([c.split(":", 1)[1].strip() for c in cited if c.startswith("knowledge:")], v)
            if "trigger" in self.arch:
                rec["surprise"] = self._surprise(v)
                if self._gaps:
                    rec["gaps"] = list(dict.fromkeys(self._gaps))[:6]
                with (self.stores.root / "surprise.jsonl").open("a") as f:
                    f.write(json.dumps({"t": t, "surprise": rec["surprise"], "gaps": rec.get("gaps", [])}) + "\n")
            st["pending"].append(rec)
            self._clear_instance()
            if next_query is not None and self._learn_now():
                block = list(st["pending"])
                summary = run_block(self.stores, self.learner_llm or self.llm, block, max_tokens=self.max_tokens)
                if "trigger" in self.arch:
                    sch = st.setdefault("sched", {"interval": 1})
                    if any("change" in r.get("surprise", []) for r in block):
                        sch["interval"] = 1
                    elif not any(r.get("surprise") for r in block):     # a periodic pass: the next one comes later
                        sch["interval"] = min(self.max_interval, 2 * int(sch["interval"]))
                self.learn_log.append(summary)
                for u in summary["usage_attempts"]:
                    self._usage(_U(u), "learn")
            else:
                self.stores.save()
            if self.arc_on and next_query is not None:   # the solver: candidates for the open tests (run by the next probe)
                for u in arc.Archive(self.stores).solve(self.learner_llm or self.llm):
                    self._usage(u, "learn")
                self.stores.save()

        def _surprise(self, v: bool | None) -> list[str]:
            """Why the request just completed may hold something to learn (computed from what the agent saw; no
            model call): a rejected result, a failed action, evidence of change, the agent's own report of what its
            memory lacked, clearly more actions than requests have needed lately, or no memory yet."""
            st, out = self.stores.state, []
            if v is False:
                out.append("result rejected")
            if any(looks_like_error(s.get("obs", "")) for s in self._steps):
                out.append("an action failed")
            if any(e.startswith(("change", "suspect", "inspect")) for e in self._events):
                out.append("change")
            if self._gaps:
                out.append("memory gap reported")
            n, hist = len(self._steps), st.setdefault("effort", [])
            if len(hist) >= 3 and n > max(2.0, 1.5 * sorted(hist[-9:])[len(hist[-9:]) // 2]):
                out.append("more actions than usual")
            hist.append(n)
            del hist[:-20]
            if self.stores.empty():
                out.append("no memory yet")
            return out

        def _learn_now(self) -> bool:
            st = self.stores.state
            if "trigger" not in self.arch:
                return len(st["pending"]) >= self.block
            if any(r.get("surprise") for r in st["pending"]) and len(st["pending"]) >= self.block:
                return True
            return len(st["pending"]) >= max(self.block, int(st.setdefault("sched", {"interval": 1})["interval"]))

        def get_run_artifacts(self) -> dict[str, Any]:
            return {"artifact_type": self._name, "model": self.model_id, "stores_dir": str(self.stores.root),
                    "stores": self.stores.export(), "learn_sessions": self.learn_log,
                    "instances": self.instance_log, "transient_retries": self.llm.retries,
                    "refusals_retried": self.llm.refusals,
                    "llm_total": self.llm.total.as_dict()}

    return SWMCLSystem


class _U:
    def __init__(self, d: dict[str, Any]) -> None:
        self.__dict__.update(d)


__all__ = ["CHANGE_RE", "SYSTEM", "change_notice", "continuation", "make_system_class", "parse_only", "reply_shape",
           "reuse_of"]
