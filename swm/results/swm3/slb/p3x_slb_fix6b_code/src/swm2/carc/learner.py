"""A Continual-ARC learner (interface: ``reset / act / observe / end_round`` + ``state / restore``) whose persistent
state is ``swm2.carc.stores.CarcStores``: verified programs per task (skills), the examples bought per task, and
task-independent knowledge (helpers, concepts). Nothing about any task family is in the prompts or the starting stores:
the prompts describe only the interface the environment itself states (grids of integers, example pairs, a program).

Policy for one instance (costs: an example 1, a wrong answer 1, an unsolved instance the whole budget):

  1. RECOGNISE: a skill stored under the task's name with status ``ok`` is run in the sandbox on the new input. The
     free checks come first (it must still reproduce every stored example of the task and return a valid grid on the
     new input); then the answer is submitted. The submission IS the one cheap check: it costs 1 only when wrong,
     where buying an example to test the program first would cost 1 always.
  2. A wrong answer from a stored skill marks it STALE; one new example is bought (the counter-example the stored
     examples could not give) and the program is repaired from all examples of the task, stored and new.
  3. NEW TASK: buy ``first_demos`` examples; try every stored skill on them (a task met under another name is
     recognised by behaviour, at no cost); otherwise the model writes ``transform(grid)``, shown the knowledge store
     and the closest verified skills by example signature. Every candidate is run on all examples in the sandbox; a
     failure goes back to the model with the first difference. A program that reproduces all examples is submitted.
  4. Consistent with all examples but judged wrong: buy one more example and repair. Out of model calls: the outputs
     of the best partial candidates are submitted (an unsolved instance costs the same whatever was tried), then
     give up.

What the learner carries changes ONLY in ``end_round`` (the benchmark's contract): examples bought, the verified
program of a solved instance, hit / miss of a reused skill, and one knowledge-consolidation call per newly verified
program (``stores`` docstring: helpers are admitted only when the program rewritten to call them still reproduces
every example). ``frozen=True`` (the tests after the stream): ``end_round`` writes nothing, ``reset`` restores the
state the learner was built with.

Generated code runs only through ``swm2.carc.sandbox.run_programs`` (namespace sandbox; no fallback).
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from .sandbox import run_programs, valid_grid
from .stores import CarcStores, features

SYSTEM_DERIVE = """You write small Python programs. A hidden rule maps an input grid to an output grid. A grid is a \
list of rows, each row a list of integers 0-9, shown here one row per line with the digits run together. You are \
shown example pairs of ONE rule and one further input whose output is not known. Write `def transform(grid)` that \
returns the output grid for ANY input of this rule: it is run on every example to check it, and then on the further \
input.

- Only the Python standard library. No printing, no files, no randomness. Return a new list of lists of ints.
- Compute the output from the input by the general rule. Never write an example's output into the program.
- Study ALL examples before you commit to a rule: the rule must explain every one of them, and must make sense for \
the further input too (its size and content may differ from the examples).
- When a section HELPERS is shown, those functions are already defined when your program runs.

Reply in exactly this shape and nothing after it:
ANALYSIS: <short: for each example, what the input holds and how its output comes from it; then what all share>
RULE: <one or two sentences stating the rule in general terms>
```python
def transform(grid):
    ...
```"""

SYSTEM_LEARN = """You maintain a small library for a programmer who must write, for one task after another, a Python \
function transform(grid) implementing a hidden rule on grids (lists of rows of integers 0-9) from a few example \
pairs. Below are a program that was just VERIFIED on every example of its task, the rule it implements, and the \
current library. Abstract what will help on FUTURE, DIFFERENT tasks. Reply with ONE JSON object and nothing else:

{"concept": {"name": "<2-5 general words naming the KIND of rule; reuse an existing name when it is the same kind>",
             "text": "<at most 2 sentences: how to recognise this kind of rule from examples, and the approach that worked>"},
 "helpers": [{"name": "<snake_case>", "doc": "<one line: what it takes and returns>", "code": "<def ...>"}],
 "program": "<the same program rewritten to call the helpers (existing or new), as def transform(grid); or empty>"}

- "helpers": at most 2 functions that programs of OTHER tasks would plausibly call: general, pure, standard library \
only, at most 40 lines each, no task-specific constants, not already in the library. [] is a good answer when the \
program holds nothing general.
- New helpers are admitted only if "program" calls them and still reproduces every example of the task, so when you \
propose a helper you must also give the rewritten program.
- No task-specific constants in the concept either."""

_PY = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
_RULE = re.compile(r"RULE:\s*(.+?)(?:\n\s*\n|\n```|$)", re.S)
_TRANSIENT = re.compile(r"HTTP (?:408|429|5\d\d)|timed? ?out|Connection|URLError|failed after|overload|IncompleteRead|"
                        r"RemoteDisconnected|reset by peer|EOF occurred|JSONDecodeError", re.I)


def render(grid: Any) -> str:
    return "\n".join("".join(str(c) for c in row) for row in grid)


def shape(grid: Any) -> str:
    return f"{len(grid)}x{len(grid[0])}"


def show_pair(k: int, pair: list[Any]) -> str:
    return (f"Example {k} input ({shape(pair[0])}):\n{render(pair[0])}\n"
            f"Example {k} output ({shape(pair[1])}):\n{render(pair[1])}")


def extract_program(text: str) -> str | None:
    blocks = [b for b in _PY.findall(text or "") if "def transform" in b]
    if blocks:
        return blocks[-1].strip()
    at = (text or "").find("def transform")
    return text[at:].strip().rstrip("`").strip() if at >= 0 else None


def extract_rule(text: str) -> str:
    m = _RULE.search(text or "")
    return " ".join(m.group(1).split())[:300] if m else ""


def diff_report(k: int, got: Any, err: str | None, pair: list[Any]) -> str:
    """What a program did on one example. ``k``: the number the example was shown under (0: not shown; it is then
    included)."""
    want = pair[1]
    on = f"On example {k}" if k else ("On another example of the same rule (not shown above):\n"
                                     f"input ({shape(pair[0])}):\n{render(pair[0])}\noutput ({shape(want)}):\n"
                                     f"{render(want)}\n")
    if err is not None:
        return f"{on} the program failed: {err}"
    if len(got) != len(want) or len(got[0]) != len(want[0]):
        return (f"{on} the program returned a {shape(got)} grid; the example's output is {shape(want)}. "
                f"The program's output:\n{render(got)}")
    bad = [(r, c) for r in range(len(want)) for c in range(len(want[0])) if got[r][c] != want[r][c]]
    cells = "; ".join(f"row {r} col {c}: got {got[r][c]}, expected {want[r][c]}" for r, c in bad[:12])
    return (f"{on} the program's output differs from the example's in {len(bad)} of "
            f"{len(want) * len(want[0])} cells (0-indexed; {cells}{' ...' if len(bad) > 12 else ''}). The program's "
            f"output:\n{render(got)}")


def first_failure(cand: dict[str, Any], demos: list[list[Any]]) -> int:
    return next(i for i, ((g, e), p) in enumerate(zip(cand["results"], demos)) if e is not None or g != p[1])


class _Work:
    """The working state of one open instance (never shared with another instance; discarded at the round's end)."""

    def __init__(self, task: str, step: int) -> None:
        self.task, self.step = task, step
        self.demos: list[list[Any]] = []       # stored examples of the task + those bought in this instance
        self.n_cached = 0
        self.bought: list[list[Any]] = []
        self.no_more = False
        self.need = 0
        self.lib = ""
        self.messages: list[dict[str, str]] = []
        self.calls = 0
        self.fits_failed = 0                   # model replies since the last new example that did not fit
        self.extra_due = False                 # a reasoning call failed on these examples: buy one more
        self.cands: list[dict[str, Any]] = []  # {"program","lib","desc","passed","out","origin"}
        self.verified: dict[str, Any] | None = None
        self.rejected: dict[str, Any] | None = None  # the candidate whose answer was last judged wrong
        self.labels: dict[int, int] = {}       # index in demos -> the number it was shown to the model under
        self.n_told = 0
        self.pending: dict[str, Any] | None = None   # the candidate whose output is being judged
        self.wrong: set[str] = set()
        self.feedback: list[str] = []          # to tell the model in its next call
        self.old: dict[str, Any] | None = None       # a stored skill of this task that failed here
        self.transfer_tried = False
        self.solved = False
        self.solved_by: dict[str, Any] | None = None
        self.reuse: str | None = None          # None | "hit" | "miss" | "error"
        self.path: list[str] = []
        self.wrong_submits = 0
        self.gave_up = False
        self.fallback_i = 0


class SWMCarcLearner:
    concurrent_users = False

    def __init__(self, llm: Any = None, *, model: str = "ds-flash", run_id: str = "p3x_carc_adhoc",
                 cap_usd: float = 0.2, plan: str = "fffTff", learner_think: bool = True, max_tokens: int = 6000,
                 think_max_tokens: int = 28000, learner_max_tokens: int = 8000, first_demos: int = 2,
                 max_buy: int = 4,
                 learn_knowledge: bool = True, use_skills: bool = True, frozen: bool = False,
                 knowledge_budget: int = 1500, state: dict[str, Any] | None = None, log: Any = None) -> None:
        if llm is None:
            from swm.llm import LLMClient
            llm = LLMClient(model, run_id=run_id, run_cap_usd=float(cap_usd), thinking=False, timeout_s=900.0)
        self.llm = llm
        # the model calls one instance may take, in order: "f" = without reasoning (cheap, fast), "T" = with
        # reasoning. The cheap calls come first; every reply is checked on the examples at no cost.
        self.plan = [c for c in str(plan) if c in "fT"]
        self.learner_think = bool(learner_think)
        self.max_tokens, self.think_max_tokens = int(max_tokens), int(think_max_tokens)
        self.learner_max_tokens = int(learner_max_tokens)
        self.max_calls, self.first_demos, self.max_buy = len(self.plan), int(first_demos), int(max_buy)
        self.learn_knowledge, self.use_skills, self.frozen = bool(learn_knowledge), bool(use_skills), bool(frozen)
        self.knowledge_budget = int(knowledge_budget)
        self._initial = state
        self.stores = CarcStores(state, knowledge_budget=self.knowledge_budget)
        self._work: dict[int, _Work] = {}
        self._log = log                       # callable(dict) or None: one event per instance / learning call
        self.c: dict[str, float] = {k: 0 for k in (
            "llm_calls", "learner_calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cost_usd",
            "sandbox_runs", "reuse_tries", "reuse_hits", "reuse_misses", "reuse_errors", "transfer_hits",
            "programs_verified", "repairs", "fallback_submits", "helpers_admitted", "helpers_rejected",
            "llm_errors", "truncated", "think_calls")}

    # ------------------------------------------------------------------ benchmark interface: state
    def reset(self) -> None:
        """Wipe (the reset reference). A frozen learner goes back to the state it was built with instead."""
        self.stores = CarcStores(self._initial if self.frozen else None, knowledge_budget=self.knowledge_budget)
        self._work = {}

    def state(self) -> object:
        return {"stores": self.stores.export(), "counters": dict(self.c)}

    def restore(self, state: Any) -> None:
        self.stores = CarcStores(state["stores"], knowledge_budget=self.knowledge_budget)
        self.c.update(state.get("counters") or {})
        self._work = {}

    def begin_round(self, n_instances: int) -> None:
        pass

    def resources(self) -> dict[str, float]:
        return {**self.c, "tokens": self.c["prompt_tokens"] + self.c["completion_tokens"],
                "state_bytes": self.stores.bytes(), "skills": len(self.stores.state["skills"])}

    # ------------------------------------------------------------------ model and sandbox
    def _chat(self, messages: list[dict[str, str]], *, purpose: str, think: bool, max_tokens: int,
              json_mode: bool = False) -> str:
        if hasattr(self.llm, "thinking"):
            self.llm.thinking = think
        last: Exception | None = None
        for k in range(4):
            try:
                res = self.llm.chat(messages, purpose=purpose, max_tokens=max_tokens, json_mode=json_mode,
                                    meta={"bench": "carc"})
                break
            except Exception as e:  # noqa: BLE001
                if type(e).__name__ == "BudgetExceeded" or not _TRANSIENT.search(str(e)):
                    raise
                last = e
                self.c["llm_errors"] += 1
                time.sleep(8 * 2 ** k)
        else:
            raise RuntimeError(f"model call failed: {last}")
        u = res.usage
        self.c["learner_calls" if purpose == "carc_learn" else "llm_calls"] += 1
        self.c["prompt_tokens"] += u.prompt_tokens
        self.c["completion_tokens"] += u.completion_tokens
        self.c["reasoning_tokens"] += u.reasoning_tokens
        self.c["cost_usd"] += u.cost_usd
        if ((res.raw.get("choices") or [{}])[0].get("finish_reason")) == "length":
            self.c["truncated"] += 1
        return res.text or ""

    def _run(self, sources: list[str], grids: list[Any]) -> list[list[tuple[Any, str | None]]]:
        self.c["sandbox_runs"] += 1
        return run_programs(sources, grids)

    @staticmethod
    def _source(lib: str, program: str) -> str:
        return (lib + "\n\n" + program) if lib else program

    def _evaluate(self, w: _Work, cand: dict[str, Any], test_input: Any) -> None:
        """Run a candidate on every example of the task and on the instance's input (one sandbox run)."""
        res = self._run([self._source(cand["lib"], cand["program"])], [p[0] for p in w.demos] + [test_input])[0]
        cand["results"] = res[:-1]
        cand["passed"] = sum(1 for (got, err), p in zip(res[:-1], w.demos) if err is None and got == p[1])
        cand["n"] = len(w.demos)
        cand["out"], cand["out_err"] = res[-1]

    # ------------------------------------------------------------------ act
    def act(self, obs: Any) -> Any:
        from continual_arc.env import GiveUp, RequestDemos, Submit

        w = self._work.get(obs.step)
        if w is None:
            w = self._work[obs.step] = self._open(obs)
            if w.pending is not None:                       # a stored skill's answer: the one cheap check
                return Submit(w.pending["out"])
        while True:
            # 1. a candidate that reproduces every example and whose answer has not been judged wrong
            v = w.verified
            if v is not None and v["passed"] == len(w.demos) == v["n"] and v["out"] is not None \
                    and json.dumps(v["out"]) not in w.wrong:
                w.pending = v
                return Submit(v["out"])
            # 2. examples
            can_buy = (not w.no_more and len(w.bought) < self.max_buy and w.calls < self.max_calls
                       and obs.demo_requests_used < obs.demo_cap)
            if len(w.demos) < w.need and can_buy:
                w.path.append("buy")
                return RequestDemos()
            if not w.demos and not can_buy:
                w.gave_up = True
                return GiveUp()
            # 3. a skill of another task that already reproduces these examples (recognition by behaviour)
            if self.use_skills and not w.transfer_tried and len(w.demos) >= 2:
                w.transfer_tried = True
                if self._try_transfer(w, obs.input):
                    continue
            # 4. the model
            if w.calls < self.max_calls:
                if w.extra_due and can_buy and len(w.demos) >= w.need:
                    w.need = len(w.demos) + 1               # reasoning did not fit these examples either: one more
                    w.extra_due = False
                    continue
                think = self.plan[w.calls] == "T"
                self._derive(w, obs.input, think)
                if think and w.verified is None:
                    w.extra_due = True
                continue
            # 5. out of model calls: an unsolved instance costs the same whatever was tried
            ranked = sorted((c for c in w.cands if c.get("out") is not None), key=lambda c: -c["passed"])
            while w.fallback_i < len(ranked):
                c = ranked[w.fallback_i]
                w.fallback_i += 1
                if json.dumps(c["out"]) not in w.wrong:
                    self.c["fallback_submits"] += 1
                    w.path.append("fallback")
                    w.pending = c
                    return Submit(c["out"])
            w.gave_up = True
            return GiveUp()

    def _open(self, obs: Any) -> _Work:
        w = _Work(obs.task_id, obs.step)
        w.demos = self.stores.demos(obs.task_id) if self.use_skills else []
        w.n_cached = len(w.demos)
        w.lib = self.stores.lib_source()
        w.need = max(self.first_demos, 0)
        skill = self.stores.skill(obs.task_id) if self.use_skills else None
        if skill is None:
            w.path.append("new")
            return w
        cand = {"program": skill["program"], "lib": skill["lib"], "desc": skill["desc"], "origin": "stored"}
        if skill["status"] != "ok":
            cand["origin"] = "stored_old"
            w.old = cand
            w.need = max(w.need, len(w.demos) + 1)
            w.path.append("stale")
            return w
        self.c["reuse_tries"] += 1
        self._evaluate(w, cand, obs.input)
        if cand["out"] is not None and cand["passed"] == len(w.demos):
            w.pending = cand
            w.path.append("reuse")
            return w
        # the free checks failed (an error or an invalid grid on the new input): do not spend an answer on it
        self.c["reuse_errors"] += 1
        w.reuse = "error"
        cand["origin"] = "stored_old"
        w.old = cand
        w.need = max(w.need, len(w.demos) + 1)
        w.feedback.append(f"On this instance's input the earlier program failed: {cand.get('out_err')}")
        w.path.append("reuse_error")
        return w

    def _try_transfer(self, w: _Work, test_input: Any) -> bool:
        skills = [(n, e) for n, e in self.stores.state["skills"].items() if n != w.task and e["status"] == "ok"][:40]
        if not skills:
            return False
        res = self._run([self._source(e["lib"], e["program"]) for _, e in skills], [p[0] for p in w.demos])
        for (name, e), per in zip(skills, res):
            if all(err is None and got == p[1] for (got, err), p in zip(per, w.demos)):
                cand = {"program": e["program"], "lib": e["lib"], "desc": e["desc"], "origin": f"transfer:{name}"}
                self._evaluate(w, cand, test_input)
                if cand["passed"] == len(w.demos) and cand["out"] is not None:
                    w.cands.append(cand)
                    w.verified = cand
                    w.path.append("transfer")
                    return True
        return False

    def _first_message(self, w: _Work, test_input: Any) -> str:
        parts = []
        if self.use_skills:
            kn = self.stores.render_knowledge()
            if kn:
                parts.append(kn)
            rel = self.stores.related(features(w.demos), w.task)
            if rel and w.old is None:
                shown = "\n\n".join(f"[{e['desc']}]\n```python\n{_clip(e['program'], 70)}\n```" for _, e in rel)
                parts.append("VERIFIED PROGRAMS of earlier, DIFFERENT tasks whose examples looked most alike (their "
                             "rules are not this task's rule; reuse ideas or code only where they fit):\n\n" + shown)
        idx = list(range(len(w.demos)))
        if len(idx) > 4:                                     # the newest (bought now) and the smallest stored ones
            new = idx[w.n_cached:]
            old = sorted(idx[:w.n_cached], key=lambda i: len(w.demos[i][0]) * len(w.demos[i][0][0]))
            idx = sorted((old[:max(0, 4 - len(new))] + new)[-4:] if len(new) < 4 else new[-4:])
        w.labels = {i: k for k, i in enumerate(idx, 1)}
        parts.append("\n\n".join(show_pair(k, w.demos[i]) for i, k in w.labels.items()))
        parts.append(f"Further input ({shape(test_input)}), output not known:\n{render(test_input)}")
        if w.old is not None:
            parts.append("A program that reproduced the examples of this same rule on earlier occasions, but was WRONG "
                         "on a later input (so its rule is incomplete or too narrow; the examples above include what "
                         f"was seen since):\n```python\n{_clip(w.old['program'], 120)}\n```")
        return "\n\n".join(parts)

    def _derive(self, w: _Work, test_input: Any, think: bool = False) -> None:
        if not w.messages:
            old = w.old
            if old is not None and old.get("n") != len(w.demos):
                self._evaluate(w, old, test_input)
                if old not in w.cands:
                    w.cands.append(old)
                if old["passed"] == len(w.demos) and old["out"] is not None and json.dumps(old["out"]) not in w.wrong:
                    w.verified = old                         # it holds on every example, the new ones included
                    w.path.append("old_holds")
                    return
            content = self._first_message(w, test_input)
            if old is not None:
                if old["passed"] < len(w.demos):
                    k = first_failure(old, w.demos)
                    w.feedback.append("That earlier program, run on the examples: " + diff_report(
                        w.labels.get(k, 0), *old["results"][k], w.demos[k]))
                elif old["out"] is None:
                    w.feedback.append(f"That earlier program fails on the further input: {old.get('out_err')}")
                else:
                    w.feedback.append("That earlier program reproduces every example above, and yet its output for "
                                      "the further input was judged WRONG.")
            if w.feedback:
                content += "\n\n" + "\n".join(w.feedback)
            w.messages = [{"role": "system", "content": SYSTEM_DERIVE}, {"role": "user", "content": content}]
            w.n_told = len(w.demos)
            if old is not None:
                self.c["repairs"] += 1
        else:
            extra = []
            for k in range(w.n_told, len(w.demos)):          # examples bought since the last call
                if k not in w.labels:
                    w.labels[k] = max(w.labels.values(), default=0) + 1
                extra.append("A further example of the same rule:\n" + show_pair(w.labels[k], w.demos[k]))
            w.n_told = len(w.demos)
            w.messages.append({"role": "user", "content": "\n\n".join(w.feedback + extra) + "\n\nReply in the same "
                               "shape: RULE: ... and the complete corrected program in one ```python block."})
        w.feedback = []
        w.calls += 1
        w.path.append("llm")
        if think:
            self.c["think_calls"] += 1
        text = self._chat(w.messages, purpose="carc_derive_think" if think else "carc_derive", think=think,
                          max_tokens=self.think_max_tokens if think else self.max_tokens)
        program = extract_program(text)
        w.messages.append({"role": "assistant", "content": text or "(no reply: the answer was cut off)"})
        if program is None:
            w.fits_failed += 1
            w.feedback.append("Your reply held no program. Reply with RULE: ... and one ```python block that defines "
                              "transform(grid).")
            return
        cand = {"program": program, "lib": w.lib, "desc": extract_rule(text), "origin": "derived"}
        self._evaluate(w, cand, test_input)
        w.cands.append(cand)
        if cand["passed"] == len(w.demos):
            if cand["out"] is None:
                w.fits_failed += 1
                w.feedback.append(f"Your program reproduces the examples but fails on the further input: "
                                  f"{cand['out_err']}. The rule must cover that input too.")
            elif json.dumps(cand["out"]) in w.wrong:
                w.fits_failed += 1
                w.feedback.append("Your program reproduces the examples, but the output it gives for the further input "
                                  "has already been judged WRONG. The rule you inferred is not the rule: find another "
                                  "reading of the examples that also explains them.")
            else:
                w.verified = cand
            return
        w.fits_failed += 1
        k = first_failure(cand, w.demos)
        w.feedback.append(f"Your program was run on all {len(w.demos)} examples and reproduces {cand['passed']} of "
                          f"them. " + diff_report(w.labels.get(k, 0), *cand["results"][k], w.demos[k]))

    # ------------------------------------------------------------------ observe
    def observe(self, obs: Any, action: Any, feedback: Any) -> None:
        w = self._work.get(obs.step)
        if w is None:
            return
        kind = type(feedback).__name__
        if kind == "DemosFeedback":
            pairs = [[p.input, p.output] for p in (feedback.pairs or [])]
            if feedback.refused or not pairs:
                w.no_more = True
                w.need = len(w.demos)
                return
            w.demos += pairs
            w.bought += pairs
            w.fits_failed = 0
            for c in w.cands:                                # every candidate is stale against the new example
                c["n"] = -1
            v, w.rejected = w.rejected, None
            if v is not None and w.messages:
                # the program whose answer was judged wrong, on the new example (free): tell the model which it is
                res = self._run([self._source(v["lib"], v["program"])], [p[0] for p in pairs])[0]
                bad = [i for i, ((g, e), p) in enumerate(zip(res, pairs)) if e is not None or g != p[1]]
                if not bad:
                    w.feedback.append("Your program ALSO reproduces the further example below, yet its output for the "
                                      "further input was judged WRONG: the rule is still not right for that input.")
                else:
                    w.labels[len(w.demos) - len(pairs) + bad[0]] = lab = max(w.labels.values(), default=0) + 1
                    w.n_told = max(w.n_told, 0)
                    w.feedback.append("Your program does NOT reproduce a further example of the rule (shown below as "
                                      f"example {lab}). " + diff_report(lab, *res[bad[0]], pairs[bad[0]]))
        elif kind == "SubmitFeedback":
            cand, w.pending = w.pending, None
            stored = cand is not None and cand.get("origin") == "stored"
            if feedback.correct:
                w.solved, w.solved_by = True, cand
                if stored:
                    w.reuse = "hit"
                    self.c["reuse_hits"] += 1
                elif cand is not None and str(cand.get("origin", "")).startswith("transfer:"):
                    self.c["transfer_hits"] += 1
                return
            w.wrong_submits += 1
            if cand is not None and cand.get("out") is not None:
                w.wrong.add(json.dumps(cand["out"]))
            if stored:
                w.reuse = "miss"
                self.c["reuse_misses"] += 1
                cand["origin"] = "stored_old"
                w.old = cand
                w.path.append("reuse_miss")
            elif cand is w.verified and cand is not None:
                w.feedback.append("Your program reproduces every example, but the output it gave for the further input "
                                  "was judged WRONG.")
                w.rejected = cand
            w.verified = None
            w.need = len(w.demos) + 1                        # the counter-example the examples so far could not give

    # ------------------------------------------------------------------ end of round: the only place state changes
    def end_round(self) -> None:
        works, self._work = list(self._work.values()), {}
        if self.frozen or not self.use_skills:
            for w in works:
                self._emit(w)
            return
        st = self.stores
        for w in sorted(works, key=lambda x: x.step):
            st.state["t"] += 1
            if w.bought:
                st.add_demos(w.task, w.bought)
            if w.reuse in ("hit", "miss"):
                st.record_use(w.task, w.reuse == "hit")
            elif w.reuse == "error" and st.skill(w.task):
                st.record_use(w.task, False)
            by = w.solved_by
            new = None
            if w.solved and by is not None and by.get("origin") == "stored_old" and st.skill(w.task):
                st.revive(w.task, len(w.demos))              # it held on the new examples and on this instance
            elif w.solved and by is not None and by.get("origin") != "stored" and by["passed"] == len(w.demos):
                st.put_skill(w.task, program=by["program"], lib=by["lib"], desc=by.get("desc") or "",
                             n_demos=len(w.demos), origin=by.get("origin", "derived"))
                self.c["programs_verified"] += 1
                new = by
            learned = None
            if new is not None and self.learn_knowledge and by.get("origin") == "derived":
                try:
                    learned = self._consolidate(w, by)
                except Exception as e:  # noqa: BLE001  -- a failed learning call must not lose the round
                    if type(e).__name__ == "BudgetExceeded":
                        raise
                    learned = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
            self._emit(w, learned)

    def _consolidate(self, w: _Work, by: dict[str, Any]) -> dict[str, Any]:
        st = self.stores
        kn = st.render_knowledge() or "(empty)"
        user = (f"RULE of the task: {by.get('desc') or '(not stated)'}\n\nVERIFIED PROGRAM:\n```python\n"
                f"{_clip(by['program'], 150)}\n```\n\nCURRENT LIBRARY:\n{kn}")
        text = self._chat([{"role": "system", "content": SYSTEM_LEARN}, {"role": "user", "content": user}],
                          purpose="carc_learn", think=self.learner_think, max_tokens=self.learner_max_tokens,
                          json_mode=True)
        try:
            obj = json.loads(text[text.find("{"): text.rfind("}") + 1])
        except ValueError:
            return {"error": "unreadable"}
        out: dict[str, Any] = {"concept": False, "helpers_proposed": 0, "helpers_admitted": 0}
        concept = obj.get("concept") or {}
        if isinstance(concept, dict) and concept.get("name") and concept.get("text"):
            st.put_concept(str(concept["name"]), str(concept["text"]))
            out["concept"] = True
        helpers = [h for h in (obj.get("helpers") or []) if isinstance(h, dict)][:2]
        out["helpers_proposed"] = len(helpers)
        program = extract_program(str(obj.get("program") or "")) or ""
        good = [h for h in helpers if st.check_helper(str(h.get("name")), str(h.get("code") or "")) is None
                and str(h.get("name")) not in st.state["knowledge"]["helpers"]]
        if not program or "def transform" not in program:
            self.c["helpers_rejected"] += len(helpers)
            return out
        used = [h for h in good if re.search(rf"\b{re.escape(h['name'])}\s*\(", program)]
        uses_old = any(re.search(rf"\b{re.escape(n)}\s*\(", program) for n in st.state["knowledge"]["helpers"])
        if not used and not uses_old:
            self.c["helpers_rejected"] += len(helpers)
            return out
        demos = st.demos(w.task)
        lib = "\n\n".join(x for x in [st.lib_source()] + [str(h["code"]).rstrip() for h in used] if x)
        res = self._run([self._source(lib, program)], [p[0] for p in demos])[0]
        if demos and all(err is None and got == p[1] for (got, err), p in zip(res, demos)):
            for h in used:
                if st.put_helper(str(h["name"]), str(h["code"]), str(h.get("doc") or ""), w.task):
                    out["helpers_admitted"] += 1
                    self.c["helpers_admitted"] += 1
            sk = st.skill(w.task)
            sk["program"], sk["lib"] = program, st.lib_source()   # the stored skill now calls the library
            out["rewritten"] = True
        self.c["helpers_rejected"] += len(helpers) - out["helpers_admitted"]
        return out

    def _emit(self, w: _Work, learned: dict[str, Any] | None = None) -> None:
        if self._log is None:
            return
        by = w.solved_by or {}
        self._log({"step": w.step, "task": w.task, "solved": w.solved, "path": w.path, "reuse": w.reuse,
                   "calls": w.calls, "bought": len(w.bought), "cached": w.n_cached, "wrong": w.wrong_submits,
                   "gave_up": w.gave_up, "solved_by": by.get("origin"), "solved_passed": by.get("passed"),
                   "n_demos": len(w.demos), "cands": [[c.get("origin"), c.get("passed"), c.get("n")] for c in w.cands],
                   "learned": learned})


def _clip(code: str, lines: int) -> str:
    rows = code.rstrip().splitlines()
    return "\n".join(rows[:lines] + (["    # ... (cut)"] if len(rows) > lines else []))


class FakeLLM:
    """No model: answers every derivation with a fixed program (for plumbing tests; costs nothing)."""

    provider, model, thinking = "fake", "fake", False

    def __init__(self, program: str = "def transform(grid):\n    return [row[:] for row in grid]") -> None:
        self.program = program

    def chat(self, messages: list[dict[str, str]], **kw: Any) -> Any:
        from types import SimpleNamespace as NS
        text = ('{"concept": {"name": "copy", "text": "the output equals the input"}, "helpers": [], "program": ""}'
                if kw.get("json_mode") else f"RULE: fake\n```python\n{self.program}\n```")
        return NS(text=text, raw={"choices": [{"finish_reason": "stop"}]},
                  usage=NS(prompt_tokens=10, completion_tokens=10, reasoning_tokens=0, cost_usd=0.0))


__all__ = ["SWMCarcLearner", "FakeLLM", "extract_program", "extract_rule", "render", "valid_grid"]
