"""Continual-ARC learner, second design: experience as a test SUITE, counterexample-guided derivation, an ENSEMBLE
of consistent programs per task (ported from ``swm2.synth``; see results/swm3/synth/RESULTS.md).

Persistent state (``swm2.carc.stores.CarcStores``; starts EMPTY, nothing about any task family is in the prompts):

  * the SUITE of a task: every example pair seen for it (bought demonstrations, and inputs whose submitted output the
    environment confirmed) plus negative constraints (an answer judged wrong for an input must not be returned);
  * the ENSEMBLE of a task: up to K programs ``transform(grid)``, derived in independent conversations (each shown the
    examples in another order), every one consistent with the whole suite. Nothing unverified is stored: a task whose
    instance was solved by a fallback answer gets a derivation against its suite (now one confirmed pair larger) at
    the round's end, and is marked ``unsolved`` when that fails too;
  * knowledge that is not tied to a task: helpers abstracted from verified programs (admitted only when the program
    rewritten to call them still passes its suite) and one-line concepts, shown to the proposer on later tasks.

One instance (an example costs 1, a wrong answer 1, an unsolved instance the whole budget):

  1. run every stored member on the suite and on the new input (sandbox, free). ``live`` = consistent members with a
     valid output that is not marked wrong.
  2. at least ``min_agree`` live members and ALL return the same output -> submit it (no purchase).
     they SPLIT -> the task is under-determined by its suite: buy ONE example, re-filter, repeat.
     fewer than ``min_agree`` live -> a derivation WAVE: every slot without a live member gets one model call (a new
     conversation, or the continuation of its own with the failing cases as cell diffs), in parallel.
  3. a wrong answer becomes a negative constraint (every member that returns it is no longer consistent), ONE example
     is bought and the members are repaired.
  4. out of model calls: the plurality answer of the live members; with none, the outputs of the best partial
     programs (an unsolved instance costs the same whatever was tried); then give up.

A reply cut off at its token limit before any program is repeated ONCE as a forced continuation: reasoning off
where the client can (``no_thinking_extra``), told to write the program now.

What the learner carries changes ONLY in ``end_round``. ``learn=False``: ``end_round`` writes nothing (the frozen
tests, and the reset reference, whose state is wiped before every instance anyway).

Generated code runs only through ``swm2.carc.sandbox.run_programs`` (namespace sandbox; no fallback).
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .learner import SYSTEM_LEARN, _clip, extract_program, extract_rule, render, shape, show_pair
from .sandbox import run_programs
from .stores import CarcStores, features

SYSTEM = """You write small Python programs. A hidden rule maps an input grid to an output grid. A grid is a list \
of rows, each row a list of integers 0-9, shown here one row per line with the digits run together. You are shown \
example pairs of ONE rule and one further input whose output is not known. Write `def transform(grid)` that returns \
the output grid for ANY input of this rule. The program is run on every known example of the rule (there may be more \
than are shown) and on the further input; where it fails you are told exactly which cells differ and you correct it.

- Only the Python standard library. No printing, no files, no randomness. Return a new list of lists of ints.
- Compute the output from the input by the general rule. Never write an example's output into the program.
- The rule must explain every example, and must make sense for the further input too (its size and content may \
differ from the examples).
- When a section HELPERS is shown, those functions are already defined when your program runs.
- Keep the analysis short; the program is what counts.

Reply in exactly this shape and nothing after it:
RULE: <one or two sentences stating the rule in general terms>
```python
def transform(grid):
    ...
```"""

FORCE = ("Your reply was cut off before any program. Write it NOW, without further analysis: one line RULE: ... and "
         "then the complete program in one ```python block that defines transform(grid).")

_TRANSIENT = re.compile(r"HTTP (?:408|429|5\d\d)|timed? ?out|Connection|URLError|failed after|overload|IncompleteRead|"
                        r"RemoteDisconnected|reset by peer|EOF occurred|JSONDecodeError|refus|rate.?limit|"
                        r"InternalServerError|APIStatusError|APIConnectionError", re.I)
SHOW_MAX = 5            # example pairs in a first message
FAIL_SHOWN = 3          # failing cases detailed in one repair message
MEMBER_ROUNDS = 4       # model replies in one conversation before the slot starts a new one


def key(grid: Any) -> str:
    return json.dumps(grid)


def cell_diff(label: str, got: Any, err: str | None, want: Any) -> str:
    """What a program did on one example, as the cells that differ."""
    if err is not None:
        return f"On {label} the program failed: {err}"
    if len(got) != len(want) or len(got[0]) != len(want[0]):
        return (f"On {label} the program returned a {shape(got)} grid; the expected output is {shape(want)}. The "
                f"program's output:\n{render(got)}")
    bad = [(r, c) for r in range(len(want)) for c in range(len(want[0])) if got[r][c] != want[r][c]]
    cells = "; ".join(f"row {r} col {c}: got {got[r][c]}, expected {want[r][c]}" for r, c in bad[:16])
    return (f"On {label} the program's output differs from the expected output in {len(bad)} of "
            f"{len(want) * len(want[0])} cells (0-indexed; {cells}{' ...' if len(bad) > 16 else ''}). The program's "
            f"output:\n{render(got)}")


class _Work:
    """The working state of one open instance (never shared with another instance; discarded at the round's end)."""

    def __init__(self, task: str, step: int, test_input: Any) -> None:
        self.task, self.step, self.input = task, step, test_input
        self.pos: list[list[Any]] = []          # the task's example pairs: stored ones, then those bought here
        self.neg: list[list[Any]] = []          # stored (input, wrong answer) constraints
        self.n_stored = 0
        self.bought: list[list[Any]] = []
        self.no_more = False
        self.buy_due = False
        self.slots: list[dict[str, Any] | None] = []
        self.extra: list[dict[str, Any]] = []   # every other program evaluated here (replaced members, transfers)
        self.dirty = True
        self.calls = 0
        self.waves = 0
        self.lone_waves = 0
        self.esc_used = 0
        self.esc_trigger: str | None = None
        self.wrong_cons = 0                     # wrong answers submitted from suite-consistent programs
        self.split_buys = 0
        self.dry_total = 0
        self.dry_waves = 0                      # waves since the last purchase that ended with no live member
        self.forced = 0
        self.wrong: set[str] = set()
        self.pending: dict[str, Any] | None = None
        self.submits: list[dict[str, Any]] = []
        self.splits = 0
        self.stored_at_open = 0
        self.live_at_open = 0
        self.status_at_open: str | None = None
        self.transfer_tried = False
        self.solved = False
        self.answer: Any = None
        self.gave_up = False
        self.fallback_i = 0
        self.path: list[str] = []
        self.lib = ""

    def members(self) -> list[dict[str, Any]]:
        return [m for m in self.slots if m is not None]


class EnsembleCarcLearner:
    concurrent_users = False

    def __init__(self, llm: Any, *, k: int = 5, min_agree: int = 3, max_calls: int = 24, max_buy: int = 5,
                 first_demos: int = 2, max_tokens: int = 16000, force_max_tokens: int = 8000,
                 posthoc_calls: int = 6, parallel: int = 5, learn: bool = True, learn_knowledge: bool = True,
                 use_knowledge: bool = True, learner_max_tokens: int = 8000, knowledge_budget: int = 1500,
                 escalate_effort: str = "", split_rule: str = "buy", strong_llm: Any = None, esc_after: int = 2,
                 esc_calls: int = 3, esc_per_task: int = 2, strong_max_tokens: int = 12000, esc_wrong: int = 2,
                 esc_split: int = 2, state: dict[str, Any] | None = None, restore_on_reset: bool = False,
                 log: Any = None) -> None:
        self.llm = llm
        # after a wave that left no consistent program, the instance's later waves ask for this reasoning effort
        # (and twice the token room), where the client has an ``effort`` setting
        self.escalate_effort = str(escalate_effort or "")
        # what a split of the live members does: "buy" = always buy one example; "majority" = when more than half
        # of at least ``min_agree`` live members agree, submit their answer (a wrong answer costs what an example
        # costs, only when wrong, and the verdict on THIS input separates the members for certain), else buy
        self.split_rule = str(split_rule)
        # ESCALATED DERIVATION: when ``esc_after`` waves of the ordinary proposer have left the instance without any
        # consistent program, a stronger proposer (``strong_llm``) gets one conversation of at most ``esc_calls``
        # replies on the same suite, checked by the same sandbox runs. Its consistent program counts as agreement
        # on its own and is stored like any member (slot ``k``). A task is escalated in at most ``esc_per_task``
        # instances of a stream. When the strong proposer's spend cap is reached, escalation stops for the run.
        self.strong_llm, self.esc_after, self.esc_calls = strong_llm, int(esc_after), int(esc_calls)
        self.esc_per_task, self.strong_max_tokens = int(esc_per_task), int(strong_max_tokens)
        self.esc_wrong, self.esc_split = int(esc_wrong), int(esc_split)
        self.strong_off: str | None = None
        self._base_effort = getattr(llm, "effort", None)
        self.k, self.min_agree = max(1, int(k)), max(1, min(int(min_agree), int(k)))
        self.max_calls, self.max_buy, self.first_demos = int(max_calls), int(max_buy), int(first_demos)
        self.max_tokens, self.force_max_tokens = int(max_tokens), int(force_max_tokens)
        self.posthoc_calls, self.parallel = int(posthoc_calls), max(1, int(parallel))
        self.learn, self.learn_knowledge, self.use_knowledge = bool(learn), bool(learn_knowledge), bool(use_knowledge)
        self.learner_max_tokens, self.knowledge_budget = int(learner_max_tokens), int(knowledge_budget)
        self._initial = state
        self.restore_on_reset = bool(restore_on_reset)
        self.stores = CarcStores(state, knowledge_budget=self.knowledge_budget)
        self._work: dict[int, _Work] = {}
        self._log = log
        self._lock = threading.Lock()
        self.c: dict[str, float] = {k_: 0 for k_ in (
            "llm_calls", "learner_calls", "posthoc_calls", "prompt_tokens", "completion_tokens", "reasoning_tokens",
            "cost_usd", "sandbox_runs", "reuse_tries", "reuse_hits", "reuse_misses", "transfer_hits",
            "programs_verified", "fallback_submits", "helpers_admitted", "helpers_rejected", "llm_errors",
            "truncated", "forced", "forced_with_program", "no_program", "waves", "hard_waves", "splits", "strong_calls",
            "strong_cost_usd", "strong_tokens", "strong_truncated", "esc_instances", "esc_ok",
            "esc_no_program", "esc_wrong_consistent", "esc_split", "posthoc_ok",
            "posthoc_failed")}

    # ------------------------------------------------------------------ benchmark interface: state
    def reset(self) -> None:
        self.stores = CarcStores(self._initial if self.restore_on_reset else None,
                                 knowledge_budget=self.knowledge_budget)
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

    # ------------------------------------------------------------------ model
    def _chat_once(self, messages: list[dict[str, str]], *, purpose: str, max_tokens: int, quiet: bool = False,
                   json_mode: bool = False, llm: Any = None) -> tuple[str, bool]:
        """-> (reply text, whether the reply stopped at its token limit). Retries transient failures and refusals
        with the SAME request; a persistent failure raises (the run stops at the last whole round and is resumed)."""
        kw: dict[str, Any] = {"purpose": purpose, "max_tokens": max_tokens, "meta": {"bench": "carc"}}
        if json_mode:
            kw["json_mode"] = True
        strong = llm is not None and llm is not self.llm
        llm = llm or self.llm
        if quiet:
            extra = getattr(llm, "no_thinking_extra", lambda: {})()
            if extra:
                kw["extra"] = extra
        last: Exception | None = None
        for attempt in range(5):
            try:
                res = llm.chat(messages, **kw)
                break
            except Exception as e:  # noqa: BLE001
                if type(e).__name__ == "BudgetExceeded" or not _TRANSIENT.search(f"{type(e).__name__} {e}"):
                    raise
                last = e
                with self._lock:
                    self.c["llm_errors"] += 1
                time.sleep(6 * 2 ** attempt)
        else:
            raise RuntimeError(f"model call failed: {last}")
        u = res.usage
        fin = ((res.raw.get("choices") or [{}])[0].get("finish_reason")) or ""
        cut = fin in ("length", "max_tokens")
        if strong:
            with self._lock:
                self.c["strong_calls"] += 1
                self.c["strong_cost_usd"] += u.cost_usd
                self.c["strong_tokens"] += u.prompt_tokens + u.completion_tokens
                self.c["strong_truncated"] += int(cut)
            return res.text or "", cut
        with self._lock:
            self.c["learner_calls" if purpose == "carc_learn" else "llm_calls"] += 1
            self.c["prompt_tokens"] += u.prompt_tokens
            self.c["completion_tokens"] += u.completion_tokens
            self.c["reasoning_tokens"] += getattr(u, "reasoning_tokens", 0)
            self.c["cost_usd"] += u.cost_usd
            if cut:
                self.c["truncated"] += 1
        return res.text or "", cut

    def _propose(self, messages: list[dict[str, str]], purpose: str, room: int = 1) -> tuple[str, int, bool]:
        """One proposal -> (reply, model calls used, forced). A reply cut off before any program is repeated once
        with reasoning off."""
        text, cut = self._chat_once(messages, purpose=purpose, max_tokens=self.max_tokens * room)
        if not cut or (extract_program(text) is not None and text.rstrip().endswith("```")):
            return text, 1, False
        with self._lock:
            self.c["forced"] += 1
        tail = (text or "").strip()[-3000:] or "(the reply was cut off before any text)"
        again = messages + [{"role": "assistant", "content": tail}, {"role": "user", "content": FORCE}]
        text2, _ = self._chat_once(again, purpose=purpose + "_forced", max_tokens=self.force_max_tokens, quiet=True)
        if extract_program(text2) is not None:
            with self._lock:
                self.c["forced_with_program"] += 1
        return text2, 2, True

    # ------------------------------------------------------------------ sandbox
    @staticmethod
    def _source(lib: str, program: str) -> str:
        return (lib + "\n\n" + program) if lib else program

    def _eval(self, w: _Work, members: list[dict[str, Any]]) -> None:
        """Run the programs on the whole suite and on the instance's input (one sandbox run); set ``ok``."""
        members = [m for m in members if m.get("program")]
        if not members:
            return
        grids = [p[0] for p in w.pos] + [p[0] for p in w.neg] + [w.input]
        self.c["sandbox_runs"] += 1
        res = run_programs([self._source(m.get("lib") or "", m["program"]) for m in members], grids)
        n, nn = len(w.pos), len(w.neg)
        for m, per in zip(members, res):
            m["results"] = per[:n]
            m["bad_pos"] = [i for i, ((g, e), p) in enumerate(zip(per[:n], w.pos)) if e is not None or g != p[1]]
            m["bad_neg"] = [i for i, ((g, e), p) in enumerate(zip(per[n:n + nn], w.neg)) if e is None and g == p[1]]
            m["passed"] = n - len(m["bad_pos"])
            m["out"], m["out_err"] = per[-1]
            m["ok"] = (not m["bad_pos"] and not m["bad_neg"] and m["out"] is not None and key(m["out"]) not in w.wrong
                       and n > 0)

    # ------------------------------------------------------------------ act
    def act(self, obs: Any) -> Any:
        from continual_arc.env import GiveUp, RequestDemos, Submit

        w = self._work.get(obs.step)
        if w is None:
            w = self._work[obs.step] = self._open(obs)
        while True:
            if w.dirty:
                self._eval(w, w.members() + w.extra)
                w.dirty = False
                if not w.path or w.path == ["open"]:
                    w.live_at_open = sum(1 for m in w.members() if m.get("ok"))
                    w.path.append("known" if w.live_at_open else ("stored_broken" if w.stored_at_open else "new"))
            live = [m for m in w.members() if m.get("ok")]
            can_buy = (not w.no_more and len(w.bought) < self.max_buy and obs.demo_requests_used < obs.demo_cap)
            calls_left = self.max_calls - w.calls
            if w.buy_due:
                w.buy_due = False
                if can_buy and (calls_left > 0 or len(live) > 1):   # an example nobody can use is not bought
                    w.path.append("buy")
                    return RequestDemos()
            if not live and len(w.pos) < self.first_demos and can_buy:
                w.path.append("buy")
                return RequestDemos()
            if not w.pos:
                w.gave_up = True
                return GiveUp()
            if not live and not w.transfer_tried and len(w.pos) >= 2 and self.use_knowledge:
                w.transfer_tried = True
                if self._try_transfer(w):
                    continue
            groups = Counter(key(m["out"]) for m in live)
            strong_m = next((m for m in live if m.get("origin") == "escalated"), None)
            if strong_m is not None and len(groups) > 1:     # the strong proposer's verified program decides a split
                return self._submit(w, strong_m, "escalated", live, groups)
            trig = self._esc_trigger(w, live, groups) if strong_m is None else None
            if trig is not None:
                if w.esc_trigger is None:
                    w.esc_trigger = trig
                    self.c["esc_" + trig] += 1
                self._strong_round(w)
                continue
            if live:
                top, top_n = groups.most_common(1)[0]
                pick = next(m for m in live if key(m["out"]) == top)
                strong_live = strong_m is not None
                if len(groups) == 1 and (len(live) >= self.min_agree or calls_left <= 0 or w.lone_waves >= 2
                                         or strong_live):
                    kind = ("unanimous" if len(live) >= self.min_agree else "escalated" if strong_live else "single")
                    return self._submit(w, pick, kind, live, groups)
                if len(groups) > 1:
                    if (self.split_rule == "majority" and len(live) >= self.min_agree and 2 * top_n > len(live)):
                        return self._submit(w, pick, "majority", live, groups)
                    if can_buy:                      # the split says the suite under-determines the task
                        w.splits += 1
                        w.split_buys += 1
                        self.c["splits"] += 1
                        w.path.append("split_buy")
                        return RequestDemos()
                    return self._submit(w, pick, "plurality", live, groups)
            if calls_left > 0:
                w.lone_waves += 1 if live else 0             # a lone consistent program waits two waves for a second
                self._wave(w, min(calls_left, self.k))
                if not any(m.get("ok") for m in w.members()):
                    w.dry_total += 1
                    w.dry_waves += 1
                    if w.dry_waves >= 2:
                        w.buy_due, w.dry_waves = True, 0
                else:
                    w.dry_waves = 0
                continue
            # out of model calls and nothing consistent: an unsolved instance costs the same whatever was tried
            ranked = sorted((m for m in w.members() + w.extra if m.get("out") is not None),
                            key=lambda m: -m.get("passed", 0))
            while w.fallback_i < len(ranked):
                m = ranked[w.fallback_i]
                w.fallback_i += 1
                if key(m["out"]) not in w.wrong:
                    self.c["fallback_submits"] += 1
                    return self._submit(w, m, "fallback", [], Counter())
            w.gave_up = True
            return GiveUp()

    def _esc_trigger(self, w: _Work, live: list[dict[str, Any]], groups: Counter) -> str | None:
        """Which rule hands this instance's derivation to the strong proposer now (None: none, or not available).
          no_program        ``esc_after`` waves have left no suite-consistent program;
          wrong_consistent  ``esc_wrong`` answers submitted from suite-consistent programs were judged wrong in this
                            instance (they are negative constraints of the suite by then);
          split             the live members still disagree after ``esc_split`` examples bought for their split."""
        if (self.strong_llm is None or self.strong_off is not None or w.esc_used >= self.esc_calls
                or not (w.esc_used > 0 or self.stores.state.get("esc", {}).get(w.task, 0) < self.esc_per_task)):
            return None
        if w.esc_trigger is not None:                        # the conversation is open: it goes on while nothing of
            return w.esc_trigger if (not live or len(groups) > 1 or w.esc_trigger == "wrong_consistent") else None
        if not live and w.dry_total >= self.esc_after:
            return "no_program"
        if w.wrong_cons >= self.esc_wrong:
            return "wrong_consistent"
        if len(groups) > 1 and w.split_buys >= self.esc_split:
            return "split"
        return None

    def _submit(self, w: _Work, m: dict[str, Any], kind: str, live: list[dict[str, Any]], groups: Counter) -> Any:
        from continual_arc.env import Submit
        w.pending = m
        w.submits.append({"kind": kind, "live": len(live), "groups": len(groups),
                          "top": groups.most_common(1)[0][1] if groups else 0, "calls": w.calls,
                          "bought": len(w.bought), "stored": bool(m.get("stored")), "correct": None})
        w.path.append("submit:" + kind)
        return Submit(m["out"])

    def _open(self, obs: Any) -> _Work:
        w = _Work(obs.task_id, obs.step, obs.input)
        st = self.stores
        w.pos, w.neg = st.demos(obs.task_id), st.negs(obs.task_id)
        w.n_stored = len(w.pos)
        w.lib = st.lib_source()
        w.status_at_open = st.state["status"].get(obs.task_id)
        stored = st.ensemble(obs.task_id)
        w.slots = [None] * (self.k + 1)                      # the last slot is the strong proposer's
        strong = [e for e in st.ensemble(obs.task_id) if e.get("origin") == "escalated"][:1]
        stored = [e for e in stored if e.get("origin") != "escalated"][:self.k]
        w.stored_at_open = len(stored) + len(strong)
        for i, e in [(self.k, e) for e in strong] + list(enumerate(stored)):
            w.slots[i] = {"program": e["program"], "lib": e.get("lib") or "", "desc": e.get("desc") or "",
                          "origin": e.get("origin") or "derived", "stored": True, "slot": i, "messages": None,
                          "rounds": 0, "shown": set()}
        w.path.append("open")
        if stored:
            self.c["reuse_tries"] += 1
        return w

    def _try_transfer(self, w: _Work) -> bool:
        """A verified program of ANOTHER task that already reproduces this task's suite (recognition by behaviour)."""
        skills = [(n, e) for n, e in self.stores.state["skills"].items() if n != w.task and e["status"] == "ok"][:40]
        if not skills:
            return False
        self.c["sandbox_runs"] += 1
        res = run_programs([self._source(e["lib"], e["program"]) for _, e in skills], [p[0] for p in w.pos])
        for (name, e), per in zip(skills, res):
            if all(err is None and got == p[1] for (got, err), p in zip(per, w.pos)):
                free = next((i for i, m in enumerate(w.slots[:self.k]) if m is None), None)
                if free is None:
                    return False
                m = {"program": e["program"], "lib": e["lib"], "desc": e["desc"], "origin": f"transfer:{name}",
                     "slot": free, "messages": None, "rounds": 0, "shown": set()}
                self._eval(w, [m])
                if m.get("ok"):
                    w.slots[free] = m
                    w.path.append("transfer")
                    return True
        return False

    # ------------------------------------------------------------------ derivation
    def _first_message(self, w: _Work, slot: int, old: dict[str, Any] | None) -> tuple[str, set[int]]:
        parts = []
        if self.use_knowledge:
            kn = self.stores.render_knowledge()
            if kn:
                parts.append(kn)
            rel = self.stores.related(features(w.pos), w.task)
            if rel and old is None:
                shown = "\n\n".join(f"[{e['desc']}]\n```python\n{_clip(e['program'], 70)}\n```" for _, e in rel)
                parts.append("VERIFIED PROGRAMS of earlier, DIFFERENT tasks whose examples looked most alike (their "
                             "rules are not this task's rule; reuse ideas or code only where they fit):\n\n" + shown)
        idx = list(range(len(w.pos)))
        if len(idx) > SHOW_MAX:                              # the newest, then the smallest; another window per slot
            new = idx[max(w.n_stored, len(idx) - 2):]
            rest = sorted((i for i in idx if i not in new), key=lambda i: len(w.pos[i][0]) * len(w.pos[i][0][0]))
            rest = rest[slot % len(rest):] + rest[:slot % len(rest)] if rest else rest
            idx = sorted(rest[:SHOW_MAX - len(new)] + new)
        rot = slot % len(idx)
        idx = idx[rot:] + idx[:rot]                          # each slot reads the examples in another order
        if slot % 2:
            idx = idx[::-1]
        parts.append("\n\n".join(show_pair(i + 1, w.pos[i]) for i in idx))
        if len(w.pos) > len(idx):
            parts.append(f"({len(w.pos) - len(idx)} more examples of the rule are known and are checked too.)")
        parts.append(f"Further input ({shape(w.input)}), output not known:\n{render(w.input)}")
        shown = set(idx)
        if old is not None and old.get("program"):
            parts.append("A program written earlier for this same rule (it reproduced the examples known then), which "
                         f"no longer holds:\n```python\n{_clip(old['program'], 140)}\n```\n"
                         + self._failures(w, old, shown))
        elif w.wrong:
            parts.append(f"{len(w.wrong)} answer(s) for the further input have already been judged WRONG; the obvious "
                         "reading of the examples may not be the rule.")
        return "\n\n".join(parts), shown

    def _failures(self, w: _Work, m: dict[str, Any], shown: set[int]) -> str:
        """Why ``m`` is not consistent with the suite, as text for its proposer (updates ``shown``)."""
        out = []
        bad = m.get("bad_pos") or []
        if bad:
            out.append(f"The program was run on all {len(w.pos)} known examples and reproduces "
                       f"{len(w.pos) - len(bad)} of them.")
        for i in bad[:FAIL_SHOWN]:
            got, err = m["results"][i]
            pre = ""
            if i not in shown:
                pre = "An example of the same rule:\n" + show_pair(i + 1, w.pos[i]) + "\n"
                shown.add(i)
            out.append(pre + cell_diff(f"example {i + 1}", got, err, w.pos[i][1]))
        if len(bad) > FAIL_SHOWN:
            out.append(f"(and it fails on {len(bad) - FAIL_SHOWN} more examples.)")
        fresh = [i for i in range(len(w.pos)) if i not in shown and i >= w.n_stored and i not in bad][:2]
        for i in fresh:
            shown.add(i)
            out.append("A further example of the same rule (the program reproduces it):\n" + show_pair(i + 1, w.pos[i]))
        for i in (m.get("bad_neg") or [])[:1]:
            out.append(f"For this earlier input of the same rule ({shape(w.neg[i][0])}):\n{render(w.neg[i][0])}\nthe "
                       f"program returns the grid below, which was judged WRONG:\n{render(w.neg[i][1])}")
        if not bad and m.get("out") is None and m.get("out_err"):
            out.append(f"The program reproduces the examples but fails on the further input: {m['out_err']}. The rule "
                       "must cover that input too.")
        elif not bad and m.get("out") is not None and key(m["out"]) in w.wrong:
            out.append("The program reproduces every example above, yet the output it gives for the further input was "
                       "judged WRONG:\n" + render(m["out"]) + "\nThe rule you inferred is not the rule: find another "
                       "reading that also explains the examples.")
        return "\n\n".join(out)

    def _wave(self, w: _Work, budget: int, purpose: str = "carc_derive") -> None:
        """One model call for every slot without a live member (at most ``budget``), in parallel; then one sandbox
        run for the new programs."""
        jobs: list[tuple[int, list[dict[str, str]], set[int], int]] = []
        for i in range(self.k):
            if len(jobs) >= budget:
                break
            m = w.slots[i]
            if m is not None and m.get("ok"):
                continue
            if m is not None and m.get("messages") and m["rounds"] < MEMBER_ROUNDS:
                shown = set(m["shown"])
                if m.get("program"):
                    note = self._failures(w, m, shown) or "The program is not consistent with the examples."
                else:
                    note = "Your reply held no program."
                msgs = m["messages"] + [{"role": "user", "content": note + "\n\nReply in the same shape: RULE: ... "
                                         "and the complete corrected program in one ```python block."}]
                jobs.append((i, msgs, shown, m["rounds"]))
            else:
                old = m if (m is not None and m.get("program")) else None
                content, shown = self._first_message(w, i, old)
                jobs.append((i, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
                             shown, 0))
        if not jobs:
            return
        w.waves += 1
        self.c["waves"] += 1
        hard = bool(self.escalate_effort) and w.dry_total >= 1 and hasattr(self.llm, "effort")
        w.path.append(f"wave{len(jobs)}{'H' if hard else ''}")
        room = 2 if hard else 1
        if hard:
            self.c["hard_waves"] += 1
            self.llm.effort = self.escalate_effort
            purpose += "_hard"
        try:
            if self.parallel > 1 and len(jobs) > 1:
                with ThreadPoolExecutor(max_workers=min(self.parallel, len(jobs))) as ex:
                    replies = list(ex.map(lambda j: self._propose(j[1], purpose, room), jobs))
            else:
                replies = [self._propose(j[1], purpose, room) for j in jobs]
        finally:
            if hard:
                self.llm.effort = self._base_effort
        fresh = []
        for (i, msgs, shown, rounds), (text, used, forced) in zip(jobs, replies):
            w.calls += used
            w.forced += int(forced)
            old = w.slots[i]
            if old is not None and old.get("program"):
                w.extra.append(old)
            program = extract_program(text)
            if program is None:
                self.c["no_program"] += 1
            m = {"program": program, "lib": w.lib, "desc": extract_rule(text), "origin": "derived", "slot": i,
                 "messages": msgs + [{"role": "assistant", "content": text.strip() or "(no reply)"}],
                 "rounds": rounds + 1, "shown": shown, "ok": False}
            w.slots[i] = m
            fresh.append(m)
        self._eval(w, fresh)

    def _strong_round(self, w: _Work) -> None:
        """One reply of the strong proposer in its own conversation (slot ``k``), checked like any other."""
        i = self.k
        m = w.slots[i]
        if m is not None and m.get("messages"):
            shown = set(m["shown"])
            note = (self._failures(w, m, shown) or "The program is not consistent with the examples.") \
                if m.get("program") else "Your reply held no program."
            msgs = m["messages"] + [{"role": "user", "content": note + "\n\nReply in the same shape: RULE: ... and "
                                     "the complete corrected program in one ```python block."}]
            rounds = m["rounds"]
        else:
            content, shown = self._first_message(w, i, m if (m is not None and m.get("program")) else None)
            msgs, rounds = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}], 0
        if w.esc_used == 0:
            self.c["esc_instances"] += 1
        w.esc_used += 1
        w.path.append("strong")
        try:
            text, _ = self._chat_once(msgs, purpose="carc_derive_strong", max_tokens=self.strong_max_tokens,
                                      llm=self.strong_llm)
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ != "BudgetExceeded":
                raise
            self.strong_off = str(e)[:160]               # its cap is reached: no escalation for the rest of the run
            w.path.append("strong_cap")
            return
        if m is not None and m.get("program"):
            w.extra.append(m)
        new = {"program": extract_program(text), "lib": w.lib, "desc": extract_rule(text), "origin": "escalated",
               "slot": i, "messages": msgs + [{"role": "assistant", "content": text.strip() or "(no reply)"}],
               "rounds": rounds + 1, "shown": shown, "ok": False}
        w.slots[i] = new
        self._eval(w, [new])
        if new.get("ok"):
            self.c["esc_ok"] += 1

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
                return
            w.pos += pairs
            w.bought += pairs
            w.dirty = True
        elif kind == "SubmitFeedback":
            m, w.pending = w.pending, None
            if w.submits:
                w.submits[-1]["correct"] = bool(feedback.correct)
            if feedback.correct:
                w.solved, w.answer = True, (m["out"] if m is not None else None)
                if m is not None and str(m.get("origin", "")).startswith("transfer:"):
                    self.c["transfer_hits"] += 1
                return
            if m is not None and m.get("out") is not None:
                w.wrong.add(key(m["out"]))
            if w.submits and w.submits[-1]["kind"] != "fallback":
                w.wrong_cons += 1
            w.dirty = True
            w.buy_due = True                                 # ONE example: the counter-example the suite lacked

    # ------------------------------------------------------------------ end of round: the only place state changes
    def end_round(self) -> None:
        works, self._work = list(self._work.values()), {}
        for w in sorted(works, key=lambda x: x.step):
            info: dict[str, Any] = {}
            if self.learn:
                try:
                    info = self._learn_from(w)
                except Exception as e:  # noqa: BLE001 -- a failed learning step must not lose the round
                    if type(e).__name__ == "BudgetExceeded":
                        raise
                    info = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
            self._emit(w, info)

    def _learn_from(self, w: _Work) -> dict[str, Any]:
        st = self.stores
        st.state["t"] += 1
        info: dict[str, Any] = {}
        first = w.submits[0] if w.submits else None
        if w.live_at_open and first is not None and first["stored"] and not first["calls"] and not first["bought"]:
            hit = bool(first["correct"])
            self.c["reuse_hits" if hit else "reuse_misses"] += 1
            st.record_use(w.task, hit)
            info["reuse"] = "hit" if hit else "miss"
        st.add_demos(w.task, w.bought + ([[w.input, w.answer]] if w.solved and w.answer is not None else []))
        if not w.solved and w.wrong:
            st.add_negs(w.task, [[w.input, json.loads(x)] for x in sorted(w.wrong)])
        # the members that are consistent with the suite as it now stands (one sandbox run)
        w2 = _Work(w.task, w.step, w.input)
        w2.pos, w2.neg, w2.wrong, w2.lib = st.demos(w.task), st.negs(w.task), set(w.wrong), st.lib_source()
        w2.n_stored = len(w2.pos)
        cands, seen = [], set()
        for m in w.members() + (w.extra if w.solved else []):
            if m.get("program") and m["program"] not in seen:
                seen.add(m["program"])
                cands.append(dict(m))
        self._eval(w2, cands)
        good = sorted((m for m in cands if m.get("ok")),
                      key=lambda m: (m.get("origin") != "escalated", not m.get("stored")))[:self.k + 1]
        if w.esc_used:
            esc = st.state.setdefault("esc", {})
            esc[w.task] = esc.get(w.task, 0) + 1
            info["esc"] = {"calls": w.esc_used, "ok": any(m.get("origin") == "escalated" for m in good)}
        had = bool(st.ensemble(w.task))
        if not good and w.solved and self.posthoc_calls > 0:
            # solved without a consistent program (a fallback answer, or the program broke on the confirmed pair):
            # derive against the suite, which now holds the confirmed pair; store only what passes all of it
            w2.slots = [None] * (self.k + 1)
            for i, m in enumerate(cands[:self.k]):
                w2.slots[i] = {**m, "slot": i, "messages": None, "rounds": 0, "shown": set(), "stored": False}
            before = self.c["llm_calls"]
            while w2.calls < self.posthoc_calls and not any(m.get("ok") for m in w2.members()):
                self._wave(w2, min(self.k, self.posthoc_calls - w2.calls), purpose="carc_posthoc")
            self.c["posthoc_calls"] += self.c["llm_calls"] - before
            good = [m for m in w2.members() if m.get("ok")]
            self.c["posthoc_ok" if good else "posthoc_failed"] += 1
            info["posthoc"] = {"calls": w2.calls, "ok": len(good)}
        if good:
            st.put_ensemble(w.task, good, n_demos=len(w2.pos))
            info["stored"] = len(good)
            new = [m for m in good if not m.get("stored")]
            if new:
                self.c["programs_verified"] += len(new)
            if w.solved and not had and self.learn_knowledge and new and good[0].get("origin") in ("derived", "escalated"):
                info["learned"] = self._consolidate(w.task, good[0])
        elif w.solved or had or w.task not in st.state["status"]:
            st.put_ensemble(w.task, [], n_demos=len(w2.pos))  # nothing verified: the task is marked unsolved
            info["stored"] = 0
        return info

    def _consolidate(self, task: str, by: dict[str, Any]) -> dict[str, Any]:
        st = self.stores
        kn = st.render_knowledge() or "(empty)"
        user = (f"RULE of the task: {by.get('desc') or '(not stated)'}\n\nVERIFIED PROGRAM:\n```python\n"
                f"{_clip(by['program'], 150)}\n```\n\nCURRENT LIBRARY:\n{kn}")
        text, _ = self._chat_once([{"role": "system", "content": SYSTEM_LEARN}, {"role": "user", "content": user}],
                                  purpose="carc_learn", max_tokens=self.learner_max_tokens, json_mode=True)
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
        demos, negs = st.demos(task), st.negs(task)
        lib = "\n\n".join(x for x in [st.lib_source()] + [str(h["code"]).rstrip() for h in used] if x)
        self.c["sandbox_runs"] += 1
        res = run_programs([self._source(lib, program)], [p[0] for p in demos] + [p[0] for p in negs])[0]
        ok = bool(demos) and all(err is None and got == p[1] for (got, err), p in zip(res, demos)) and not any(
            err is None and got == p[1] for (got, err), p in zip(res[len(demos):], negs))
        if ok:
            for h in used:
                if st.put_helper(str(h["name"]), str(h["code"]), str(h.get("doc") or ""), task):
                    out["helpers_admitted"] += 1
                    self.c["helpers_admitted"] += 1
            ens = st.ensemble(task)
            ens[0] = {**ens[0], "program": program, "lib": st.lib_source()}   # the member now calls the library
            st.put_ensemble(task, ens, n_demos=len(demos))
            out["rewritten"] = True
        self.c["helpers_rejected"] += len(helpers) - out["helpers_admitted"]
        return out

    def _emit(self, w: _Work, info: dict[str, Any]) -> None:
        if self._log is None:
            return
        self._log({"step": w.step, "task": w.task, "solved": w.solved, "path": w.path, "calls": w.calls,
                   "waves": w.waves, "forced": w.forced, "esc_used": w.esc_used, "esc_trigger": w.esc_trigger,
                   "esc_live": any(m.get("origin") == "escalated" and m.get("ok") for m in w.members()), "bought": len(w.bought), "splits": w.splits,
                   "n_pos_open": w.n_stored, "n_pos": len(w.pos), "wrong": len(w.wrong), "gave_up": w.gave_up,
                   "stored_at_open": w.stored_at_open, "live_at_open": w.live_at_open,
                   "status_at_open": w.status_at_open, "submits": w.submits,
                   "members": [[m.get("origin"), m.get("passed"), bool(m.get("ok")), m.get("rounds")]
                               for m in w.members()], **info})


__all__ = ["EnsembleCarcLearner"]
