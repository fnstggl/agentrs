"""``Controller``: the adaptive utilization controller (runtime plugin; ``SWMConfig.controller``).

It REPLACES the static knowledge package, the experience briefing and the map brief / tool: at task start
(``brief``) and -- with ``SWMConfig.online_context`` -- at every later decision boundary (``before_turn``) it
resolves knowledge from the persistent snapshot plus the task-local overlay, selects the smallest useful subset
(``swm2.control.select``) and injects it compiled per kind. Selecting nothing is normal: ``brief`` then returns ""
and no tool is offered, so the executor prompt is the plain agent's.

Decision boundaries after task start admit only items whose situation changed: a trigger fired (a pitfall's
operation just failed or is the next step of the plan being followed; the executor acted against an overlay fact),
an item of the same kind was withdrawn (its slot is free), or a predicate that was UNKNOWN resolved. So a turn in
which nothing changed injects nothing.

Fallback: a shown item is withdrawn -- silently -- when one of its preconditions turns FALSE, when the executor
deviates from a shown plan and gets an error, or when a step of the plan fails twice. A withdrawn item is never
repeated (no reminders, no re-selection).

Outcome linkage uses ACTIONS only (``_outcome``): followed / ignored / unassessed per shown item, then the episode's
verified score (``finish``). Everything is appended to ``<root>/control/utilization.jsonl`` at ``finish`` -- one
``decision`` record per decision point, one ``outcome`` record per shown item, one ``overlay`` record per overlay
entry, one ``episode`` record -- so an interrupted task writes nothing."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable

from swm2.knowledge.schema import Entry, Scope, approx_tokens
from swm2.runtime.loop import BasePlugin, ToolResult, ToolSpec

from .candidates import (FALSE, Candidate, LexIndex, Pred, add_source_instructions, evaluate, hint_candidate,
                         never_reason, overlay_candidates, repo_candidates, show_key, skill_candidates, smap_candidates,
                         trajectory_candidates)
from .config import ControlConfig
from .events import ActionExecuted, EventBus, PredictionFailed, TransitionObserved
from .overlay import PROMOTABLE, FastLearner, TaskState, default_keyer
from .select import Decision, Scored, decide
from .sources import load_raws, source_hint, source_kind
from .utility import UtilityStore

BRIEF_HEAD = "=== Selected from earlier runs for this task ==="
RECALL_DESCRIPTION = ("Look up what earlier runs learned that fits a question (worked plans, pitfalls and their "
                      "fixes, routes, rules). Use it only when you are stuck; routine context is given to you.")
LOG_NAME = "utilization.jsonl"
_COMPLETION = ("open", "not_done", "no_write_yet")  # predicates that turn FALSE because the work got done


class Shown:
    def __init__(self, cand: Candidate, decision: int, channel: str, position: int, tokens: int, action_index: int,
                 turn: int, score: float) -> None:
        self.cand = cand
        self.decision, self.channel, self.position, self.tokens = decision, channel, position, tokens
        self.action_index, self.turn, self.score = action_index, turn, score
        self.matched: list[int] = []      # indices of the actions that matched it
        self.matched_steps: list[int] = []  # plans: which plan steps those actions were
        self.progress = 0                 # plans: number of steps matched in order
        self.step_failures = 0
        self.withdrawn: dict[str, Any] | None = None
        self.completed = False
        self.reminders = 0


class Controller(BasePlugin):
    name = "controller"

    def __init__(self, root: str | Path, repo: Any = None, scope: str = "", *, cfg: ControlConfig | None = None,
                 keyer: Callable[..., Any] | None = None, is_read: Callable[[str], bool] | None = None,
                 context: dict[str, Any] | None = None, now_t: int | None = None, smap_plugin: Any = None,
                 episode: str | None = None, env_name: str = "env", env_tools: Any = (),
                 trace: dict[str, Any] | None = None, predictor: Callable[..., Any] | None = None,
                 skill_tools: Any = (), online: bool = True) -> None:
        self.root = Path(root)
        self.repo = repo
        self.scope = scope
        self.cfg = cfg or ControlConfig()
        self.keyer = keyer or default_keyer
        self.is_read = is_read
        self.context = dict(context or {})
        self.now_t = now_t
        self.smap_plugin = smap_plugin
        self.episode = episode
        self.env_name = env_name
        self.env_tools = list(env_tools or ())
        self.trace = trace if trace is not None else {}
        self.predictor = predictor
        self.skill_tools = list(skill_tools or ())
        self.online = online
        self.bus = EventBus()
        self.utility = UtilityStore(self.root, min_n=self.cfg.utility_min_n, reference=self.cfg.utility_reference,
                                    priors=self.cfg.utility_prior, strength=self.cfg.utility_strength)
        self.state = TaskState()
        self.pool: list[Candidate] = []
        self.decoys: list[Candidate] = []
        self.lex: LexIndex | None = None
        self.known_services: set[str] = set()
        self.decisions: list[Decision] = []
        self.shown: dict[str, Shown] = {}
        self.withdrawn: dict[str, str] = {}
        self.head: str | None = None
        self.tokens_injected = 0
        self.free_slots: dict[str, int] = {}
        self._prev: dict[str, tuple[str, tuple]] = {}
        self._reminders: list[str] = []
        self._last_event: ActionExecuted | None = None
        self._overlay_marks: set[tuple[str, str]] = set()
        self._tool_offered = False
        self._pool_skips: dict[str, int] = {}
        self._finished = False
        self._raws: list[dict[str, Any]] = []
        self._payloads: list[dict[str, Any]] = []
        self.decoy_log: list[dict[str, Any]] = []
        self.bus.subscribe(ActionExecuted, self._remember)
        self.bus.subscribe(TransitionObserved, self._on_transition)

    # ================================================================================== snapshot
    def _annotate(self, key: str) -> str:
        fields = sorted(e.subject["field"] for e in self.state.overlay.of_kind("requires_field")
                        if e.subject.get("op") == key)
        return f" [here: needs {', '.join(fields)}]" if fields else ""

    def _build_pool(self, task: Any) -> None:
        cfg = self.cfg
        kinds = set(cfg.active_kinds())
        quarantined = self.utility.quarantined()
        pool: list[Candidate] = []
        payloads: list[dict[str, Any]] = []
        if self.repo is not None:
            try:
                self.head = self.repo.head
            except Exception:  # noqa: BLE001
                self.head = None
            inside, outside, skips = repo_candidates(
                self.repo.view, self.scope, context=self.context, now_t=self.now_t, quarantined=quarantined,
                cfg=cfg, annotate=self._annotate, keep_out_of_scope=60 if cfg.decoy else 0)
            pool += inside
            self.decoys = outside
            self._pool_skips = skips
            payloads = [c.meta["payload"] for c in inside if c.kind == "procedure" and "payload" in c.meta
                        and not c.never]
        smap = None
        if "map_route" in kinds or "pitfall" in kinds:
            try:
                if self.smap_plugin is not None and getattr(self.smap_plugin, "view", None) is not None:
                    smap = self.smap_plugin.view.copy()   # the persistent map as of task start
                elif (self.root / "smap" / "map.json").exists():
                    from swm2.smap.store import SMapStore  # noqa: PLC0415
                    smap = SMapStore(self.root / "smap").load()
            except Exception as ex:  # noqa: BLE001 -- an unreadable map means no map items
                self.trace["smap_error"] = f"{type(ex).__name__}: {ex}"[:200]
            if smap is not None:
                pool += smap_candidates(smap, cfg)
        instr = str(getattr(task, "instruction", ""))
        raws: list[dict[str, Any]] = []
        if payloads or (cfg.policy_sources and "source_hint" in kinds) or "trajectory" in kinds:
            raws = load_raws(self.root)
        own = self.context.get("episode")
        self.trace["instruction_matched"] = add_source_instructions(
            pool, {str(r.get("episode_id")): str(r.get("instruction") or "") for r in raws
                   if r.get("episode_id") != own})
        self._raws, self._payloads = raws, payloads
        if cfg.policy_sources and "source_hint" in kinds:
            h = source_hint(raws, instr, self.scope, payloads=payloads, exclude_episode=self.context.get("episode"))
            if h is not None:
                c = hint_candidate(h, self.scope)
                c.never = "quarantined" if c.id in quarantined else ""
                pool.append(c)
        if "trajectory" in kinds:
            pool += trajectory_candidates(raws, instr, self.scope)
        if cfg.skill_hints and "skill" in kinds:
            pool += skill_candidates(self.skill_tools)
        for c in pool:
            if c.id in quarantined and not c.never:
                c.never = "quarantined"
        self.pool = pool
        self.lex = LexIndex([c for c in pool if not c.never])
        self.known_services = {s for c in pool for s in c.services}
        self.known_ops = {o for c in pool for o in c.ops}

    def _refresh(self) -> bool:
        """Stale-snapshot guard: when the repository moved since the snapshot, re-check the status of every pool
        item that came from it (an entry retired / contradicted / removed meanwhile is never shown)."""
        if self.repo is None or self.head is None:
            return False
        try:
            head = self.repo.head
        except Exception:  # noqa: BLE001
            return False
        if head == self.head:
            return False
        try:
            self.repo.refresh()  # another process committed: load the new head before reading statuses
        except Exception:  # noqa: BLE001
            pass
        quarantined = self.utility.quarantined()
        changed = 0
        for c in self.pool:
            if c.source not in ("knowledge", "experience"):
                continue
            e = self.repo.view.peek(c.id.split("#")[0])
            why = "removed" if e is None else never_reason(e, self.now_t, quarantined)
            if why and not c.never:
                c.never = why
                changed += 1
        self.trace.setdefault("snapshot_refreshes", []).append({"from": self.head, "to": head, "invalidated": changed})
        self.head = head
        return True

    def has_servable(self) -> bool:
        kinds = set(self.cfg.active_kinds())
        return any(not c.never and c.kind in kinds and c.confidence >= self.cfg.min_confidence for c in self.pool)

    # ================================================================================== runtime hooks
    def brief(self, task: Any) -> str:
        self.episode = self.episode or str(getattr(task, "id", "task"))
        self.state = TaskState(str(getattr(task, "instruction", "")), self.scope, self.env_tools)
        self._build_pool(task)
        # the learner updates the state on ActionExecuted and then publishes TransitionObserved, which is what the
        # controller's tracking listens to -- so tracking always sees the current state
        self.learner = FastLearner(self.state, self.bus, keyer=self.keyer, is_read=self.is_read,
                                   known_ops=self.known_ops, env_name=self.env_name)
        d = self._decide("task_start", turn=0)
        text = self._inject(d, "brief")
        pre = self._preamble()
        if pre:
            text = pre + ("\n\n" + text if text else "")
        self.trace.update(pool=len(self.pool), pool_skips=self._pool_skips, snapshot=self.head,
                          brief_tokens=approx_tokens(text), online=self.online, serve=self.cfg.serve)
        return text

    def _preamble(self) -> str:
        """Generic principles shown at task start (``cfg.preamble_tokens`` > 0 and the file exists), whole lines from
        the head of the file up to the token limit."""
        n = int(getattr(self.cfg, "preamble_tokens", 0) or 0)
        f = self.root / "control" / "principles.md"
        if n <= 0 or not self.cfg.serve or not f.exists():
            return ""
        out: list[str] = []
        for line in f.read_text().splitlines():
            if approx_tokens("\n".join(out + [line])) > n:
                break
            out.append(line)
        text = "\n".join(out).strip()
        self.trace["preamble_tokens"] = approx_tokens(text)
        return text

    def tools(self, task: Any) -> list[ToolSpec]:
        self._tool_offered = bool(self.cfg.serve and self.cfg.lookup_tool and self.has_servable())
        self.trace["lookup_tool"] = self._tool_offered
        if not self._tool_offered:
            return []
        return [ToolSpec(name="recall", description=RECALL_DESCRIPTION, plugin=self.name, handler=self._recall,
                         parameters={"type": "object", "properties": {"query": {"type": "string"}},
                                     "required": ["query"]})]

    def before_turn(self, ctx: Any) -> str | None:
        """Decision boundary before executor turn ``ctx.turn`` (the loop calls it only with ``online_context``)."""
        if ctx.turn <= 0:
            return None
        self.state.overlay.mark_available(self.state.action_index)
        parts: list[str] = []
        for r in self._reminders if self.cfg.serve else []:
            if self.tokens_injected + approx_tokens(r) <= self.cfg.task_budget_tokens:
                parts.append(r)
                self.tokens_injected += approx_tokens(r)
        self._reminders = []
        d = self._decide("turn", turn=ctx.turn)
        text = self._inject(d, "turn_note")
        self.free_slots = {}   # a freed slot is offered at one boundary only
        if text:
            parts.append(text)
        return "\n".join(parts) or None

    def after_action(self, ctx: Any, tr: Any) -> str | None:
        return None  # the controller listens on the event bus (ActionExecuted -> TransitionObserved)

    def on_task_end(self, ctx: Any, episode: Any) -> None:
        self.trace.update(decisions=len(self.decisions), shown=sorted(self.shown),
                          withdrawn=dict(self.withdrawn), tokens_injected=self.tokens_injected,
                          overlay=[e.as_dict() for e in self.state.overlay.entries.values()],
                          events=self.bus.counts(), event_errors=self.bus.errors[:5])

    # ================================================================================== deciding
    def _imminent(self) -> list[str]:
        out = []
        for sh in self.shown.values():
            keys = sh.cand.expect.get("keys") or []
            if sh.cand.expect.get("type") == "plan" and not sh.withdrawn and 0 < sh.progress < len(keys):
                out.append(keys[sh.progress])
        return out

    def _prediction_candidates(self) -> list[Candidate]:
        ev, last = self._last_event, self.state.last
        if not self.cfg.predictions or self.predictor is None or ev is None or last is None or last.ok:
            return []
        try:
            pred = self.predictor(ev.action, dict(ev.args or {}))
            tp = (getattr(pred, "targets", None) or {}).get("status")
            value, conf = (str(tp.value), float(tp.confidence)) if tp is not None and tp.has_value else ("", 0.0)
        except Exception:  # noqa: BLE001 -- the predictor is optional
            return []
        if not value.startswith("err") or conf < 0.8:
            return []
        return [Candidate(
            id=f"pred:{last.key}", kind="prediction", source="wm", scope=self.scope,
            render=lambda mt: (f"Predicted ({conf:.0%}): repeating {show_key(last.key)} with the same arguments "
                               "fails again; change the arguments or take another route."),
            search_text=last.key, applies=[Pred("failing", last.key, gate=True)],
            status="confirmed" if conf >= 0.9 else "hypothesis", support=1, confidence=conf,
            expect={"type": "no_repeat", "sig": last.args_sig})]

    def _alternative_hint(self) -> list[Candidate]:
        """Policy sources again, without the services this workspace turned out not to have -- only after a shown
        source hint was withdrawn for that reason."""
        un = set(self.state.unavailable())
        if not un or not any(sh.cand.kind == "source_hint" and sh.withdrawn for sh in self.shown.values()):
            return []
        h = source_hint(self._raws, self.state.instruction, self.scope, payloads=self._payloads,
                        exclude_episode=self.context.get("episode"), exclude_services=un)
        if h is None or h.id in self.shown or h.id in self.withdrawn:
            return []
        c = hint_candidate(h, self.scope)
        c.never = "quarantined" if c.id in self.utility.quarantined() else ""
        return [c]

    def _eligible_later(self, s: Scored) -> bool:
        """After task start: admit an item only when its situation changed (see the module docstring)."""
        key = tuple(a["result"] for a in s.applicability)
        prev = self._prev.get(s.cand.id)
        if s.triggered or self.free_slots.get(s.cand.kind, 0) > 0:
            return True
        return prev is not None and prev[1] != key and prev[0].startswith(
            ("applicability_unknown", "below_score_floor", "below_relevance_floor", "not_applicable"))

    def _decide(self, trigger: str, *, turn: int, query: str = "") -> Decision:
        self._refresh()
        exclude = {i: "already_shown" for i in self.shown}
        exclude.update({i: f"withdrawn:{r}" for i, r in self.withdrawn.items()})
        left = max(0, self.cfg.task_budget_tokens - self.tokens_injected)
        head = approx_tokens(BRIEF_HEAD + "\n") if trigger == "task_start" else 0
        extra = [] if trigger == "task_start" else (overlay_candidates(self.state) + self._prediction_candidates()
                                                    + self._alternative_hint())
        d = decide(self.pool, self.lex, self.state, self.cfg, utility=self.utility if self.cfg.use_utility else None,
                   query=query, index=len(self.decisions), trigger=trigger, turn=turn,
                   exclude=exclude if trigger != "recall" else {i: r for i, r in exclude.items()
                                                                 if r.startswith("withdrawn")},
                   budget_tokens=(self.cfg.recall_tokens if trigger == "recall" else min(self.cfg.budget_tokens, left))
                   - head, imminent=self._imminent(), known_services=self.known_services, extra=extra,
                   gate_free=trigger == "recall", eligible=self._eligible_later if trigger == "turn" else None)
        for s in d.scored:
            if s.reason != "no_state_change":
                self._prev[s.cand.id] = (s.reason, tuple(a["result"] for a in s.applicability))
        self.decisions.append(d)
        return d

    def _inject(self, d: Decision, channel: str) -> str:
        """Register what a decision presents and return the text (\"\" when nothing is presented)."""
        if not d.selected:
            return ""
        if not self.cfg.serve:
            for s in d.selected:
                s.reason = "selected_not_served"
            d.note["withheld"] = [s.cand.id for s in d.selected]
            d.selected, d.tokens = [], 0
            self.trace["withheld"] = self.trace.get("withheld", 0) + len(d.note["withheld"])
            return ""
        at = self.state.action_index
        if channel == "brief":  # the header and the separators count against the budget too
            limit = min(self.cfg.budget_tokens, max(0, self.cfg.task_budget_tokens - self.tokens_injected))
            while d.selected and approx_tokens("\n\n" + BRIEF_HEAD + "\n" + "\n".join(
                    f"[{i + 1}] {s.text}" for i, s in enumerate(d.selected))) > limit:
                last = d.selected.pop()
                last.reason, last.position = "over_budget", None
                d.tokens -= last.tokens
            if not d.selected:
                return ""
        if self.cfg.decoy:
            return self._decoy(d, channel)
        for s in d.selected:
            if s.cand.id not in self.shown:
                self.shown[s.cand.id] = Shown(s.cand, d.index, channel, s.position or 0, s.tokens, at, d.turn,
                                              s.score or 0.0)
            if self.free_slots.get(s.cand.kind, 0) > 0:
                self.free_slots[s.cand.kind] -= 1
            for ov in s.because + ([s.cand.id] if s.cand.source == "overlay" else []):
                if (ov, s.cand.id) not in self._overlay_marks:
                    self._overlay_marks.add((ov, s.cand.id))
                    self.state.overlay.mark_used([ov], at)
        if channel == "brief":
            text = BRIEF_HEAD + "\n" + "\n".join(f"[{i + 1}] {s.text}" for i, s in enumerate(d.selected))
        elif channel == "recall":
            text = "\n".join(f"[{i + 1}] {s.text}" for i, s in enumerate(d.selected))
        else:
            text = "\n".join(s.text for s in d.selected)
        if channel != "recall":
            self.tokens_injected += approx_tokens(text)
        return text

    def _decoy(self, d: Decision, channel: str) -> str:
        """Diagnostic arm: the same number of tokens, taken from items of OTHER scopes -- or, when the store has a
        single scope, from in-scope items that are irrelevant to this task (never tracked as shown)."""
        want = "\n".join(f"[{i + 1}] {s.text}" for i, s in enumerate(d.selected))
        if channel == "brief":
            want = BRIEF_HEAD + "\n" + want
        body, used = "", []
        decoys = sorted(self.decoys, key=lambda c: c.id)
        if not decoys:  # a single-scope store: items of OTHER tasks -- in scope, with no relevance to this one
            decoys = [x.cand for x in sorted(d.scored, key=lambda x: (x.relevance, x.cand.id))
                      if x.reason in ("irrelevant", "below_relevance_floor") and not x.cand.never]
        for c in decoys:
            if len(body) >= len(want):
                break
            body += f"[{len(used) + 1}] {c.text(self.cfg.item_max_tokens)}\n"
            used.append(c.id)
        head = BRIEF_HEAD + "\n" if channel == "brief" else ""
        text = (head + body)[: len(want)] if body else ""
        if body and len(text) < len(want):
            text = text + " " * (len(want) - len(text))
        for s in d.selected:
            s.reason = "selected_replaced_by_decoy"
        d.note["replaced_by_decoy"] = {"selection": [s.cand.id for s in d.selected], "decoys": used}
        d.selected, d.tokens = [], approx_tokens(text)
        self.decoy_log.append({"decision": d.index, "decoys": used, "tokens": approx_tokens(text),
                               "tokens_of_selection": approx_tokens(want)})
        self.tokens_injected += approx_tokens(text)
        return text

    def _recall(self, ctx: Any, args: dict[str, Any]) -> ToolResult:
        q = " ".join(str(args.get("query") or "").split())[:400]
        d = self._decide("recall", turn=getattr(ctx, "turn", -1), query=q or self.state.instruction)
        text = self._inject(d, "recall")
        self.trace.setdefault("recalls", []).append({"turn": getattr(ctx, "turn", -1), "query": q[:200],
                                                     "items": [s.cand.id for s in d.selected]})
        return ToolResult(True, text or "Nothing stored fits that question.")

    # ================================================================================== tracking (events)
    def _remember(self, ev: ActionExecuted) -> None:
        self._last_event = ev

    def _withdraw(self, sh: Shown, reason: str, at: int, because: Any = ()) -> None:
        if sh.withdrawn is not None:
            return
        sh.withdrawn = {"at_action": at, "reason": reason, "overlay": list(because)}
        self.withdrawn[sh.cand.id] = reason
        if reason.startswith("precondition_false"):
            # the state now says WHY the item does not fit: an alternative of the same kind may take its place.
            # After a deviation the controller says nothing further (no replacement).
            self.free_slots[sh.cand.kind] = self.free_slots.get(sh.cand.kind, 0) + 1
        self.state.overlay.mark_used(because, at + 1)

    def _on_transition(self, ev: TransitionObserved) -> None:
        st = self.state.last
        if st is None:
            return
        for sh in list(self.shown.values()):
            if sh.withdrawn is not None or sh.completed:
                continue
            c = sh.cand
            # 1. a precondition turned FALSE
            for p in c.applies:
                res, because = evaluate(p, self.state, ())
                if res == FALSE:
                    if p.name in _COMPLETION:
                        sh.completed = True
                    else:
                        self._withdraw(sh, f"precondition_false:{p.label()}", st.index, because)
                    break
            if sh.withdrawn is not None or c.expect.get("type") != "plan" or st.index < sh.action_index:
                continue
            # 2. plan tracking: progress, failed step, deviation with an unexpected result
            keys = list(c.expect.get("keys") or [])
            on_plan = any(st.is_op(k) for k in keys)
            nxt = next((i for i in range(sh.progress, len(keys)) if st.is_op(keys[i])), None)
            if st.ok and nxt is not None:
                sh.matched.append(st.index)
                sh.matched_steps.append(nxt)
                sh.progress = nxt + 1
                if self.cfg.plan_reminders and sh.progress < len(keys) and self.cfg.serve and not self.cfg.decoy:
                    payload = c.meta.get("payload") or {}
                    pat = payload.get("pattern") or []
                    if sh.progress < len(pat):
                        from .candidates import plan_step, scrub  # noqa: PLC0415
                        line = plan_step(pat[sh.progress], payload.get("slots") or {},
                                         values=self.cfg.plan_detail == "slots", sources=True, seen=set())
                        self._reminders = [r for r in self._reminders if not r.startswith(f"plan [{c.id[-6:]}]")]
                        self._reminders.append(scrub(f"plan [{c.id[-6:]}] next step {sh.progress + 1}: {line}"
                                                     + self._annotate(keys[sh.progress])))
                        sh.reminders += 1
            elif not st.ok and on_plan:
                sh.step_failures += 1
                self.bus.publish(PredictionFailed(action_index=st.index, turn=ev.turn, item=c.id, key=st.key,
                                                  expected="ok", observed=st.error[:120]))
                if sh.step_failures >= 2:
                    self._withdraw(sh, "plan_step_failed_twice", st.index)
            elif not st.ok and not on_plan and st.source == "llm" and (not st.read or st.service in c.services):
                # deviation with an unexpected result: an off-plan WRITE failed, or an off-plan call failed on a
                # service the plan relies on (a failed lookup elsewhere says nothing about the plan)
                self._withdraw(sh, "deviation_with_error", st.index)
        if any(sh.withdrawn for sh in self.shown.values()):
            self._reminders = [r for r in self._reminders
                               if not any(r.startswith(f"plan [{i[-6:]}]") for i in self.withdrawn)]

    # ================================================================================== outcome linkage
    def _outcome(self, sh: Shown) -> dict[str, Any]:
        """followed / ignored / unassessed from the executor's actions after the item was presented."""
        ex = sh.cand.expect
        steps = [s for s in self.state.steps if s.index >= sh.action_index]
        if sh.withdrawn is not None:  # a withdrawn item is no longer in force: later actions cannot "follow" it
            steps = [s for s in steps if s.index <= sh.withdrawn["at_action"]]
        win = self.cfg.follow_window
        typ = ex.get("type")
        matched: list[int] = []
        followed: bool | None = None
        detail = ""
        if typ == "plan":
            keys = list(ex.get("keys") or [])
            matched, which = [], []
            i = 0
            for s in steps:
                j = next((j for j in range(i, len(keys)) if s.ok and s.is_op(keys[j])), None)
                if j is not None:
                    matched.append(s.index)
                    which.append(j)
                    i = j + 1
            need = max(1, math.ceil(self.cfg.plan_follow_share * len(keys)))
            # "followed" = the executor executed the plan's NEXT operation (its first step) within N actions of
            # seeing it, and at least the required share of its steps in order
            first_ok = bool(which) and which[0] == 0 and matched[0] - sh.action_index < win
            followed = bool(keys) and len(matched) >= need and first_ok
            detail = (f"{len(matched)}/{len(keys)} plan steps executed in order (needs {need}); first step "
                      f"{'executed' if first_ok else 'not executed'} within {win} actions")
        elif typ == "ops":
            keys = list(ex.get("keys") or [])
            matched = [s.index for s in steps if s.ok and any(s.is_op(k) for k in keys)
                       and s.index - sh.action_index < win]
            followed = bool(matched)
            detail = f"operation executed within {win} actions" if followed else "operation not executed"
        elif typ == "never":
            keys = list(ex.get("keys") or [])
            bad = [s.index for s in steps if any(s.is_op(k) for k in keys)]
            followed, matched, detail = not bad, bad, "forbidden operation not executed" if not bad else "executed"
        elif typ == "fix":
            for s in steps:
                if s.index - sh.action_index >= win:
                    break
                if s.ok and s.is_op(str(ex.get("key"))) and all(a in s.arg_names for a in ex.get("added") or []):
                    matched = [s.index]
                    break
            followed = bool(matched)
            detail = "fix applied" if followed else f"fix not applied within {win} actions"
        elif typ == "sources":
            kinds = []
            for s in steps:
                if s.ok and not s.read:
                    break
                k = source_kind(s.key) if s.ok else ""
                if k and k not in kinds:
                    kinds.append(k)
                    matched.append(s.index)
            want = list(ex.get("kinds") or [])
            it = iter(kinds)
            followed = bool(want) and all(any(k == w for k in it) for w in want)
            detail = f"read before the first write: {kinds}; wanted in order: {want}"
        elif typ == "avoid_service":
            bad = [s.index for s in steps if s.service == ex.get("service")]
            followed, matched = not bad, bad
            detail = "service not called again" if not bad else "service called again"
        elif typ == "avoid_op":
            bad = [s.index for s in steps if s.is_op(str(ex.get("key")))]
            followed, matched = not bad, bad
            detail = "operation not retried" if not bad else "operation retried"
        elif typ == "field":
            later = [s for s in steps if s.is_op(str(ex.get("key")))]
            if later:
                followed = ex.get("field") in later[0].arg_names
                matched = [later[0].index]
                detail = "field supplied on the next attempt" if followed else "field still missing"
        elif typ == "no_repeat":
            if steps:
                followed = steps[0].args_sig != ex.get("sig")
                matched = [steps[0].index]
                detail = "call changed" if followed else "identical call repeated"
        elif typ == "skill":
            matched = [s.index for s in steps if s.source == f"skill:{ex.get('name')}"
                       or s.source.startswith(f"skill:{str(ex.get('name')).removeprefix('skill_')}")]
            followed = bool(matched)
            detail = "skill executed" if followed else "skill not called"
        outcome = "unassessed" if followed is None else ("followed" if followed else "ignored")
        return {"outcome": outcome, "followed": followed, "matched_actions": matched,
                "detail": detail or "no action-level expectation for this item"}

    def outcomes(self) -> list[dict[str, Any]]:
        out = []
        for sh in self.shown.values():
            o = self._outcome(sh)
            out.append({"type": "outcome", "episode": self.episode, "item": sh.cand.id, "kind": sh.cand.kind,
                        "source": sh.cand.source, "decision": sh.decision, "channel": sh.channel,
                        "position": sh.position, "tokens": sh.tokens, "presented_before_action": sh.action_index,
                        "turn": sh.turn, "levels": {"retrieved": True, "presented": True, "followed": o["followed"]},
                        **o, "withdrawn": sh.withdrawn, "completed": sh.completed, "reminders": sh.reminders,
                        "linkage": "actions only (no self-report)"})
        return out

    # ================================================================================== task end
    def finish(self, score: float | None = None, success: bool | None = None, *, learn: bool = True) -> dict[str, Any]:
        """Write the utilization log and (``learn_utility``) the per-item statistics. Call once, after grading."""
        if self._finished:
            return self.trace.get("finish", {})
        self._finished = True
        outs = self.outcomes()
        for o in outs:
            o["episode_score"], o["episode_success"] = score, success
        applied: dict[str, Any] = {"applied": False, "reason": "learn_utility off or not a learning episode"}
        if self.cfg.learn_utility and learn and score is not None and outs:
            applied = self.utility.apply(str(self.episode), [{"id": o["item"], "kind": o["kind"],
                                                              "outcome": o["outcome"]} for o in outs], float(score))
        retrieved = sorted({s.cand.id for d in self.decisions for s in d.scored if s.score is not None})
        lines: list[dict[str, Any]] = []
        for d in self.decisions:
            lines.append({"episode": self.episode, "scope": self.scope, "snapshot": self.head,
                          "online_context": self.online, **d.record(self.cfg.max_log_candidates)})
        lines += outs
        for e in self.state.overlay.entries.values():
            lines.append({"type": "overlay", "episode": self.episode, **e.as_dict()})
        summary = {"type": "episode", "episode": self.episode, "scope": self.scope, "score": score,
                   "success": success, "decisions": len(self.decisions), "retrieved": len(retrieved),
                   "presented": len(self.shown), "followed": sum(1 for o in outs if o["outcome"] == "followed"),
                   "ignored": sum(1 for o in outs if o["outcome"] == "ignored"),
                   "unassessed": sum(1 for o in outs if o["outcome"] == "unassessed"),
                   "withdrawn": dict(self.withdrawn), "tokens_injected": self.tokens_injected,
                   "lookup_tool_offered": self._tool_offered, "recalls": len(self.trace.get("recalls", [])),
                   "actions": self.state.action_index, "events": self.bus.counts(), "decoys": self.decoy_log,
                   "utility_update": applied, "weights": self.cfg.weights(),
                   "floors": {"min_relevance": self.cfg.min_relevance, "min_score": self.cfg.min_score,
                              "min_confidence": self.cfg.min_confidence}}
        lines.append(summary)
        path = self.root / "control" / LOG_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        data = "".join(json.dumps(x, sort_keys=True, default=str) + "\n" for x in lines)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, data.encode())
        finally:
            os.close(fd)
        fin = {k: summary[k] for k in ("decisions", "retrieved", "presented", "followed", "ignored", "unassessed",
                                       "tokens_injected", "utility_update")}
        fin["log"] = str(path)
        self.trace["finish"] = fin
        return fin

    def promote(self, repo: Any = None, *, t: int | None = None, episode_ev: str = "",
                evidence_id: Callable[[int], str] | None = None) -> list[dict[str, Any]]:
        """Task end: move DIRECTLY OBSERVED, generalizable overlay facts (``PROMOTABLE``) into the knowledge
        repository as ``fact`` hypotheses, through one transaction and the hygiene checks (no identifier in a brief;
        the repository's write policy when enforced). Provisional entries and workspace-state entries stay behind.
        A fact that already exists gets the new evidence instead of a duplicate."""
        from swm2.knowledge.hygiene import identifier_reason, identifier_tokens  # noqa: PLC0415
        repo = repo or self.repo
        out: list[dict[str, Any]] = []
        todo = []
        for e in self.state.overlay.entries.values():
            if e.status != "observed":
                e.promotion = "not_promoted:provisional"
            elif e.kind not in PROMOTABLE:
                e.promotion = "not_promoted:task_local"
            else:
                brief = (f"{show_key(e.subject['op'])} requires the field {e.subject['field']} (the error names it)"
                         if e.kind == "requires_field" else f"{show_key(e.subject['op'])} does not exist")
                toks = identifier_tokens(brief)
                if toks:
                    e.promotion = "refused:" + identifier_reason(toks)[:120]
                else:
                    todo.append((e, brief))
            out.append({"overlay": e.id, "kind": e.kind, "status": e.status, "promotion": e.promotion})
        self.trace["promotion"] = out
        if not todo or repo is None:
            return out
        import hashlib  # noqa: PLC0415
        try:
            with repo.transaction(f"online overlay of {episode_ev or self.episode}: {len(todo)} observed fact(s)",
                                  t=t, author="learner/L0") as tx:
                for e, brief in todo:
                    eid = "f-online-" + hashlib.sha256(f"{e.kind}|{e.key}".encode()).hexdigest()[:12]
                    ev = [x for x in ([episode_ev] + [evidence_id(i) for i in e.evidence if evidence_id]) if x]
                    if tx.exists(eid):
                        tx.confirm(eid, ev, t=t)
                        e.promotion = f"evidence_added:{eid}"
                    else:
                        applies = [{"pred": "failing", "arg": e.subject["op"], "gate": True}] \
                            if e.kind == "requires_field" else []
                        tx.add(Entry(id=eid, kind="fact", status="hypothesis", brief=brief,
                                     scope=Scope(paths=[self.scope] if self.scope else []), derived_from=ev,
                                     tags=["online-overlay"],
                                     meta={"control": {"origin": "overlay", "overlay_kind": e.kind,
                                                       "ops": [e.subject["op"]], "applies": applies,
                                                       "expect": ({"type": "field", "key": e.subject["op"],
                                                                   "field": e.subject["field"]}
                                                                  if e.kind == "requires_field" else
                                                                  {"type": "never", "keys": [e.subject["op"]]})}}))
                        e.promotion = f"added:{eid}"
                tx.note(provenance={"level": "L0", "origin": "online overlay", "episode": episode_ev})
        except Exception as ex:  # noqa: BLE001 -- a refused transaction promotes nothing
            for e, _ in todo:
                e.promotion = f"refused:{type(ex).__name__}: {str(ex)[:160]}"
        for row in out:
            row["promotion"] = self.state.overlay.entries[row["overlay"]].promotion
        self.trace["promotion"] = out
        return out


__all__ = ["BRIEF_HEAD", "Controller", "LOG_NAME", "RECALL_DESCRIPTION", "Shown"]
