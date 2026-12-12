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

Decision items (``swm2.experience.decision``). An experience whose write depends on what a lookup shows is first
presented in its "check first" form (the lookups, the alternatives and their conditions, the call mechanics); its
plan is a separate candidate gated by ``decision(X)``: UNKNOWN before the lookup happened in THIS task (never
shown), TRUE after an observation that matches the branch (shown at the next decision boundary), FALSE otherwise
(never shown; withdrawn if it was). Ambiguous and conditional-unknown experiences have no plan candidate at all.
When the executor takes the write of one of a decision item's alternatives, the episode's outcome is attributed to
that branch (``branch`` in the outcome record; the utility statistics and the quarantine-review flag are the
branch experience's).

Outcome linkage uses ACTIONS only (``_outcome``): followed / ignored / unassessed per shown item, then the episode's
verified score (``finish``). Everything is appended to ``<root>/control/utilization.jsonl`` at ``finish`` -- one
``decision`` record per decision point, one ``outcome`` record per shown item, one ``overlay`` record per overlay
entry, one ``episode`` record -- so an interrupted task writes nothing.

Audit round 2 (results/swm3/audit2/part_control.json):

* The recall tool is an ordinary decision point: same gates (UNKNOWN never unlocks an item, also not on request),
  same already-shown filter, and its answer counts against the task budget.
* ``task_budget_tokens`` is a hard cap on the text the controller adds (``_PRE``: separators and headers included).
* Conflicts are checked against everything already shown in the task (``select.decide(shown=...)``).
* ``control/quarantined.json`` is re-read at every decision point; an item quarantined mid-task is not injected.
* Utility: an episode that ended in an executor / infrastructure error (``Episode.stopped == "error"``) updates no
  statistics; a ``never`` item is ``ignored`` only on positive evidence (the forbidden operation was executed) and
  ``unassessed`` otherwise -- compliance with a prohibition is not observable. An update is keyed by episode id AND
  the run token of this controller: the re-run of a task that was killed between ``finish`` and the system's
  checkpoint replaces the dead run's statistics and its log records (moved to ``utilization.superseded.jsonl``).
* Every rendering of a stored item passes the leak guard (``leakguard.py``) against its source episodes.
* Train / test: an experience extracted from the SAME TASK REF as the running task is reported
  (``same_task_source``) and, per ``ControlConfig.exclude_same_task_sources``, not served; the instruction of an
  episode of the same task ref never takes part in matching.
* Operation matching uses the structural map's canonical ``swm2.smap.routes.operation_key`` with the routing
  knowledge of the map snapshot the candidates came from (``FastLearner(routing=...)``, ``Step.is_op``)."""
from __future__ import annotations

import json
import math
import os
import uuid
from pathlib import Path
from typing import Any, Callable

from swm2.experience.extract import key_matches
from swm2.knowledge.schema import Entry, Scope, approx_tokens
from swm2.runtime.loop import CONTEXT_HEADER, BasePlugin, ToolResult, ToolSpec

from .candidates import (FALSE, TRUE, Candidate, LexIndex, Pred, add_source_instructions, evaluate, hint_candidate,
                         never_reason, overlay_candidates, repo_candidates, show_key, skill_candidates, smap_candidates,
                         trajectory_candidates)
from .config import ControlConfig
from .events import ActionExecuted, EventBus, PredictionFailed, TransitionObserved
from .leakguard import LeakGuard
from .overlay import PROMOTABLE, FastLearner, TaskState, default_keyer
from .select import Decision, Scored, decide
from .sources import load_raws, source_hint, source_kind
from .utility import UtilityStore

BRIEF_HEAD = "=== Selected from earlier runs for this task ==="
RECALL_DESCRIPTION = ("Look up what earlier runs learned that fits a question (worked plans, pitfalls and their "
                      "fixes, routes, rules). Use it only when you are stuck; routine context is given to you.")
LOG_NAME = "utilization.jsonl"
SUPERSEDED_LOG = "utilization.superseded.jsonl"  # records of a dead run whose episode was re-run (never deleted)
# What the runtime loop puts in front of a text of each channel: it counts against the budgets like the text.
_PRE = {"brief": "\n\n", "turn_note": f"\n\n{CONTEXT_HEADER} ", "recall": ""}
INFRA_STOPS = ("error",)  # ``Episode.stopped`` values that mean the executor / infrastructure failed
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
                 skill_tools: Any = (), online: bool = True, learn: bool | None = None) -> None:
        """``learn``: is this a learning step (None: not known)? A frozen probe (``learn=False``) excludes
        experiences extracted from its own task ref by default (``ControlConfig.exclude_same_task_sources``)."""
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
        self.learn = learn
        self.run = uuid.uuid4().hex[:16]   # this controller's run of the episode (utility / log replacement key)
        self.bus = EventBus()
        self.utility = UtilityStore(self.root, min_n=self.cfg.utility_min_n, reference=self.cfg.utility_reference,
                                    priors=self.cfg.utility_prior, strength=self.cfg.utility_strength,
                                    exclude_episode=str(episode) if episode else None)
        self.utility.run = self.run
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
        self._stopped: str | None = None       # how the task ended (``on_task_end``)
        self._quarantined: set[str] = set()
        self.task_ref: str | None = None
        self.same_task: dict[str, Any] = {}
        self.guard: LeakGuard | None = None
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
        self._smap = smap
        instr = str(getattr(task, "instruction", ""))
        raws: list[dict[str, Any]] = []
        if pool or (cfg.policy_sources and "source_hint" in kinds) or "trajectory" in kinds:
            raws = load_raws(self.root)
        own = {str(x) for x in (self.context.get("episode"), self.episode) if x}
        # ---- train / test: episodes that ran the same task ref as this task
        ref = self.task_ref
        same_ref = {str(r.get("episode_id")) for r in raws
                    if ref and str(r.get("ref") or "") == ref and str(r.get("episode_id")) not in own}
        norm = " ".join(instr.split())
        same_text = {str(r.get("episode_id")) for r in raws
                     if norm and " ".join(str(r.get("instruction") or "").split()) == norm
                     and str(r.get("episode_id")) not in own}
        exclude_same = cfg.exclude_same_task_sources
        if exclude_same is None:
            exclude_same = self.learn is False   # default: on for a frozen probe, off for a learning step
        flagged, dropped = [], []
        for c in pool:
            eps = c.meta.get("source_episodes")
            if not eps:
                continue
            hit = [e for e in eps if e in same_ref or e in same_text]
            if not hit:
                continue
            c.meta["same_task_source"] = hit
            flagged.append(c.id)
            if exclude_same and c.source == "experience" and not c.never and any(e in same_ref for e in hit):
                c.never = "same_task_source"
                dropped.append(c.id)
        self.same_task = {"ref": ref, "episodes_same_ref": sorted(same_ref),
                          "episodes_same_instruction": sorted(same_text - same_ref), "items": sorted(flagged),
                          "excluded": sorted(dropped), "exclude_same_task_sources": bool(exclude_same)}
        self.trace["same_task_sources"] = self.same_task
        self.trace["instruction_matched"] = add_source_instructions(
            pool, {str(r.get("episode_id")): str(r.get("instruction") or "") for r in raws},
            skip=own | same_ref)
        payloads = [p for p in payloads if not (exclude_same and set(_episodes_of(p)) & same_ref)]
        self._raws, self._payloads = raws, payloads
        hint_raws = [r for r in raws if not (exclude_same and str(r.get("episode_id")) in same_ref)]
        self._hint_raws = hint_raws
        if cfg.policy_sources and "source_hint" in kinds:
            h = source_hint(hint_raws, instr, self.scope, payloads=payloads,
                            exclude_episode=self.context.get("episode"))
            if h is not None:
                c = hint_candidate(h, self.scope)
                c.never = "quarantined" if c.id in quarantined else ""
                pool.append(c)
        if "trajectory" in kinds:
            pool += trajectory_candidates(hint_raws, instr, self.scope)
        if cfg.skill_hints and "skill" in kinds:
            pool += skill_candidates(self.skill_tools)
        if cfg.leak_guard and raws:  # every rendering of a stored item is scanned against its source episodes
            self.guard = LeakGuard(raws, instr)
            for c in pool + self.decoys:
                if c.source in ("knowledge", "experience"):
                    c.guard = self.guard.check
        self._quarantined = set()
        self.pool = pool
        self._apply_quarantine(quarantined)
        self.lex = LexIndex([c for c in pool if not c.never])
        self.known_services = {s for c in pool for s in c.services}
        self.known_ops = {o for c in pool for o in c.ops}

    def _apply_quarantine(self, quarantined: set[str]) -> int:
        """Mark every pool item that ``control/quarantined.json`` names (by its id, its entry's id or the
        experience its statistics belong to; a decision group when one of its alternatives is named). A shown item
        is withdrawn, so nothing more is said about it. -> number of items newly marked."""
        new = set(quarantined) - self._quarantined
        self._quarantined = set(quarantined)
        if not new:
            return 0
        n = 0
        for c in self.pool:
            if c.never:
                continue
            ids = {c.id, str(c.meta.get("utility_id") or c.id)}
            if c.source in ("knowledge", "experience"):
                ids.add(c.id.split("#")[0])
                ids.update(str(m) for m in c.meta.get("members") or [])
            if ids & new:
                c.never = "quarantined"
                n += 1
                sh = self.shown.get(c.id)
                if sh is not None:
                    self._withdraw(sh, "quarantined", max(0, self.state.action_index - 1))
        if n and self.withdrawn:
            self._reminders = [r for r in self._reminders
                               if not any(r.startswith(f"plan [{i[-6:]}]") for i in self.withdrawn)]
        return n

    def _refresh(self) -> bool:
        """Stale-snapshot guard: when the repository moved since the snapshot, re-check the status of every pool
        item that came from it (an entry retired / contradicted / removed meanwhile is never shown). The
        quarantine list is re-read at EVERY decision point, whether or not the repository moved."""
        n_q = self._apply_quarantine(self.utility.quarantined())
        if n_q:
            self.trace["quarantined_mid_task"] = self.trace.get("quarantined_mid_task", 0) + n_q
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
            if c.id.startswith("dg:"):  # a decision group: gone when any of its alternatives is
                es = [self.repo.view.peek(i) for i in c.meta.get("members") or []]
                why = next(("removed" if e is None else never_reason(e, self.now_t, quarantined)
                            for e in es if e is None or never_reason(e, self.now_t, quarantined)), "")
            else:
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
        self.utility.exclude_episode = str(self.episode)  # a dead run of this very episode is not read
        meta = getattr(task, "meta", None)
        ref = (meta.get("ref") if isinstance(meta, dict) else None) or self.context.get("ref")
        self.task_ref = str(ref) if ref else None
        self.state = TaskState(str(getattr(task, "instruction", "")), self.scope, self.env_tools)
        self._build_pool(task)
        # the learner updates the state on ActionExecuted and then publishes TransitionObserved, which is what the
        # controller's tracking listens to -- so tracking always sees the current state. Steps are keyed with the
        # map's canonical operation_key under the routing knowledge of the snapshot the candidates came from.
        smap = getattr(self, "_smap", None)
        self.learner = FastLearner(self.state, self.bus, keyer=self.keyer, is_read=self.is_read,
                                   known_ops=self.known_ops, env_name=self.env_name,
                                   routing=getattr(smap, "routing", None),
                                   op_keyer=getattr(self.smap_plugin, "operation_key", None))
        d = self._decide("task_start", turn=0)
        text = self._inject(d, "brief")
        pre = self._preamble()
        if pre:
            text = pre + ("\n\n" + text if text else "")
        self.trace.update(pool=len(self.pool), pool_skips=self._pool_skips, snapshot=self.head,
                          brief_tokens=approx_tokens(text), online=self.online, serve=self.cfg.serve)
        return text

    def _preamble(self) -> str:
        """Generic principles shown at task start (``cfg.preamble_tokens`` > 0, serving on, and the file
        ``<root>/control/principles.md`` exists): whole lines from the head of the file up to the token limit."""
        n = int(getattr(self.cfg, "preamble_tokens", 0) or 0)
        f = self.root / "control" / "principles.md"
        if n <= 0 or not self.cfg.serve or self.cfg.decoy or not f.exists():
            return ""
        out: list[str] = []
        try:
            lines = f.read_text().splitlines()
        except OSError:
            return ""
        for line in lines:
            if approx_tokens("\n".join(out + [line])) > n:
                break
            out.append(line)
        text = "\n".join(out).strip()
        self.trace["preamble_tokens"] = approx_tokens(text)
        self.tokens_injected += approx_tokens(text)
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
        self._refresh()  # before anything is said: an item quarantined meanwhile gets no reminder either
        pre = _PRE["turn_note"]
        parts: list[str] = []
        for r in self._reminders if self.cfg.serve else []:
            if approx_tokens(pre + "\n".join(parts + [r])) <= self.cfg.task_budget_tokens - self.tokens_injected:
                parts.append(r)
        self._reminders = []
        lead = "\n".join(parts)
        d = self._decide("turn", turn=ctx.turn, lead=lead)
        text = self._inject(d, "turn_note", lead=lead)
        self.free_slots = {}   # a freed slot is offered at one boundary only
        if not text and lead:  # reminders only
            self.tokens_injected += approx_tokens(pre + lead)
        return "\n".join(x for x in (lead, text) if x) or None

    def after_action(self, ctx: Any, tr: Any) -> str | None:
        return None  # the controller listens on the event bus (ActionExecuted -> TransitionObserved)

    def on_task_end(self, ctx: Any, episode: Any) -> None:
        self._stopped = str(getattr(episode, "stopped", "") or "") or None
        if self.guard is not None:
            self.trace["leak_guard"] = {**self.guard.stats, "items": dict(self.guard.failed)}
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
        h = source_hint(self._hint_raws, self.state.instruction, self.scope, payloads=self._payloads,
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

    def _left(self) -> int:
        return max(0, self.cfg.task_budget_tokens - self.tokens_injected)

    def _decide(self, trigger: str, *, turn: int, query: str = "", lead: str = "") -> Decision:
        """One decision point (``task_start`` | ``turn`` | ``recall``). All three go through the same staged
        selection: the gates, the already-shown / withdrawn filter, the conflict check against what was shown, the
        per-decision budget and what is left of the task budget. ``lead``: text already accepted for this
        boundary (plan-step reminders); it shares the task budget."""
        self._refresh()
        exclude = {i: "already_shown" for i in self.shown}
        exclude.update({i: f"withdrawn:{r}" for i, r in self.withdrawn.items()})
        channel = {"task_start": "brief", "turn": "turn_note"}.get(trigger, "recall")
        # an upper bound of the separators / headers of the channel; ``_inject`` enforces the exact caps
        head = approx_tokens(_PRE[channel] + (BRIEF_HEAD + "\n" if channel == "brief" else "") + "[1] "
                             + (lead + "\n" if lead else "")) + 1
        per = self.cfg.recall_tokens if trigger == "recall" else self.cfg.budget_tokens
        extra = [] if trigger == "task_start" else (overlay_candidates(self.state) + self._prediction_candidates()
                                                    + self._alternative_hint())
        d = decide(self.pool, self.lex, self.state, self.cfg, utility=self.utility if self.cfg.use_utility else None,
                   query=query, index=len(self.decisions), trigger=trigger, turn=turn, exclude=exclude,
                   budget_tokens=min(per, self._left()) - head, imminent=self._imminent(),
                   known_services=self.known_services, extra=extra,
                   eligible=self._eligible_later if trigger == "turn" else None,
                   shown=[sh.cand for sh in self.shown.values()])
        for s in d.scored:
            if s.reason != "no_state_change":
                self._prev[s.cand.id] = (s.reason, tuple(a["result"] for a in s.applicability))
        self.decisions.append(d)
        return d

    @staticmethod
    def _body(d: Decision, channel: str) -> str:
        if channel == "brief":
            return BRIEF_HEAD + "\n" + "\n".join(f"[{i + 1}] {s.text}" for i, s in enumerate(d.selected))
        if channel == "recall":
            return "\n".join(f"[{i + 1}] {s.text}" for i, s in enumerate(d.selected))
        return "\n".join(s.text for s in d.selected)

    def _inject(self, d: Decision, channel: str, lead: str = "") -> str:
        """Register what a decision presents and return the text (\"\" when nothing is presented). The text as the
        loop adds it -- separators and headers (``_PRE``) and the ``lead`` included -- stays within the
        per-decision budget and within what is left of the task budget: items are dropped from the end until it
        does (HARD caps, on the same estimate the budgets are stated in)."""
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
        pre = _PRE[channel]
        per = self.cfg.recall_tokens if channel == "recall" else self.cfg.budget_tokens
        left = self._left()

        def full() -> str:
            return pre + "\n".join(x for x in (lead, self._body(d, channel)) if x)

        while d.selected and (approx_tokens(pre + self._body(d, channel)) > per or approx_tokens(full()) > left):
            last = d.selected.pop()
            last.reason, last.position = "over_budget", None
            d.tokens -= last.tokens
        if not d.selected:
            d.tokens = 0
            return ""
        if self.cfg.decoy:
            return self._decoy(d, channel, lead)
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
        self.tokens_injected += approx_tokens(full())   # recall answers count like every other injection
        return self._body(d, channel)

    def _decoy(self, d: Decision, channel: str, lead: str = "") -> str:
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
            t = c.text(self.cfg.item_max_tokens)
            if not t:  # refused by the leak guard
                continue
            body += f"[{len(used) + 1}] {t}\n"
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
        if text:
            self.tokens_injected += approx_tokens(_PRE[channel] + "\n".join(x for x in (lead, text) if x))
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
        if reason.startswith(("precondition_false", "condition_")):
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
                if p.name == "decision" and res != TRUE:
                    # a conditional plan stays only while its condition HOLDS: FALSE, or no longer known to hold
                    # (a later lookup showed something else), takes it back
                    self._withdraw(sh, f"condition_{'false' if res == FALSE else 'not_true'}:{p.label()}", st.index)
                    break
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
                                         values=self.cfg.plan_detail == "slots"
                                         and not c.meta.get("generalized_only"), sources=True, seen=set())
                        self._reminders = [r for r in self._reminders if not r.startswith(f"plan [{c.id[-6:]}]")]
                        rem = scrub(f"plan [{c.id[-6:]}] next step {sh.progress + 1}: {line}"
                                    + self._annotate(keys[sh.progress]))
                        if self.guard is not None and self.guard.findings(
                                rem.split(":", 1)[1], c.meta.get("source_episodes") or []):
                            rem = ""   # a reminder is a rendering too: it passes the leak guard or is not said
                        if rem:
                            self._reminders.append(rem)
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
            if not followed and sh.withdrawn is not None and self._completed_as_planned(sh):
                # withdrawn (so later actions are not credited: not "followed"), yet the executor went on to
                # execute EVERY step of the plan in order with the plan's arguments: that is not evidence that
                # the plan was ignored either -- its score must not feed the item's ignored reference
                followed = None
                detail += ("; after the withdrawal every plan step was executed in order with the plan's "
                           "arguments: neither followed nor ignored")
        elif typ == "check":
            # a "check first" item: followed = its first lookup, and at least ``plan_follow_share`` of the lookups
            # it names, were executed before the first write (the runs it came from did not all look up the same)
            keys = list(ex.get("keys") or [])
            before = []
            for s in steps:
                if s.ok and not s.read:
                    break
                before.append(s)
            done = [k for k in keys if any(s.ok and _is(s, k) for s in before)]
            matched = [s.index for s in before if s.ok and any(_is(s, k) for k in keys)]
            need = max(1, math.ceil(self.cfg.plan_follow_share * len(keys)))
            followed = bool(keys) and keys[0] in done and len(done) >= need
            detail = f"{len(done)}/{len(keys)} lookups executed before the first write"
        elif typ == "ops":
            keys = list(ex.get("keys") or [])
            matched = [s.index for s in steps if s.ok and any(s.is_op(k) for k in keys)
                       and s.index - sh.action_index < win]
            followed = bool(matched)
            detail = f"operation executed within {win} actions" if followed else "operation not executed"
        elif typ == "never":
            keys = list(ex.get("keys") or [])
            # positive evidence only: executing the forbidden operation is "ignored"; NOT executing it is no
            # evidence that the item was followed (it is true of every task that never got there, and of a task
            # that took no action at all) -> unassessed
            bad = [s.index for s in steps if any(s.is_op(k) for k in keys)]
            followed, matched = (False if bad else None), bad
            detail = "forbidden operation executed" if bad else \
                "forbidden operation not executed (compliance with a prohibition is not attributed)"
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
            followed, matched = (None if not steps else not bad), bad   # no action after it: nothing to judge
            detail = "service called again" if bad else ("service not called again" if steps else
                                                         "no action after the item was presented")
        elif typ == "avoid_op":
            bad = [s.index for s in steps if s.is_op(str(ex.get("key")))]
            followed, matched = (None if not steps else not bad), bad
            detail = "operation retried" if bad else ("operation not retried" if steps else
                                                      "no action after the item was presented")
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
            name = str(ex.get("name"))   # THAT skill ran: its exact source tag, not a name prefix
            matched = [s.index for s in steps if s.source in (f"skill:{name}",
                                                              f"skill:{name.removeprefix('skill_')}")]
            followed = bool(matched)
            detail = "skill executed" if followed else "skill not called"
        outcome = "unassessed" if followed is None else ("followed" if followed else "ignored")
        out = {"outcome": outcome, "followed": followed, "matched_actions": matched,
               "detail": detail or "no action-level expectation for this item"}
        if typ == "check":  # which alternative did the executor take? (its writes, in order, all executed)
            for b in ex.get("branches") or []:
                i, hit = 0, []
                for s in steps:
                    if i < len(b["keys"]) and s.ok and _is(s, b["keys"][i]):
                        hit.append(s.index)
                        i += 1
                if b["keys"] and i == len(b["keys"]):
                    out["branch"], out["branch_actions"] = b["id"], hit
                    break
        return out

    def _completed_as_planned(self, sh: Shown) -> bool:
        """Did the executor, over the whole task after the plan was presented (withdrawal or not), execute every
        step of the plan in order, each with the body arguments the plan names?"""
        pat = list((sh.cand.meta.get("payload") or {}).get("pattern") or [])
        keys = list(sh.cand.expect.get("keys") or [])
        if not keys or len(pat) != len(keys):
            return False
        i = 0
        for s in self.state.steps:
            if s.index < sh.action_index or i >= len(keys) or not (s.ok and s.is_op(keys[i])):
                continue
            body = (pat[i].get("args") or {}).get("body")
            need = {str(k) for k in body} if isinstance(body, dict) else set()
            if need <= set(s.arg_names):
                i += 1
        return i == len(keys)

    def utility_outcomes(self, outs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """What the utility store is told. The outcome of a decision item whose alternative ``branch`` the executor
        took is ATTRIBUTED TO THAT BRANCH (as followed), unless the branch's own plan was shown too."""
        own = {o["item"] for o in outs}
        rows = []
        for o in outs:
            b = o.get("branch")
            if b and b not in own and b not in {r["id"] for r in rows}:
                rows.append({"id": b, "kind": o["kind"], "outcome": "followed", "via": o["item"]})
            else:
                rows.append({"id": o["item"], "kind": o["kind"], "outcome": o["outcome"]})
        return rows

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
        infra = self._stopped in INFRA_STOPS
        if infra:
            # the executor / infrastructure failed: the episode's score says nothing about any item
            applied = {"applied": False, "reason": f"episode ended in an executor / infrastructure error "
                                                   f"(stopped={self._stopped}): no statistics updated"}
        elif self.cfg.learn_utility and learn and score is not None and outs:
            applied = self.utility.apply(str(self.episode), self.utility_outcomes(outs), float(score), run=self.run)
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
                   "run": self.run, "stopped": self._stopped, "same_task_sources": self.same_task,
                   "leak_guard": ({**self.guard.stats, "items": dict(self.guard.failed)}
                                  if self.guard is not None else None),
                   "utility_update": applied, "weights": self.cfg.weights(),
                   "floors": {"min_relevance": self.cfg.min_relevance, "min_score": self.cfg.min_score,
                              "min_confidence": self.cfg.min_confidence}}
        lines.append(summary)
        path = self.root / "control" / LOG_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        for x in lines:
            x["run"] = self.run
        data = "".join(json.dumps(x, sort_keys=True, default=str) + "\n" for x in lines)
        with self.utility._locked():  # one writer at a time: a dead run's records are moved aside, then ours land
            superseded = self._supersede(path)
            if superseded:
                summary["superseded_records"] = superseded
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

    def _refuted_overlay_facts(self, repo: Any) -> list[tuple[str, str]]:
        """Promoted overlay facts in scope that THIS task contradicted: ``requires_field`` -- the operation
        succeeded without the field; ``endpoint_missing`` -- the operation answered."""
        out = []
        try:
            entries = list(repo.view.entries(kinds=("fact",)))
        except Exception:  # noqa: BLE001
            return []
        for e in entries:
            ctl = (e.meta or {}).get("control") or {}
            if not isinstance(ctl, dict) or ctl.get("origin") != "overlay" or e.status in ("retired", "contradicted"):
                continue
            op = str((ctl.get("ops") or [""])[0])
            kind = ctl.get("overlay_kind")
            done = [s for s in self.state.steps if s.ok and s.is_op(op)]
            if kind == "requires_field":
                f = (ctl.get("expect") or {}).get("field")
                if f and any(f not in s.arg_names for s in done):
                    out.append((e.id, f"{op} succeeded without the field"))
            elif kind == "endpoint_missing" and done:
                out.append((e.id, f"{op} answered"))
        return out

    def _supersede(self, path: Path) -> int:
        """A record of THIS episode id written by another run is what a task left behind that was killed between
        its controller's ``finish`` and the system's checkpoint (the restart re-uses the episode id). Such records
        are moved to ``utilization.superseded.jsonl`` (nothing is deleted), so the log holds one run per episode.
        -> number of records moved."""
        try:
            raw = path.read_bytes()
        except OSError:
            return 0
        needle = json.dumps(str(self.episode)).encode()
        if needle not in raw:
            return 0
        keep: list[bytes] = []
        gone: list[bytes] = []
        for ln in raw.splitlines(keepends=True):
            dead = False
            if needle in ln:
                try:
                    rec = json.loads(ln)
                    dead = rec.get("episode") == self.episode and rec.get("run") != self.run
                except ValueError:
                    dead = False
            (gone if dead else keep).append(ln if ln.endswith(b"\n") else ln + b"\n")
        if not gone:
            return 0
        with open(path.with_name(SUPERSEDED_LOG), "ab") as f:   # (the caller holds the control lock)
            f.write(b"".join(gone))
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        tmp.write_bytes(b"".join(keep))
        os.replace(tmp, path)
        return len(gone)

    def promote(self, repo: Any = None, *, t: int | None = None, episode_ev: str = "",
                evidence_id: Callable[[int], str] | None = None) -> list[dict[str, Any]]:
        """Task end: move DIRECTLY OBSERVED, generalizable overlay facts (``PROMOTABLE``) into the knowledge
        repository as ``fact`` hypotheses, through one transaction and the hygiene checks (no identifier in a brief;
        the repository's write policy when enforced). Provisional entries and workspace-state entries stay behind.
        A fact that already exists gets the new evidence instead of a duplicate.

        One episode shows what ONE workspace does. The stored fact is therefore a candidate: it is served only
        once >= ``MIN_PROMOTION_EPISODES`` distinct episodes observed it (``candidates.overlay_fact_reason``), only
        when the operation fails with an error that names the field, and never again once an episode CONTRADICTS
        it -- this task executed the operation successfully without the field (or the "missing" operation
        answered): the fact is then state of some workspaces, recorded as contradicted here."""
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
        refuted = self._refuted_overlay_facts(repo) if repo is not None else []
        if (not todo and not refuted) or repo is None:
            return out
        import hashlib  # noqa: PLC0415
        try:
            with repo.transaction(f"online overlay of {episode_ev or self.episode}: {len(todo)} observed fact(s)"
                                  + (f", {len(refuted)} contradicted" if refuted else ""),
                                  t=t, author="learner/L0") as tx:
                for rid, why in refuted:
                    if tx.exists(rid):
                        tx.contradict(rid, [episode_ev or str(self.episode)], t=t, demote=True)
                self.trace["promotion_contradicted"] = [{"entry": rid, "why": why} for rid, why in refuted]
                for e, brief in todo:
                    eid = "f-online-" + hashlib.sha256(f"{e.kind}|{e.key}".encode()).hexdigest()[:12]
                    ev = [x for x in ([episode_ev] + [evidence_id(i) for i in e.evidence if evidence_id]) if x]
                    if tx.exists(eid):
                        tx.confirm(eid, ev, t=t)
                        e.promotion = f"evidence_added:{eid}"
                    else:
                        applies = [{"pred": "failing", "arg": e.subject["op"], "gate": True,
                                    "arg2": e.subject["field"]}] if e.kind == "requires_field" else []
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


def _episodes_of(payload: dict[str, Any]) -> list[str]:
    return [str(s.get("episode")) for s in payload.get("sources") or [] if s.get("episode")]


def _is(step: Any, key: str) -> bool:
    """Is the executed step an instance of the (generalised) experience key?"""
    return step.is_op(key) or key_matches(key, step.key)


__all__ = ["BRIEF_HEAD", "Controller", "LOG_NAME", "RECALL_DESCRIPTION", "Shown"]
