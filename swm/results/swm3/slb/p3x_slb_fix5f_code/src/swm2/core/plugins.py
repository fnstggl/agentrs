"""Runtime plugins of the integrated system (``swm2.runtime`` plugin protocol).

* ``KnowledgePlugin`` -- push: a bounded briefing from ``repo.package`` (scope + task relevance, <= budget tokens);
  pull: the executor tool ``wm(name, args)`` served by ``swm2.knowledge.WMSession``.
* ``WorldModelRuntime`` -- wraps ``swm2.wm.WMPlugin``:
  - maps every primitive call to a world-model action key (``dev.action_key``; identity on the toy, method + route
    on AutomationBench) before the world model sees it;
  - L0 on every action: predict before, observe after (scoring, surprise events, LLM-free revision), with every
    prediction, outcome and event written to the episode trace;
  - L1 on a trigger: one ``InTaskLearner`` call; its note (plus the world model's own L0 note) is returned to the
    runtime, which appends it to the executor's next observation; the causal chain is logged;
  - ``wm_predict(action, args)`` executor tool (counterfactual query on the current observable state);
  - ``in_task=False`` turns in-task learning off for ablations: the world model is frozen during the task (queries
    use the task-start model and an observation-only state tracker), no notes are given, and the task's
    transitions are replayed through L0 after the task (so cross-task learning is unchanged).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, Callable

import re

from swm2.knowledge import TOOL_SPEC, Repository, WMSession
from swm2.knowledge.checklist import checklist_prefix
from swm2.knowledge.schema import ACTIVE_STATUSES, approx_tokens
from swm2.knowledge.serving import BRIEF_SEAM
from swm2.learner.levels import InTaskLearner
from swm2.runtime.loop import BasePlugin, ToolResult, ToolSpec
from swm2.wm import EpisodeState, Prediction, WMPlugin, classify_obs
from swm2.wm.features import is_read_action

Keyer = Callable[[str, dict[str, Any]], "tuple[str, dict[str, Any]]"]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def compact_prediction(p: Prediction | None) -> dict[str, Any]:
    if p is None:
        return {}
    out = {}
    for k, tp in sorted(p.targets.items()):
        if not tp.has_value:
            out[k] = {"value": None, "abstained": True}
            continue
        out[k] = {"value": tp.value, "p": round(tp.confidence, 4), "abstained": tp.abstained,
                  "hyps": list(tp.hypothesis_ids[:3])}
    return out


# ------------------------------------------------------------------------------------------ push-only serving
# swm2.knowledge.serving.build_package always writes two lines for its pull channel (the ``wm`` tool), even with
# include_reach=False: the catalog overflow line and the briefing seam. A push-only package (no tool channel, e.g.
# the SLB Method interface, which offers only text in the system prompt) rewrites both without the pull hint; both
# replacements are shorter, so the token bound still holds.
PULL_PHRASES = ("findable via wm search", "wm recall/read for more", "=== Reaching the knowledge repository ===",
                "One tool, wm(name, args)")
_OVERFLOW_RE = re.compile(r"\(\+(\d+) more entries in this scope -- still readable by id, findable via wm search\)")
PUSH_SEAM = "\n[briefing cut to fit the budget]"


def push_only_text(text: str) -> str:
    """The package text without the pull-channel lines (see ``PULL_PHRASES``)."""
    text = _OVERFLOW_RE.sub(lambda m: f"(+{m.group(1)} more entries not shown)", text)
    return text.replace(BRIEF_SEAM, PUSH_SEAM)


def mentions_pull(text: str) -> bool:
    """Does the text carry a line the package writes for the pull channel? (Entry briefs are learner-written content
    and are not inspected.)"""
    return any(p in text for p in PULL_PHRASES)


def package_is_empty(pkg: Any) -> bool:
    return not pkg.catalog_ids and not pkg.question_ids and not pkg.briefing_scopes


def push_package(repo_or_view: Any, *, task: str, scope: str, budget_tokens: int, now_t: int | None = None,
                 **kw: Any) -> tuple[str, Any]:
    """(text, package) of a push-only briefing: built with ``include_reach=False``, pull lines rewritten, ``""`` for
    an empty package; checked (never over budget, never mentions the pull channel). ``repo_or_view``: a
    ``Repository`` or a ``KnowledgeView`` (e.g. ``repo.view_at(sha)``)."""
    pkg = repo_or_view.package(task=str(task)[:2000], scope=scope, budget_tokens=budget_tokens, now_t=now_t,
                               include_reach=False, **kw)
    if package_is_empty(pkg):
        return "", pkg
    text = push_only_text(pkg.text)
    if approx_tokens(text) > budget_tokens:  # replacements only shorten; checked, not assumed
        raise AssertionError(f"push briefing over budget: {approx_tokens(text)} > {budget_tokens}")
    if mentions_pull(text):
        raise AssertionError("push briefing still carries a pull-channel line")
    return text, pkg


class KnowledgePlugin(BasePlugin):
    """Serves the knowledge package as the task briefing. ``push_only=False`` (default): the package with its pull
    channel (the ``wm`` tool, the reach section). ``push_only=True``: ``push_package`` text and no tool.
    ``context``: the agent's situation (field -> value), passed to every retrieval (package and pull channel) so
    entries whose ``Scope.where`` it violates are not served; ``SWMv2`` passes the episode's evidence id, so an
    episode-scoped entry (``where = {"episode": [<that episode>]}``, R2.2) is served only in its own episode."""

    name = "knowledge"

    def __init__(self, repo: Repository, scope: str, *, budget_tokens: int = 1500, now_t: int | None = None,
                 trace: dict[str, Any] | None = None, push_only: bool = False,
                 context: dict[str, Any] | None = None, checklist_mode: bool = False,
                 hidden: dict[str, Any] | None = None) -> None:
        self.repo = repo
        self.scope = scope
        self.context = dict(context or {})
        # ``hidden``: situation fields added to every retrieval but not to the recorded context (SWM3: experience
        # entries carry where={"experience": [...]} and are served by ExperiencePlugin, not by this package)
        self.retrieval_context = {**self.context, **dict(hidden or {})}
        self.budget = budget_tokens
        self.now_t = now_t
        self.trace = trace if trace is not None else {}
        self.session: WMSession | None = None
        self.push_only = push_only
        self.checklist_mode = checklist_mode

    def package(self, task: Any) -> Any:
        return self.repo.package(task=str(getattr(task, "instruction", ""))[:2000], scope=self.scope,
                                 budget_tokens=self.budget, now_t=self.now_t, include_reach=not self.push_only,
                                 context=self.retrieval_context or None)

    def text(self, task: Any) -> tuple[str, Any]:
        """(briefing text, package) as this plugin serves it."""
        if self.push_only:
            return push_package(self.repo, task=str(getattr(task, "instruction", "")), scope=self.scope,
                                budget_tokens=self.budget, now_t=self.now_t,
                                context=self.retrieval_context or None)
        pkg = self.package(task)
        return pkg.text, pkg

    def brief(self, task: Any) -> str:
        text, pkg = self.text(task)
        self.session = None if self.push_only else WMSession(self.repo, scope=self.scope, context=self.retrieval_context or None)
        # P3A recommendation 6: prepend a numbered procedural checklist when checklist_mode is on.
        checklist_text = ""
        if self.checklist_mode:
            entries = [self.repo.view.peek(i)
                       for i in self.repo.view.ids(statuses=ACTIVE_STATUSES)]
            entries = [e for e in entries if e is not None]
            checklist_text = checklist_prefix(entries)
            if checklist_text:
                text = checklist_text + "\n\n" + text
        self.trace["package"] = {"tokens": approx_tokens(text) if self.push_only else pkg.tokens,
                                 "budget": pkg.budget, "catalog_ids": pkg.catalog_ids,
                                 "question_ids": pkg.question_ids, "briefing_scopes": pkg.briefing_scopes,
                                 "omitted": pkg.omitted, "sha256": sha(text), "repo_head": self.repo.head,
                                 "push_only": self.push_only, "context": self.context,
                                 "checklist_items": len(checklist_text.splitlines()) - 1 if checklist_text else 0}
        self.trace.setdefault("pulls", [])
        return text

    def tools(self, task: Any) -> list[ToolSpec]:
        if self.push_only:
            return []
        fn = TOOL_SPEC["function"]

        def handler(ctx: Any, args: dict[str, Any]) -> ToolResult:
            if self.session is None:
                self.session = WMSession(self.repo, scope=self.scope, context=self.retrieval_context or None)
            out = self.session.tool_result(args)
            self.trace.setdefault("pulls", []).append({"turn": ctx.turn, "args": args, "chars": len(out),
                                                       "result": out[:500]})
            return ToolResult(True, out)

        return [ToolSpec(name=fn["name"], description=fn["description"], parameters=fn["parameters"],
                         handler=handler, plugin=self.name)]


class WorldModelRuntime(BasePlugin):
    name = "wm"

    def __init__(self, inner: WMPlugin, keyer: Keyer, *, in_task: bool = True, l1: InTaskLearner | None = None,
                 trace: dict[str, Any] | None = None, predict_tool: bool = True, env_tools: list[str] | None = None,
                 chain_prefix: str = "") -> None:
        self.inner = inner
        self.wm = inner.wm
        self.keyer = keyer
        self.in_task = in_task
        self.l1 = l1
        self.trace = trace if trace is not None else {}
        self.predict_tool = predict_tool
        self.env_tools = list(env_tools or [])
        self.chain_prefix = chain_prefix
        self.task: Any = None
        self.qstate: EpisodeState | None = None
        self._pending: tuple[str, dict[str, Any], Prediction] | None = None
        self.buffer: list[Any] = []
        for k in ("steps", "l1", "predict_calls", "replayed_events", "feedback_events"):
            self.trace.setdefault(k, [])

    # ------------------------------------------------------------------ runtime hooks
    def brief(self, task: Any) -> str:
        self.task = task
        self.inner.brief(task)
        self.qstate = EpisodeState(t=_t(task), is_read=self.wm.is_read)  # the env's read/write rule (adapter)
        self.buffer = []
        if self.l1 is not None:
            self.l1.reset_task(task.id)
        return ""

    def tools(self, task: Any) -> list[ToolSpec]:
        if not self.predict_tool:
            return []

        def handler(ctx: Any, args: dict[str, Any]) -> ToolResult:
            action = str(args.get("action", ""))
            a = args.get("args") or {}
            if not isinstance(a, dict):
                a = {}
            key, wargs = self.keyer(action, a)
            pred = self._predict(key, wargs)
            con = pred.to_contract()
            self.trace["predict_calls"].append({"turn": ctx.turn, "after_step": len(ctx.transitions) - 1,
                                                "action": action, "key": key, "args": wargs,
                                                "prediction": compact_prediction(pred), "rule_ids": con["rule_ids"]})
            return ToolResult(True, json.dumps(con, default=str)[:2000])

        return [ToolSpec(name="wm_predict", plugin=self.name, handler=handler,
                         description="Predict what an action would do in the current state (error or ok, effects, "
                                     "feedback), with confidence and the rules behind it. Does not act.",
                         parameters={"type": "object", "properties": {"action": {"type": "string"},
                                                                      "args": {"type": "object"}},
                                     "required": ["action"]})]

    def _predict(self, key: str, wargs: dict[str, Any]) -> Prediction:
        if self.in_task:
            return self.inner.predict(self.task.id, key, wargs)
        return self.wm.predict(self.qstate.query(key, wargs))

    def before_action(self, ctx: Any, action: str, args: dict[str, Any]) -> None:
        key, wargs = self.keyer(action, args)
        if self.in_task:
            self.inner.before_action(ctx, key, wargs)
            pred = self.inner.pending[ctx.task.id][1]
        else:
            pred = self.wm.predict(self.qstate.query(key, wargs))
        self._pending = (key, wargs, pred)

    def after_action(self, ctx: Any, tr: Any) -> str | None:
        key, wargs, pred = self._pending if self._pending else (*self.keyer(tr.action, tr.args), None)
        self._pending = None
        tr2 = dataclasses.replace(tr, action=key, args=wargs)
        status, shape, _ = classify_obs(tr.observation)
        rec: dict[str, Any] = {"step": tr.step, "turn": tr.turn, "source": tr.source, "action": tr.action,
                               "key": key, "args": wargs, "ok": tr.ok, "obs": tr.observation[:300],
                               "obs_sha": sha(tr.observation)[:16], "status": status,
                               "prediction": compact_prediction(pred)}
        note = None
        if self.in_task:
            note0 = self.inner.after_action(ctx, tr2)
            rep = self.inner.reports[-1]
            wtr = self.wm.store.transitions[rep.index]
            rec.update(id=rep.transition_id, outcome=dict(wtr.outcome),
                       events=[_ev(e) for e in rep.events], new_hypotheses=list(rep.new_hypotheses)[:20])
            parts = [f"L0: {note0}"] if note0 else []
            if self.l1 is not None:
                trig = self.l1.trigger(ctx.task.id, rep, key, status, is_read=bool(self.wm.is_read(key)),
                                       observation=tr.observation)
                if trig is not None:
                    cid = f"{self.chain_prefix}{ctx.task.id}-L1-{len(self.trace['l1']) + 1}"
                    recent = [{"action": s["key"], "args": s["args"], "obs": s["obs"]} for s in self.trace["steps"]]
                    recent.append({"action": key, "args": wargs, "obs": tr.observation[:300]})
                    res = self.l1.run(wm=self.wm, task=ctx.task, transition_id=rep.transition_id, trig=trig,
                                      recent=recent, tools=self.env_tools, chain_id=cid)
                    chain = {"chain_id": cid, "step": tr.step, "transition_id": rep.transition_id,
                             "surprise": trig, **res.as_dict(), "note_injected": bool(res.note)}
                    self.trace["l1"].append(chain)
                    rec["l1_chain"] = cid
                    if res.note:
                        parts.append(f"L1 ({cid}): {res.note}")
            note = " ".join(parts) or None
        else:
            self.qstate.observe(key, wargs, tr.observation)
            self.buffer.append(tr2)
            rec["id"] = f"{self.inner.env or tr.env}:{ctx.task.id}:{tr.step}"
        rec["note"] = note
        self.trace["steps"].append(rec)
        return note

    def on_task_end(self, ctx: Any, episode: Any) -> None:
        if not self.in_task and self.buffer:  # L0 replayed after the task: cross-task learning only
            self.inner.brief(ctx.task)
            for tr2 in self.buffer:
                self.inner.before_action(ctx, tr2.action, tr2.args)
                self.inner.after_action(ctx, tr2)
                rep = self.inner.reports[-1]
                self.trace["replayed_events"] += [_ev(e) for e in rep.events]
                for s in self.trace["steps"]:
                    if s["step"] == tr2.step:
                        s["outcome"] = dict(self.wm.store.transitions[rep.index].outcome)
            self.buffer = []
        self._close_chains()

    def feedback(self, task: Any, reward: float) -> list[dict[str, Any]]:
        rep = self.inner.feedback(task.id, reward)
        evs = [_ev(e) for e in rep.events] if rep is not None else []
        self.trace["feedback_events"] += evs
        return evs

    # ------------------------------------------------------------------ causal chains (criterion E)
    def _close_chains(self) -> None:
        steps = self.trace["steps"]
        for ch in self.trace["l1"]:
            k = ch["step"]
            src = next((s for s in steps if s["step"] == k), None)
            hyp = set(ch.get("accepted", [])) | set(ch.get("known", []))
            later = [s for s in steps if s["step"] > k]
            nxt = later[0] if later else None
            repeat = bool(nxt and src and nxt["key"] == src["key"]
                          and json.dumps(nxt["args"], sort_keys=True, default=str)
                          == json.dumps(src["args"], sort_keys=True, default=str))
            cited = []
            for s in later:
                ids = {h for v in (s.get("prediction") or {}).values() if isinstance(v, dict) for h in v.get("hyps", [])}
                if ids & hyp:
                    cited.append({"step": s["step"], "key": s["key"], "via": "pre-action prediction",
                                  "hyps": sorted(ids & hyp)})
            for pc in self.trace["predict_calls"]:
                if pc["after_step"] >= k and set(pc["rule_ids"]) & hyp:
                    cited.append({"after_step": pc["after_step"], "key": pc["key"], "via": "wm_predict tool",
                                  "hyps": sorted(set(pc["rule_ids"]) & hyp)})
            ch["later"] = {"next_action": ({"step": nxt["step"], "key": nxt["key"], "args": nxt["args"],
                                            "ok": nxt["ok"], "source": nxt["source"]} if nxt else None),
                           "repeated_failing_call": repeat, "changed": bool(nxt) and not repeat,
                           "later_steps": len(later), "hypothesis_cited_later": cited[:10]}
            # R2.5: chains are scored by outcome, not by "the next action differed". step_later_ok: did the action
            # that triggered the chain (same action key) succeed later in the episode? episode_score is filled in
            # by SWMv2 after evaluation.
            same = [s for s in later if src is not None and s["key"] == src["key"]]
            step_ok = any(s["ok"] for s in same) if same else None
            ch["outcome"] = {"step_later_ok": step_ok, "next_action_ok": (nxt["ok"] if nxt else None),
                             "resolved": bool(step_ok or (nxt and nxt["ok"])), "episode_score": None}


def _ev(e: Any) -> dict[str, Any]:
    return {"id": e.id, "kind": e.kind, "transition_id": e.transition_id, "target": e.target, "action": e.action,
            "observed": e.observed, "predicted": e.predicted,
            "p_observed": None if e.p_observed is None else round(e.p_observed, 4), "score": round(e.score, 3),
            "hypothesis_ids": list(e.hypothesis_ids)[:5], "new_hypothesis_ids": list(e.new_hypothesis_ids)[:5]}


def _t(task: Any) -> float | None:
    meta = getattr(task, "meta", None) or {}
    t = meta.get("t") if isinstance(meta, dict) else None
    return float(t) if isinstance(t, (int, float)) else None


__all__ = ["KnowledgePlugin", "WorldModelRuntime", "compact_prediction", "is_read_action", "sha"]
