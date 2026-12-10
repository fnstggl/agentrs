"""Runtime adapter: the world model as a ``swm2.runtime`` plugin (ARCHITECTURE_V2 §4, L0/L1).

* ``before_action``: build the query from this task's observable-state tracker and record the prediction (L0).
* ``after_action``: turn the runtime ``Transition`` into a world-model transition, ``observe`` it (scoring,
  surprise events, LLM-free revision) and, when a surprise reaches ``note_bits`` (-log2 p of what happened), return
  an in-task note for the executor (criterion E): what was expected, what happened, the competing rules, and the
  most informative safe probe if one is known.
* ``tools``: ``wm_predict(action, args)`` -- a counterfactual query on the current observable state.
* ``feedback(task_id, reward)``: late scalar feedback, attached to the task's decision transition via ``amend``.

The plugin duck-types the runtime protocol (``name``, ``brief``, ``tools``, ``before_action``, ``after_action``,
``on_task_end``) and imports ``swm2.runtime`` lazily, so ``swm2.wm`` has no hard dependency on it.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from .features import EpisodeState, classify_obs
from .model import ReadClassifier, WorldModel
from .records import Prediction, Transition


class WMPlugin:
    name = "wm"

    def __init__(self, wm: WorldModel | None = None, *, note_bits: float = 2.0, max_note_chars: int = 600,
                 env: str = "", is_read: Callable[[str], bool] | None = None) -> None:
        """``is_read``: the environment's read-vs-write classifier for action keys (which transitions are writes,
        so that late feedback and read-revealed effects attach to the right one). Default: the world model's own
        (``WorldModel(is_read=...)``, itself defaulting to the action-name prefix rule)."""
        self.wm = wm or WorldModel()
        self.is_read = ReadClassifier(is_read) if is_read is not None else self.wm.is_read
        self.note_bits = note_bits
        self.max_note_chars = max_note_chars
        self.env = env
        self.states: dict[str, EpisodeState] = {}
        self.pending: dict[str, tuple[Any, Prediction]] = {}
        self.writes: dict[str, list[str]] = {}  # task -> ids of its state-changing transitions
        self.reports: list[Any] = []

    # ------------------------------------------------------------------ runtime hooks
    def brief(self, task: Any) -> str:
        self.states[task.id] = EpisodeState(t=_task_time(task), is_read=self.is_read)
        return ""

    def tools(self, task: Any) -> list[Any]:
        from swm2.runtime.loop import ToolResult, ToolSpec  # lazy: optional dependency

        def handler(ctx: Any, args: dict[str, Any]) -> Any:
            pred = self.predict(ctx.task.id, str(args.get("action", "")), dict(args.get("args") or {}))
            return ToolResult(True, json.dumps(pred.to_contract(), default=str)[:2000])

        return [ToolSpec(name="wm_predict", plugin=self.name, handler=handler,
                         description="Predict what an action would do in the current state (error or ok, "
                                     "effects, feedback), with confidence and the rules behind it. Does not act.",
                         parameters={"type": "object", "properties": {
                             "action": {"type": "string"}, "args": {"type": "object"}}, "required": ["action"]})]

    def before_action(self, ctx: Any, action: str, args: dict[str, Any]) -> None:
        tid = ctx.task.id
        st = self._state(ctx.task)
        q = st.query(action, args)
        self.pending[tid] = (q, self.wm.predict(q))

    def after_action(self, ctx: Any, tr: Any) -> str | None:
        tid = ctx.task.id
        st = self._state(ctx.task)
        q, pred = self.pending.pop(tid, (None, None))
        if q is None or q.action != tr.action:
            q = st.query(tr.action, tr.args)
            pred = self.wm.predict(q)
        status, shape, _ = classify_obs(tr.observation)
        outcome: dict[str, Any] = {"status": status, "shape": shape}
        effects = st.observe(tr.action, tr.args, tr.observation)
        if effects and self.is_read(tr.action) and self.writes.get(tid):
            self.wm.amend(self.writes[tid][-1], effects)  # a read revealed what the last write did
        elif effects:
            outcome.update(effects)
        wtr = Transition(id=f"{self.env or tr.env}:{tid}:{tr.step}", episode=str(tid), step=tr.step, action=tr.action,
                         args=dict(tr.args or {}), pre=q.pre, outcome=outcome, t=q.t,
                         obs=tr.observation[:2000] if tr.action in self.wm.cfg.doc_actions else tr.observation[:300],
                         env=self.env or tr.env, source={"source": getattr(tr, "source", "")})
        if not self.is_read(tr.action):
            self.writes.setdefault(tid, []).append(wtr.id)
        rep = self.wm.observe(wtr, prediction=Prediction(tr.action, tr.args, q.t,
                                                         {k: pred.targets[k] for k in outcome if k in pred.targets}))
        self.reports.append(rep)
        return self._note(rep)

    def on_task_end(self, ctx: Any, episode: Any) -> None:
        self.pending.pop(ctx.task.id, None)

    # ------------------------------------------------------------------ API used by the learner / protocol
    def predict(self, task_id: str, action: str, args: dict[str, Any]) -> Prediction:
        st = self.states.get(task_id) or EpisodeState(is_read=self.is_read)
        return self.wm.predict(st.query(action, args))

    def feedback(self, task_id: str, reward: float) -> Any:
        """Scalar episode feedback -> ``reward`` of the task's decision transition (its last write)."""
        ids = self.writes.get(task_id)
        if not ids:
            return None
        return self.wm.amend(ids[-1], {"reward": reward})

    # ------------------------------------------------------------------ helpers
    def _state(self, task: Any) -> EpisodeState:
        if task.id not in self.states:
            self.states[task.id] = EpisodeState(t=_task_time(task), is_read=self.is_read)
        return self.states[task.id]

    def _note(self, rep: Any) -> str | None:
        evs = [e for e in rep.events if e.kind == "mispredicted" and e.score >= self.note_bits]
        evs += [e for e in rep.events if e.kind == "novel" and e.target == "status" and str(e.observed).startswith("err")]
        if not evs:
            return None
        lines = []
        for e in evs[:2]:
            if e.kind == "mispredicted":
                lines.append(f"{e.action}: expected {e.target}={json.dumps(e.predicted, default=str)} "
                             f"(p of what happened {e.p_observed:.2f}), observed {json.dumps(e.observed, default=str)}.")
            else:
                lines.append(f"{e.action}: first time seeing {json.dumps(e.observed, default=str)}.")
            alts = [self.wm.hyps[h].text() for h in e.new_hypothesis_ids[:2] if h in self.wm.hyps]
            if alts:
                lines.append("candidate explanations: " + " | ".join(alts))
        return (" ".join(lines))[: self.max_note_chars]


def _task_time(task: Any) -> float | None:
    meta = getattr(task, "meta", None) or {}
    t = meta.get("t") if isinstance(meta, dict) else None
    return float(t) if isinstance(t, (int, float)) else None
