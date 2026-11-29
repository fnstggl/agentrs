"""cam_live.runtime.budget — adaptive, progress-aware soft budgets (workstream AR, operator directive 2026-11-29e).

A task whose ``limits.adaptive.enabled`` is true treats its ``duration_s``, ``compute_s``, ``max_decisions`` and
``max_external_actions`` as *initial* budgets. When one of them is reached, and every ``review_every_decisions``
decisions, the runtime reviews the last W decisions from its own records (never from what the learner claims):

* **new results**: environment actions whose result fingerprint (status, failure, observation text and quantities,
  volatile parts removed) was not returned before in this objective;
* **repetition**: environment actions that repeat an earlier (operation, arguments) with an identical result;
* **verified effects**: executed world changes (``external_write`` tools) that the environment confirmed
  (``ActionResult.verified``) and that were not such a repeat; and a rise of the verifier's signed value.

Internal bookkeeping (``internal.*`` operations) and waits are not environment actions: they count neither way.
Raw activity, tool execution or spent compute is never progress.

Progress extends the reached budget by ``extend_fraction`` of its initial value (``budget_extended``). A review
without progress (``budget_review_stalled``) gives the learner a factual observation of its resource use and is
tolerated ``probation_reviews`` times in a row (a reached budget is extended once more on probation); the next one
stops the objective at a checkpoint with status ``exhausted`` and reason ``stalled: ...``. The objective is also
stopped at a checkpoint ``stop_before_window_end_s`` before the signed authorization window ends.

Hard bounds are not here: money, the authorization window and the hourly external-action rate are enforced by the
authorization service (``harness/auth/limits.py``), which ignores the soft totals of an adaptive task. Nothing the
learner sends reaches this module except through the results of the actions it chose.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from ..contracts import ActionResult, ActionSpec, Modality, TaskSpec
#: TaskSpec.resources key that carries the task file's ``limits.adaptive`` block (the Limits contract has a fixed
#: set of numeric fields; the TaskSpec hash, and so the operator's signed record, covers the block)
from .tasks import ADAPTIVE_KEY
#: the soft totals of an adaptive task (initial budgets); money is never one
SOFT = ("duration_s", "compute_s", "max_decisions", "max_external_actions")
STALLED, WINDOW = "stalled", "authorization_window"
_RING = 256
_SEEN = 4000
#: volatile parts of a result (times, ids, long numbers, timing decimals), as agent.result_signature removes them
_VOLATILE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?Z?|(?=[0-9a-f]*\d)[0-9a-f]{8,}|\d{5,}|\d+\.\d{3,}")


@dataclass
class AdaptiveSettings:
    enabled: bool = False
    review_every_decisions: int = 12      # W: the review window, and the period of the regular reviews
    extend_fraction: float = 0.5          # an extension adds this share of the budget's initial value
    min_new_share: float = 0.25           # progress: at least this share of the window's actions returned new results
    max_repeat_share: float = 0.5         # ... and at most this share repeated an earlier action with the same result
    probation_reviews: int = 1            # stalled reviews in a row that are tolerated (one probation extension)
    external_actions_per_hour: float = 0.0   # hard rate, enforced by the authorization service (required)
    stop_before_window_end_s: float = 600.0  # stop at a checkpoint this long before the authorization window ends

    @classmethod
    def from_task(cls, task: TaskSpec) -> Optional["AdaptiveSettings"]:
        """The task's adaptive settings, or None for a task with fixed limits (the behaviour before AR)."""
        res = task.resources if isinstance(task.resources, dict) else {}
        raw = res.get(ADAPTIVE_KEY)
        if not isinstance(raw, dict) or raw.get("enabled") is not True:
            return None
        s = cls()
        for k, v in raw.items():
            if hasattr(s, k) and not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                setattr(s, k, type(getattr(s, k))(v))
        s.enabled = True
        s.review_every_decisions = max(1, int(s.review_every_decisions))
        s.probation_reviews = max(0, int(s.probation_reviews))
        s.extend_fraction = max(0.0, float(s.extend_fraction))
        return s

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def result_fingerprint(result: ActionResult) -> str:
    """What an execution produced (the normalisation of ``agent.result_signature``): two results with the same
    fingerprint told the learner nothing new."""
    parts = [str(result.status), str(result.failure_class), str(result.failure_detail or "")]
    for o in list(result.observations or [])[:3]:
        parts.append(str(getattr(o, "text", "") or "")[:1500])
        parts += [f"{q.name}={q.value}" for q in list(getattr(o, "quantities", []) or [])[:12]]
    text = re.sub(r"\bin \d+ s\b", "in # s", _VOLATILE.sub("#", "\n".join(parts)))
    return hashlib.sha256(" ".join(text.split()).encode("utf-8", "replace")).hexdigest()[:20]


def action_key(a: ActionSpec) -> str:
    """The operation with its arguments (target and steps included), independent of ids."""
    def core(x: ActionSpec) -> Dict[str, Any]:
        return {"op": x.operation, "args": x.arguments, "target": x.target,
                "steps": [core(s) for s in (x.steps or [])]}
    return hashlib.sha256(json.dumps(core(a), sort_keys=True, default=str).encode()).hexdigest()[:20]


class Budget:
    """The soft budgets of one objective and the evidence their reviews read (persisted in the sealed state)."""

    def __init__(self, task: TaskSpec, settings: AdaptiveSettings):
        self.settings = settings
        lim = task.limits
        init = {f: float(getattr(lim, f, 0.0) or 0.0) for f in SOFT}
        self.s: Dict[str, Any] = {
            "objective_id": task.objective_id, "initial": init, "limits": dict(init), "extensions": [],
            "n_extensions": 0, "reviews": 0, "stalled": 0, "last_review_decisions": 0, "verified_at_review": None,
            "stop": "", "stop_reason": "", "window_end": None, "window_checked_at": None,
            "ring": [], "seen_results": [], "seen_repeats": []}

    # -- persistence ---------------------------------------------------------------------------------------------
    def to_state(self) -> Dict[str, Any]:
        return self.s

    def load(self, st: Any) -> None:
        if isinstance(st, dict) and st.get("objective_id") == self.s["objective_id"]:
            self.s.update({k: v for k, v in st.items() if k in self.s})

    def summary(self) -> Dict[str, Any]:
        s = self.s
        return {"settings": self.settings.to_dict(), "initial": s["initial"], "limits": s["limits"],
                "extensions": s["extensions"][-5:], "n_extensions": s["n_extensions"], "reviews": s["reviews"],
                "stalled_reviews_in_a_row": s["stalled"], "stop": s["stop_reason"], "window_end": s["window_end"]}

    # -- limits --------------------------------------------------------------------------------------------------
    def limit(self, name: str) -> float:
        return float(self.s["limits"].get(name, 0.0))

    def extend(self, name: str, used: float, why: str, decisions: int, now: float) -> Dict[str, Any]:
        init = float(self.s["initial"].get(name, 0.0))
        block = init * self.settings.extend_fraction
        old = self.limit(name)
        new = max(old, used) + block
        if name in ("max_decisions", "max_external_actions"):
            new = float(math.ceil(new))
        self.s["limits"][name] = new
        ext = {"limit": name, "from": old, "to": new, "block": block, "why": why, "at": now, "decisions": decisions}
        self.s["extensions"] = (self.s["extensions"] + [ext])[-50:]
        self.s["n_extensions"] += 1
        return ext

    # -- evidence ------------------------------------------------------------------------------------------------
    def note(self, action: ActionSpec, result: ActionResult, kind: str, external_write: bool) -> None:
        """One decision's result (waits are not recorded). Idempotent per action id (journal replay)."""
        ring: List[Dict[str, Any]] = self.s["ring"]
        if any(e["action_id"] == action.action_id for e in ring[-64:]):
            return
        internal = action.modality == Modality.INTERNAL or action.operation.startswith("internal.")
        executed = kind == "execute" and str(result.status) in ("ok", "failed", "timeout")
        fp = result_fingerprint(result)
        rep_key = action_key(action) + ":" + fp
        new = repeat = effect = False
        if not internal:
            repeat = rep_key in self.s["seen_repeats"]
            new = executed and fp not in self.s["seen_results"]
            effect = (executed and str(result.status) == "ok" and result.verified is True and external_write
                      and not repeat)
            if fp not in self.s["seen_results"]:
                self.s["seen_results"] = (self.s["seen_results"] + [fp])[-_SEEN:]
            if not repeat:
                self.s["seen_repeats"] = (self.s["seen_repeats"] + [rep_key])[-_SEEN:]
        ring.append({"action_id": action.action_id, "op": action.operation[:80], "internal": internal,
                     "executed": executed, "status": str(result.status)[:16], "new": new, "repeat": repeat,
                     "effect": effect})
        self.s["ring"] = ring[-_RING:]

    def assess(self, verified_value: Optional[float]) -> Dict[str, Any]:
        """Progress over the last W recorded decisions (facts only; see the module docstring)."""
        st = self.settings
        window = self.s["ring"][-st.review_every_decisions:]
        acts = [e for e in window if not e["internal"]]
        n = len(acts)
        n_new = sum(1 for e in acts if e["new"])
        n_rep = sum(1 for e in acts if e["repeat"])
        n_eff = sum(1 for e in acts if e["effect"])
        prev = self.s["verified_at_review"]
        gain = (verified_value - prev) if (verified_value is not None and prev is not None) else 0.0
        new_share, rep_share = (n_new / n if n else 0.0), (n_rep / n if n else 0.0)
        progress = bool(n_eff > 0 or gain > 0 or (n > 0 and new_share >= st.min_new_share
                                                  and rep_share <= st.max_repeat_share))
        ops: Dict[str, int] = {}
        for e in acts:
            ops[e["op"]] = ops.get(e["op"], 0) + 1
        return {"progress": progress, "window_decisions": len(window), "environment_actions": n,
                "executed": sum(1 for e in acts if e["executed"]), "new_results": n_new, "repeats": n_rep,
                "verified_effects": n_eff, "verifier_gain": gain, "new_share": round(new_share, 4),
                "repeat_share": round(rep_share, 4), "operations": dict(sorted(ops.items(), key=lambda kv: -kv[1])[:8]),
                "thresholds": {"min_new_share": st.min_new_share, "max_repeat_share": st.max_repeat_share}}


def observation_text(ev: Dict[str, Any], used: Dict[str, float], outcome: str) -> str:
    """The factual observation a stalled review gives the learner: what its recent actions returned and what it
    used. No advice about what to do."""
    ops = ", ".join(f"{k} x{v}" for k, v in ev["operations"].items()) or "none"
    return (f"resource review: of the last {ev['window_decisions']} decisions, {ev['environment_actions']} were "
            f"environment actions ({ops}); {ev['new_results']} returned a result not returned before in this "
            f"objective; {ev['repeats']} repeated an earlier action (same operation and arguments) with the same "
            f"result; {ev['verified_effects']} made a change the environment confirmed. Used so far: "
            f"{used.get('compute_s', 0.0):.0f} compute seconds, {used.get('max_decisions', 0.0):.0f} decisions, "
            f"{used.get('max_external_actions', 0.0):.0f} external actions, {used.get('duration_s', 0.0):.0f} s. "
            f"{outcome}")
