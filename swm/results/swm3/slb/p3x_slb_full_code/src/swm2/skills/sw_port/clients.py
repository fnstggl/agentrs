"""Builder / executor split, budget knobs and the run guard of the SkillWeaver port.

* The BUILDER model (proposer, synthesizer, judge, repair, slot filling) and the EXECUTOR model (the agent that runs
  tasks) are configured independently (``Clients``): two objects with the ``swm.llm.LLMClient.chat`` interface.
* Every call goes through the hash-chained ``swm2.skills.llmlog.LLMCallLog``:
    - builder calls are logged ONCE each, by ``synthesis.call_logged`` (purposes ``skill_synthesize`` /
      ``skill_repair`` for code, ``sw_*`` for the rest), with the nonce / origin / prompt digest the cost-ledger
      cross-check needs -- the builder wrapper here only guards, it never logs (a second log line for the same
      nonce would break ``SkillLibrary.verify_provenance`` in production);
    - executor calls are logged by ``LoggedExecutor`` into their own call log (full messages, so a live call can be
      matched to its ledger row by ``LedgerIndex.match``).
* ``RunGuard`` follows the existing guard pattern (``experiments/p2/acceptance.py`` ``LiveGuard``,
  ``experiments/p2/neo_ab/guards.py``): a hard dollar cap per run (own tally, and for live clients the cost ledger
  of their run ids), refusal in the DeepSeek peak windows (01-04 and 06-10 UTC, Mon-Fri; live clients only), and
  ``swm.llm.BudgetExceeded`` when tripped. The per-task knobs: builder tokens per task (``TaskBudgetExceeded``: the
  loop stops building for that task and moves on) and practice episodes per task (enforced by the loop).
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import uuid
from pathlib import Path
from typing import Any, Callable

from swm.llm import BudgetExceeded

from ..llmlog import LLMCallLog, base_llm, finish_reason, messages_sha, origin_of

PEAK_HOURS = set(range(1, 4)) | set(range(6, 10))       # DeepSeek peak, UTC, Mon-Fri (swm/llm.py)


def is_peak(now: _dt.datetime | None = None) -> bool:
    now = now or _dt.datetime.now(_dt.timezone.utc)
    return now.weekday() < 5 and now.hour in PEAK_HOURS


class TaskBudgetExceeded(BudgetExceeded):
    """The builder-token budget of the current stream task is used up (not fatal for the run)."""


@dataclasses.dataclass
class SWBudget:
    """Budget knobs. ``practice_episodes`` caps ALL executor episodes the loop adds per stream task (natural pool
    runs first, then stream re-attempts, then SkillWeaver synthetic practice); the three sub-caps split it."""
    practice_episodes: int = 6
    pool_episodes: int = 4                 # natural: executor runs on practice-pool tasks
    reattempts: int = 1                    # stream re-attempts with a candidate skill (diagnostic)
    synthetic: int = 2                     # SkillWeaver practice (practice_judged)
    builder_tokens_per_task: int = 120_000
    run_cap_usd: float = 5.0
    refuse_peak: bool = True               # live clients only
    sw_attempts: int = 3                   # SkillWeaver violation-retry attempts per synthesis (upstream: 10)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class RunGuard:
    def __init__(self, budget: SWBudget, *, now: Callable[[], _dt.datetime] | None = None):
        self.budget = budget
        self.now = now or (lambda: _dt.datetime.now(_dt.timezone.utc))
        self.spent: dict[str, float] = {"builder": 0.0, "executor": 0.0}
        self.tokens: dict[str, int] = {"builder": 0, "executor": 0}
        self.calls: dict[str, int] = {"builder": 0, "executor": 0}
        self.live_run_ids: set[str] = set()
        self.tripped: str | None = None
        self.task: str = ""
        self.task_tokens = 0
        self.task_tripped: str | None = None
        self.refusals: list[str] = []

    # -------------------------------------------------------------------------------------------- per task
    def begin_task(self, ref: str) -> None:
        self.task, self.task_tokens, self.task_tripped = ref, 0, None

    # -------------------------------------------------------------------------------------------- spend
    def ledger_spend(self) -> float:
        if not self.live_run_ids:
            return 0.0
        from swm.llm import ledger_spend
        return sum(ledger_spend(run_id=r) for r in self.live_run_ids)

    def total(self) -> float:
        return max(sum(self.spent.values()), self.ledger_spend())

    def _refuse(self, why: str, *, task: bool = False) -> None:
        self.refusals.append(why)
        if task:
            self.task_tripped = self.task_tripped or why
            raise TaskBudgetExceeded(why)
        self.tripped = self.tripped or why
        raise BudgetExceeded(self.tripped)

    def before(self, role: str, llm: Any) -> None:
        live = origin_of(llm) == "live"
        if live:
            rid = str(getattr(base_llm(llm), "run_id", "") or "")
            if rid:
                self.live_run_ids.add(rid)
        if self.tripped:
            raise BudgetExceeded(self.tripped)
        if live and self.budget.refuse_peak and is_peak(self.now()):
            self._refuse(f"peak hour {self.now().hour:02d} UTC: live calls refused")
        tot = self.total()
        if tot >= self.budget.run_cap_usd:
            self._refuse(f"run cap ${self.budget.run_cap_usd:.4f} reached (${tot:.4f})")
        if role == "builder":
            if self.task_tripped:
                raise TaskBudgetExceeded(self.task_tripped)
            cap = self.budget.builder_tokens_per_task
            if cap and self.task_tokens >= cap:
                self._refuse(f"builder token budget of task {self.task} used ({self.task_tokens} >= {cap})",
                             task=True)

    def after(self, role: str, usage: Any) -> None:
        c = float(getattr(usage, "cost_usd", 0.0) or 0.0)
        t = int(getattr(usage, "prompt_tokens", 0) or 0) + int(getattr(usage, "completion_tokens", 0) or 0)
        self.spent[role] = self.spent.get(role, 0.0) + c
        self.tokens[role] = self.tokens.get(role, 0) + t
        self.calls[role] = self.calls.get(role, 0) + 1
        if role == "builder":
            self.task_tokens += t

    def summary(self) -> dict[str, Any]:
        return {"spent_usd": {k: round(v, 6) for k, v in self.spent.items()}, "total_usd": round(self.total(), 6),
                "tokens": dict(self.tokens), "calls": dict(self.calls), "tripped": self.tripped,
                "refusals": self.refusals[-10:], "run_cap_usd": self.budget.run_cap_usd,
                "live_run_ids": sorted(self.live_run_ids)}


class GuardedLLM:
    """The builder model behind the run guard. Pass-through otherwise (``.llm`` keeps the wrapped model, so
    ``llmlog.origin_of`` / ``base_llm`` see through it). It does NOT log: ``synthesis.call_logged`` logs each call."""

    def __init__(self, llm: Any, guard: RunGuard, role: str = "builder"):
        self.llm, self.guard, self.role = llm, guard, role
        self.alias = getattr(llm, "alias", "?")

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        self.guard.before(self.role, self.llm)
        res = self.llm.chat(messages, **kw)
        self.guard.after(self.role, getattr(res, "usage", None))
        return res

    @property
    def run_id(self) -> str:
        return str(getattr(base_llm(self.llm), "run_id", "") or "")


class LoggedExecutor:
    """The executor model behind the run guard, every call logged (``purpose`` as the runtime passes it, "act")."""

    def __init__(self, llm: Any, log: LLMCallLog, guard: RunGuard, *, learner_run: str, role: str = "executor"):
        self.llm, self.log, self.guard, self.learner_run, self.role = llm, log, guard, learner_run, role
        self.alias = getattr(llm, "alias", "?")
        self.call_ids: list[str] = []

    def chat(self, messages: list[dict[str, Any]], *, purpose: str, tools: list[dict[str, Any]] | None = None,
             max_tokens: int = 4096, meta: dict[str, Any] | None = None, **kw: Any) -> Any:
        origin = origin_of(self.llm)
        m = {**(meta or {}), "nonce": uuid.uuid4().hex[:20], "origin": origin, "msgs_sha": messages_sha(messages),
             "role": self.role}
        run_id = str(getattr(base_llm(self.llm), "run_id", "") or "")
        try:
            self.guard.before(self.role, self.llm)
            res = self.llm.chat(messages, purpose=purpose, tools=tools, max_tokens=max_tokens, meta=m, **kw)
        except Exception as e:  # noqa: BLE001 -- a refused / failed call is logged, never hidden
            self.call_ids.append(self.log.record(purpose=purpose, model=self.alias, messages=messages,
                                                 max_tokens=max_tokens, status="failed",
                                                 error=f"{type(e).__name__}: {e}"[:500], learner_run=self.learner_run,
                                                 meta=m, llm_run_id=run_id))
            raise
        usage = getattr(res, "usage", None)
        self.guard.after(self.role, usage)
        self.call_ids.append(self.log.record(
            purpose=purpose, model=self.alias, messages=messages, max_tokens=max_tokens, text=res.text or "",
            reasoning=getattr(res, "reasoning", "") or "", finish=finish_reason(res),
            tool_calls=list(getattr(res, "tool_calls", None) or []),
            usage=(usage.as_dict() if hasattr(usage, "as_dict") else {}), status="ok",
            learner_run=self.learner_run, meta=m, llm_run_id=run_id))
        return res


@dataclasses.dataclass
class Clients:
    builder: GuardedLLM
    executor: LoggedExecutor
    builder_log: LLMCallLog
    executor_log: LLMCallLog
    guard: RunGuard


def make_clients(builder_llm: Any, executor_llm: Any, root: str | Path, *, learner_run: str,
                 budget: SWBudget | None = None, builder_log: LLMCallLog | None = None,
                 now: Callable[[], _dt.datetime] | None = None) -> Clients:
    """Wrap two independently configured models. ``builder_log``: the library's call log (skill provenance is
    verified against it); default ``<root>/builder_calls.jsonl``. The executor log is ``<root>/executor_calls.jsonl``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    guard = RunGuard(budget or SWBudget(), now=now)
    blog = builder_log or LLMCallLog(root / "builder_calls.jsonl")
    elog = LLMCallLog(root / "executor_calls.jsonl")
    return Clients(GuardedLLM(builder_llm, guard, "builder"),
                   LoggedExecutor(executor_llm, elog, guard, learner_run=learner_run), blog, elog, guard)


def live_clients(*, run_id: str, run_cap_usd: float, builder_alias: str = "ds-pro",
                 executor_alias: str = "ds-flash") -> tuple[Any, Any]:  # pragma: no cover - never called in tests
    """The two live models for a pilot (PAID calls; the caller wraps them with ``make_clients`` and its guard)."""
    from swm.llm import LLMClient
    return (LLMClient(builder_alias, run_id=run_id, run_cap_usd=run_cap_usd, thinking=False),
            LLMClient(executor_alias, run_id=run_id, run_cap_usd=run_cap_usd, thinking=False))


__all__ = ["SWBudget", "RunGuard", "GuardedLLM", "LoggedExecutor", "Clients", "make_clients", "live_clients",
           "TaskBudgetExceeded", "is_peak", "PEAK_HOURS"]
