"""Spend, time and pre-registration guards of the NEO harness.

* ``Guard`` (pattern of ``acceptance.LiveGuard`` and ``a_task_ablation.Guard``): wraps one ``swm.llm.LLMClient``
  and refuses a paid call once the ledger spend of its run id reaches the run cap, once all ``p2neo_live_*`` spend
  reaches the total cap, or in a DeepSeek peak window (01-04 and 06-10 UTC, Monday to Friday, as
  ``swm.llm._deepseek_is_peak``). A refusal trips the guard; the harness stops at the next task boundary and the
  incomplete units are reported, never imputed. The wrapped client keeps its own ``run_cap_usd`` as a second stop.
* ``require_pinned_ledger``: ``swm.llm`` must book to the track ledger file (acceptance.py's pinning).
* ``require_off_peak``: refuses to start a live command in a peak window.
* ``require_prereg``: a pre-registration file must exist, hash to the sha256 given on the command line, and be
  committed unchanged (git: tracked, no staged or unstaged change, ``HEAD:<path>`` has the same bytes). For the
  dev replication it must also name the partition hash. ``heldout_guard`` adds the held-out marker and then stops
  anyway: the held-out runner is a later, separate run and does not exist in round 3.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

from neo_ab.common import LEDGER, LIVE_PREFIX, TRACK


class GuardRefused(SystemExit):
    """A guard refused to start (exit status 2)."""

    def __init__(self, msg: str) -> None:
        super().__init__(f"refused: {msg}")
        self.msg = msg


# ============================================================================================== time
def is_peak(now: dt.datetime | None = None) -> bool:
    """DeepSeek peak pricing windows: 01:00-04:00 and 06:00-10:00 UTC, Monday to Friday."""
    now = now or dt.datetime.now(dt.timezone.utc)
    return now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10)


def require_off_peak(now: dt.datetime | None = None) -> None:
    if is_peak(now):
        raise GuardRefused("DeepSeek peak hours (01-04 and 06-10 UTC on weekdays): no paid call is started now")


# ============================================================================================== ledger
def ledger_sum(match: Callable[[str], bool], ledger: Path | None = None) -> float:
    p = Path(ledger or LEDGER)
    tot = 0.0
    if p.exists():
        with p.open() as f:
            for line in f:
                if LIVE_PREFIX not in line and ledger is None:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if match(str(r.get("run_id", ""))):
                    tot += float(r.get("cost_usd", 0.0))
    return tot


def in_total(run_id: str) -> bool:
    return run_id.startswith(LIVE_PREFIX)


def require_pinned_ledger() -> Path:
    """swm.llm must book to the pinned ledger, an existing ``results/cost_ledger.jsonl``: this track's own when the
    code runs from the working tree; under a frozen snapshot (which has no ledger) the one SWM_COST_LEDGER names."""
    from swm.llm import DEFAULT_LEDGER
    led, own = Path(LEDGER), TRACK / "results" / "cost_ledger.jsonl"
    ok = Path(DEFAULT_LEDGER) == led and led.is_file() and led.name == "cost_ledger.jsonl" \
        and led.parent.name == "results"
    if own.is_file():
        ok = ok and led.resolve() == own.resolve()
    if not ok:
        raise GuardRefused(f"swm.llm books to {DEFAULT_LEDGER}, not the track's existing ledger {led} (set "
                           "SWM_COST_LEDGER to the live track's results/cost_ledger.jsonl); paid calls would go "
                           "unbooked and the spend guards would read nothing")
    return Path(DEFAULT_LEDGER)


# ============================================================================================== guard
class Guard:
    """Wraps one LLM. ``spend(run_id)`` and ``total()`` default to the ledger; tests pass their own."""

    def __init__(self, llm: Any, run_id: str, run_cap: float, total_cap: float, *,
                 spend: Callable[[str], float] | None = None, total: Callable[[], float] | None = None,
                 now: Callable[[], dt.datetime] | None = None, state: dict[str, Any] | None = None) -> None:
        self.llm, self.run_id, self.run_cap, self.total_cap = llm, run_id, float(run_cap), float(total_cap)
        self.alias = getattr(llm, "alias", "?")
        self._spend = spend or (lambda rid: ledger_sum(lambda r: r == rid))
        self._total = total or (lambda: ledger_sum(in_total))
        self._now = now or (lambda: dt.datetime.now(dt.timezone.utc))
        self.state = state if state is not None else {"tripped": None, "calls": 0}

    @property
    def tripped(self) -> str | None:
        return self.state.get("tripped")

    def chat(self, messages: Any, **kw: Any) -> Any:
        from swm.llm import BudgetExceeded
        now = self._now()
        if self.state.get("tripped") is None:
            if is_peak(now):
                self.state["tripped"] = f"peak hour {now:%a %H}h UTC"
            else:
                run, tot = self._spend(self.run_id), self._total()
                if run >= self.run_cap:
                    self.state["tripped"] = f"run cap ${self.run_cap:.2f} reached (${run:.4f})"
                elif tot >= self.total_cap:
                    self.state["tripped"] = f"total cap ${self.total_cap:.2f} reached (${tot:.4f})"
        if self.state.get("tripped"):
            raise BudgetExceeded(self.state["tripped"])
        self.state["calls"] = int(self.state.get("calls", 0)) + 1
        return self.llm.chat(messages, **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.llm, name)


class TaskTokenBudget:
    """Builder-side learning budget per task: refuses builder calls once the prompt + completion tokens used since
    the last ``reset()`` (the harness resets it before every learning-stream task) reach ``max_tokens``. A refused
    call ends that learner session ("error"), as any failed call does (swm2.learner.engine)."""

    def __init__(self, llm: Any, max_tokens: int) -> None:
        self.llm, self.max_tokens = llm, int(max_tokens)
        self.alias = getattr(llm, "alias", "?")
        self.used = 0
        self.refused = 0

    def reset(self) -> None:
        self.used = 0

    def chat(self, messages: Any, **kw: Any) -> Any:
        from swm.llm import BudgetExceeded
        if self.max_tokens and self.used >= self.max_tokens:
            self.refused += 1
            raise BudgetExceeded(f"builder token budget per task ({self.max_tokens}) used")
        res = self.llm.chat(messages, **kw)
        u = getattr(res, "usage", None)
        self.used += int(getattr(u, "prompt_tokens", 0) or 0) + int(getattr(u, "completion_tokens", 0) or 0)
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self.llm, name)


# ============================================================================================== PREREG
def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=check)


def committed_sha256(path: Path) -> str | None:
    """sha256 of ``HEAD:<path>`` in the repository that contains ``path`` (None: not committed or no git)."""
    path = Path(path).resolve()
    try:
        top = Path(_git(path.parent, "rev-parse", "--show-toplevel").stdout.decode().strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    rel = path.relative_to(top).as_posix()
    r = _git(top, "show", f"HEAD:{rel}", check=False)
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None


DRAFT_MARKERS = ("[LEAD", "__________", "(DRAFT)")  # a pre-registration that still holds one of these is a draft


def require_prereg(path: Path | str | None, sha256: str | None, *, partition_sha256: str | None = None,
                   marker: str | None = None) -> dict[str, Any]:
    """Refuse unless the pre-registration at ``path`` hashes to ``sha256`` and is committed unchanged."""
    if not path or not sha256:
        raise GuardRefused("a committed pre-registration and its sha256 are required (--prereg, --prereg-sha256)")
    p = Path(path)
    if not p.is_file():
        raise GuardRefused(f"pre-registration {p} does not exist")
    have = hashlib.sha256(p.read_bytes()).hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", sha256 or "") or have != sha256:
        raise GuardRefused(f"pre-registration {p.name} hashes to {have}, not {sha256}")
    head = committed_sha256(p)
    if head is None:
        raise GuardRefused(f"pre-registration {p.name} is not committed (no HEAD:{p.name})")
    if head != have:
        raise GuardRefused(f"pre-registration {p.name} differs from its committed version (HEAD {head[:12]})")
    text = p.read_text()
    left = [m for m in DRAFT_MARKERS if m in text]
    if left:
        raise GuardRefused(f"pre-registration {p.name} is still a draft (unresolved {left}): the lead resolves every "
                           "[LEAD] item and blank before a live run")
    if partition_sha256 and partition_sha256 not in text:
        raise GuardRefused(f"pre-registration {p.name} does not name the partition sha256 {partition_sha256}")
    if marker and marker not in text:
        raise GuardRefused(f"pre-registration {p.name} lacks the line {marker!r}")
    return {"prereg": str(p), "sha256": have, "committed": True, "partition_sha256": partition_sha256}


HELDOUT_MARKER = "held-out evaluation: AB_HO_ID"


def heldout_guard(path: Path | str | None, sha256: str | None, partition_sha256: str) -> dict[str, Any]:
    """The flag for the held-out evaluation. Refuses without a committed PREREG of matching hash that names the
    partition and carries the held-out marker; if every check passes it still stops: the held-out runner is a
    separate, later run (round 3 never opens, lists or runs a reserved task)."""
    rec = require_prereg(path, sha256, partition_sha256=partition_sha256, marker=HELDOUT_MARKER)
    raise GuardRefused(f"pre-registration checks passed ({rec['sha256'][:12]}), but the held-out runner is not part "
                       "of round 3: it is a separate, later run; no reserved task was opened")
