"""One hard, aggregate spend limit shared by every process of a research session (swm3/transfer).

Every guarded model call, in any process, first takes a RESERVATION (its worst-case cost) under an exclusive file
lock; the call is refused (``BudgetExceeded``) when what the session ledger already holds plus every open reservation
plus this one would pass the cap. The reservation is released after the call, whose real cost the client has by then
appended to the ledger. Separate per-run caps can therefore never add up past the session's authorisation, however
many workers run at once.

The guard also refuses a reply served by any model but the one requested (no silent substitution or fallback).

Files (``root``): ``cap.json`` ({"cap_usd": ...}), ``ledger.jsonl`` (the session ledger every client books to),
``reservations.json`` and ``.lock``.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

# worst-case USD of one call: output at its token limit + a generous prompt (list prices, swm2.llm_anthropic.PRICES)
PROMPT_RESERVE_TOKENS = 40_000


def worst_case_usd(model: str, max_tokens: int) -> float:
    from swm2.llm_anthropic import PRICES
    p_in, _, p_write, p_out = PRICES[model]
    return (PROMPT_RESERVE_TOKENS * max(p_in, p_write) + max(int(max_tokens), 8000) * p_out) / 1e6


CALL_CONTEXT: dict[str, Any] = {}
"""Set by a serial driver (e.g. the current instance's step): copied into every logged call."""


class ModelMismatch(RuntimeError):
    """The API answered with another model than the one requested."""


class SessionBudget:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger = self.root / "ledger.jsonl"
        self.ledger.touch(exist_ok=True)
        self._lockf = self.root / ".lock"
        self._res = self.root / "reservations.json"

    @property
    def cap(self) -> float:
        return float(json.loads((self.root / "cap.json").read_text())["cap_usd"])

    def spent(self, prefix: str = "") -> float:
        """USD in the session ledger (only run ids starting with ``prefix`` when given)."""
        tot = 0.0
        with self.ledger.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if not prefix or str(r.get("run_id", "")).startswith(prefix):
                        tot += float(r.get("cost_usd") or 0.0)
        return tot

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._lockf.open("a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _read_res(self) -> dict[str, Any]:
        try:
            res = json.loads(self._res.read_text())
        except (FileNotFoundError, ValueError):
            res = {}
        now = time.time()   # a reservation of a process that died is dropped after an hour
        return {k: v for k, v in res.items() if now - v["t"] < 3600}

    def status(self) -> dict[str, float]:
        with self._locked():
            res = self._read_res()
            return {"cap": self.cap, "spent": round(self.spent(), 4),
                    "reserved": round(sum(v["usd"] for v in res.values()), 4), "open": len(res)}

    @contextmanager
    def reserve(self, usd: float, who: str, group: str = "", group_cap: float | None = None) -> Iterator[None]:
        """``group``/``group_cap``: a sub-limit for every run id starting with ``group`` (checked as well)."""
        from swm.llm import BudgetExceeded
        rid = uuid.uuid4().hex
        with self._locked():
            res = self._read_res()
            spent, held = self.spent(), sum(v["usd"] for v in res.values())
            if spent + held + usd > self.cap:
                raise BudgetExceeded(f"session cap ${self.cap:.2f}: spent ${spent:.4f} + reserved ${held:.4f} + "
                                     f"this call ${usd:.4f} would pass it ({who})")
            if group and group_cap is not None:
                g_spent = self.spent(group)
                g_held = sum(v["usd"] for v in res.values() if str(v.get("who", "")).startswith(group))
                if g_spent + g_held + usd > group_cap:
                    raise BudgetExceeded(f"group {group!r} cap ${group_cap:.2f}: spent ${g_spent:.4f} + reserved "
                                         f"${g_held:.4f} + this call ${usd:.4f} would pass it ({who})")
            res[rid] = {"usd": usd, "t": time.time(), "who": who, "pid": os.getpid()}
            self._res.write_text(json.dumps(res))
        try:
            yield
        finally:
            with self._locked():
                res = self._read_res()
                res.pop(rid, None)
                self._res.write_text(json.dumps(res))


class GuardedChat:
    """Wraps an ``AnthropicChat``: every ``chat`` holds a session reservation and must be answered by the requested
    model. Everything else is delegated unchanged (``effort``, ``no_thinking_extra``, ``spend`` ...)."""

    def __init__(self, inner: Any, budget: SessionBudget, log_path: str | Path | None = None,
                 group: str = "", group_cap: float | None = None) -> None:
        object.__setattr__(self, "_group", group)
        object.__setattr__(self, "_group_cap", group_cap)
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_budget", budget)
        object.__setattr__(self, "_log_path", Path(log_path) if log_path else None)
        object.__setattr__(self, "_log_lock", __import__("threading").Lock())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._inner, name, value)

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        inner = self._inner
        usd = worst_case_usd(inner.model, int(kw.get("max_tokens", 4096)))
        with self._budget.reserve(usd, f"{inner.run_id}:{kw.get('purpose')}", self._group, self._group_cap):
            res = inner.chat(messages, **kw)
        served = str((res.raw or {}).get("model") or "")
        if self._log_path is not None:      # full request and reply: task content, kept on the container disk only
            u = res.usage
            rec = {"t": time.time(), "ctx": dict(CALL_CONTEXT), "run_id": inner.run_id, "purpose": kw.get("purpose"), "model": served,
                   "max_tokens": kw.get("max_tokens"), "messages": messages, "reply": res.text,
                   "finish": ((res.raw.get("choices") or [{}])[0].get("finish_reason")),
                   "usage": {"prompt": u.prompt_tokens, "completion": u.completion_tokens, "usd": u.cost_usd}}
            with self._log_lock, self._log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        if not served.startswith(inner.model):
            raise ModelMismatch(f"requested {inner.model}, served {served!r}")
        return res


__all__ = ["SessionBudget", "GuardedChat", "ModelMismatch", "worst_case_usd"]
