"""Persistence of every learner LLM call (diagnosis §4.0 rule 4, §4.5 amendment 7).

v1 dropped a capped or unparsable synthesis output silently (learner.py:471-482: ``_call`` returned None and logged
nothing; 4 of 7 pilot synthesis calls were lost that way, and no raw output was kept). Here every call is appended
to a JSONL log with its messages digest, the full output text, the reasoning text, ``finish_reason``, usage, the
attempt number and the call it retries. A truncated output (``finish_reason == "length"``, or JSON cut off) is
retried once with a larger budget (synthesis.py), then logged as ``status: "failed"``. The log is what the
provenance check of ``SkillLibrary`` resolves ``llm_call_ids`` against: a skill whose code is not in the output of
one of its recorded calls cannot enter the library.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def base_llm(llm: Any, depth: int = 8) -> Any:
    """The innermost model object behind pass-through wrappers (``Metered``, acceptance ``LiveGuard``, ...): every
    wrapper here keeps the wrapped model in ``.llm``."""
    while depth > 0 and getattr(llm, "llm", None) is not None and hasattr(llm, "chat"):
        llm = llm.llm
        depth -= 1
    return llm


def origin_of(llm: Any) -> str:
    """"live" if the calls go to a real ``swm.llm.LLMClient`` (they are then in its cost ledger), else "fake".
    A fake-written skill is mechanics only: it can never count as learned evidence (component.evidence_report)."""
    try:
        from swm.llm import LLMClient
    except Exception:  # noqa: BLE001
        return "fake"
    return "live" if isinstance(base_llm(llm), LLMClient) else "fake"


def finish_reason(res: Any) -> str:
    raw = getattr(res, "raw", None)
    if isinstance(raw, dict):
        ch = (raw.get("choices") or [{}])[0]
        if isinstance(ch, dict) and ch.get("finish_reason"):
            return str(ch["finish_reason"])
    return str(getattr(res, "finish_reason", "") or "unknown")


class LLMCallLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] | None = None

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._cache is None:
            self._cache = {}
            if self.path.exists():
                for line in self.path.read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        self._cache[r["call_id"]] = r
        return self._cache

    def record(self, *, purpose: str, model: str, messages: list[dict[str, Any]], max_tokens: int,
               text: str = "", reasoning: str = "", finish: str = "", usage: dict[str, Any] | None = None,
               status: str = "ok", error: str = "", attempt: int = 1, retry_of: str = "",
               learner_run: str = "", meta: dict[str, Any] | None = None) -> str:
        ts = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="microseconds")
        mdig = hashlib.sha256(json.dumps(messages, sort_keys=True, default=str).encode()).hexdigest()[:16]
        call_id = "llm-" + hashlib.sha256(f"{ts}|{mdig}|{attempt}|{len(self._load())}".encode()).hexdigest()[:16]
        rec = {"call_id": call_id, "ts": ts, "purpose": purpose, "model": model, "learner_run": learner_run,
               "messages_digest": mdig, "prompt_chars": sum(len(str(m.get("content", ""))) for m in messages),
               "messages": messages, "max_tokens": max_tokens, "text": text, "reasoning": reasoning,
               "finish_reason": finish, "usage": usage or {}, "status": status, "error": error, "attempt": attempt,
               "retry_of": retry_of, "meta": meta or {}}
        with _lock, self.path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        self._load()[call_id] = rec
        return call_id

    def get(self, call_id: str) -> dict[str, Any] | None:
        return self._load().get(call_id)

    def all(self) -> list[dict[str, Any]]:
        return list(self._load().values())

    def refresh(self) -> None:
        self._cache = None


__all__ = ["LLMCallLog", "finish_reason", "base_llm", "origin_of"]
