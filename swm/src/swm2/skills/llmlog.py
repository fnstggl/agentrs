"""Persistence of every learner LLM call (diagnosis §4.0 rule 4, §4.5 amendment 7).

v1 dropped a capped or unparsable synthesis output silently (learner.py:471-482: ``_call`` returned None and logged
nothing; 4 of 7 pilot synthesis calls were lost that way, and no raw output was kept). Here every call is appended
to a JSONL log with its messages digest, the full output text, the reasoning text, ``finish_reason``, usage, the
attempt number and the call it retries. A truncated output (``finish_reason == "length"``, or JSON cut off) is
retried once with a larger budget (synthesis.py), then logged as ``status: "failed"``. The log is what the
provenance check of ``SkillLibrary`` resolves ``llm_call_ids`` against: a skill whose code is not in the output of
one of its recorded calls cannot enter the library.

Integrity (review fix 2; the log alone is not evidence -- anyone can append to a file):
* every record carries ``prev`` (sha256 of the raw previous line) and ``hash`` (sha256 of its own canonical JSON,
  ``prev`` included); ``chain_ok(call_id)`` re-walks the file, so an edited, deleted or inserted earlier line breaks
  every later record (records written before the chain existed are "legacy" and verified by the ledger alone);
* every record carries ``llm_run_id`` (the ``run_id`` of the ``swm.llm.LLMClient`` that made the call), the
  ``nonce`` and ``msgs_sha`` that ``synthesis.call_logged`` also sends as ``meta`` to the model -- so the client writes
  them into its cost ledger -- and ``response_sha256`` of the returned text;
* ``LedgerIndex`` reads ``results/cost_ledger.jsonl`` (written by ``swm.llm.LLMClient._record`` after every paid
  response) and ``ledger_match`` pairs a call record with exactly one ledger row: same nonce, run id, purpose,
  prompt/completion tokens, prompt digest AND response digest. The response digest is the ledger row's TOP-LEVEL
  ``response_sha256`` (written by ``swm.llm`` since b48e8a8), compared with ``swm.llm.LLMClient.response_sha256``
  recomputed from the logged text and tool calls (``response_digest``) -- that field and that function only
  (review 2, fix 4). A ledger row without the field (written before b48e8a8) cannot bind the logged text to the
  paid response: no match.
* Records without a nonce, and records written before the hash chain started ("legacy" in ``chain``), have no
  integrity: they get NO provenance credit (``SkillLibrary.call_verdict`` -> "unverifiable"), whatever the ledger
  says (review 2, N7a/N7b). ``SkillLibrary`` refuses an LLM-provenance skill whose call is not ledger-verified unless
  the library runs in mechanics mode (``allow_fake``) and both the call and the record say ``origin: "fake"``.
"""
from __future__ import annotations

import datetime as _dt
import fcntl
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def messages_sha(messages: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, default=str).encode()).hexdigest()[:32]


def _line_sha(line: str) -> str:
    return hashlib.sha256(line.encode()).hexdigest()


def _rec_hash(rec: dict[str, Any]) -> str:
    body = {k: v for k, v in rec.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()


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


def response_digest(call: dict[str, Any]) -> str:
    """The digest ``swm.llm`` writes into the ledger row of the paid response this call record claims to hold:
    ``LLMClient.response_sha256`` (sha256 of text + NUL + tool-calls JSON), recomputed from the LOGGED text and tool
    calls. Not the call log's own ``response_sha256`` field (sha256 of the text alone, written by this module)."""
    from types import SimpleNamespace

    from swm.llm import LLMClient
    return LLMClient.response_sha256(SimpleNamespace(text=str(call.get("text") or ""),
                                                     tool_calls=list(call.get("tool_calls") or [])))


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
               learner_run: str = "", meta: dict[str, Any] | None = None, llm_run_id: str = "",
               tool_calls: list[Any] | None = None) -> str:
        ts = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="microseconds")
        mdig = hashlib.sha256(json.dumps(messages, sort_keys=True, default=str).encode()).hexdigest()[:16]
        meta = dict(meta or {})
        with _lock, self.path.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                lines = [x for x in f.read().splitlines() if x.strip()]
                call_id = "llm-" + hashlib.sha256(f"{ts}|{mdig}|{attempt}|{len(lines)}".encode()).hexdigest()[:16]
                rec = {"call_id": call_id, "ts": ts, "purpose": purpose, "model": model, "learner_run": learner_run,
                       "llm_run_id": llm_run_id, "messages_digest": mdig, "msgs_sha": messages_sha(messages),
                       "nonce": str(meta.get("nonce", "")), "origin": str(meta.get("origin", "")),
                       "prompt_chars": sum(len(str(m.get("content", ""))) for m in messages),
                       "messages": messages, "max_tokens": max_tokens, "text": text, "reasoning": reasoning,
                       "tool_calls": list(tool_calls or []),
                       "response_sha256": hashlib.sha256((text or "").encode()).hexdigest(),
                       "finish_reason": finish, "usage": usage or {}, "status": status, "error": error,
                       "attempt": attempt, "retry_of": retry_of, "meta": meta,
                       "prev": _line_sha(lines[-1]) if lines else ""}
                rec["hash"] = _rec_hash(rec)
                f.seek(0, 2)
                f.write(json.dumps(rec, default=str) + "\n")
                f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        self._load()[call_id] = json.loads(json.dumps(rec, default=str))
        return call_id

    def chain(self) -> dict[str, str]:
        """call_id -> "ok" | "legacy" | "broken: <why>", re-walking the file (append-only check). A break at line k
        (an edited, deleted or inserted line) marks every later record broken."""
        out: dict[str, str] = {}
        if not self.path.exists():
            return out
        prev_line = None
        broken = ""
        for n, line in enumerate(x for x in self.path.read_text().splitlines() if x.strip()):
            try:
                r = json.loads(line)
            except ValueError:
                broken = broken or f"line {n + 1} is not JSON"
                prev_line = line
                continue
            cid = str(r.get("call_id", ""))
            if "hash" not in r:
                if any(v == "ok" for v in out.values()) and not broken:
                    broken = f"line {n + 1} has no hash after the chain started"
                out[cid] = f"broken: {broken}" if broken else "legacy"
                prev_line = line
                continue
            want_prev = _line_sha(prev_line) if prev_line is not None else ""
            if not broken and r.get("prev") != want_prev:
                broken = f"line {n + 1}: prev does not match line {n}"
            if not broken and _rec_hash(r) != r.get("hash"):
                broken = f"line {n + 1}: content does not match its hash"
            if cid in out and not broken:
                broken = f"line {n + 1}: duplicate call id {cid}"
            out[cid] = f"broken: {broken}" if broken else "ok"
            prev_line = line
        return out

    def get(self, call_id: str) -> dict[str, Any] | None:
        return self._load().get(call_id)

    def all(self) -> list[dict[str, Any]]:
        return list(self._load().values())

    def refresh(self) -> None:
        self._cache = None


class LedgerIndex:
    """The cost ledger of ``swm.llm.LLMClient`` (one JSON row per paid response), indexed by nonce and run id."""

    def __init__(self, path: str | Path | None = None):
        if path is None:
            from swm.llm import DEFAULT_LEDGER
            path = DEFAULT_LEDGER
        self.path = Path(path)
        self._stamp: tuple[float, int] | None = None
        self.by_nonce: dict[str, list[dict[str, Any]]] = {}
        self.by_run: dict[str, list[dict[str, Any]]] = {}

    def _load(self) -> None:
        try:
            st = self.path.stat()
        except OSError:
            self.by_nonce, self.by_run, self._stamp = {}, {}, None
            return
        stamp = (st.st_mtime, st.st_size)
        if stamp == self._stamp:
            return
        self.by_nonce, self.by_run = {}, {}
        for n, line in enumerate(self.path.read_text().splitlines()):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            r["_line"] = n
            nonce = (r.get("meta") or {}).get("nonce") if isinstance(r.get("meta"), dict) else None
            if nonce:
                self.by_nonce.setdefault(str(nonce), []).append(r)
            self.by_run.setdefault(str(r.get("run_id", "")), []).append(r)
        self._stamp = stamp

    def match(self, call: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        """The one ledger row that records this call, or (None, why not). Review 2, fix 4: a call record without a
        nonce (written before the ledger cross-check) never matches -- the old timestamp/token heuristic gave legacy
        records credit they cannot carry -- and a row matches only if its top-level ``response_sha256`` equals
        ``response_digest(call)``."""
        self._load()
        u = call.get("usage") or {}
        nonce = call.get("nonce") or (call.get("meta") or {}).get("nonce")
        if not nonce:
            return None, "the call record has no nonce (written before the ledger cross-check): unverifiable"
        rows = self.by_nonce.get(str(nonce), [])
        if len(rows) != 1:
            return None, f"{len(rows)} ledger rows carry nonce {nonce}"
        r = rows[0]
        m = r.get("meta") or {}
        if r.get("run_id") != call.get("llm_run_id"):
            return None, f"ledger run_id {r.get('run_id')!r} != the call's llm_run_id {call.get('llm_run_id')!r}"
        if r.get("purpose") != call.get("purpose"):
            return None, "ledger purpose differs"
        for k in ("prompt_tokens", "completion_tokens"):
            if k in u and r.get(k) != u.get(k):
                return None, f"ledger {k} differs"
        if m.get("msgs_sha") != messages_sha(call.get("messages") or []):
            return None, "the ledger's prompt digest differs from the call's messages"
        if not r.get("response_sha256"):
            return None, ("the ledger row has no response_sha256 (written before swm.llm recorded response digests): "
                          "the logged text cannot be bound to the paid response")
        if r["response_sha256"] != response_digest(call):
            return None, "the ledger's response_sha256 differs from the logged text and tool calls"
        return r, ""


__all__ = ["LLMCallLog", "LedgerIndex", "finish_reason", "base_llm", "origin_of", "messages_sha", "response_digest"]
