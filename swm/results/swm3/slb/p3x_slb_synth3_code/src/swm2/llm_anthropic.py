"""Claude (Anthropic Messages API, official SDK) behind the chat interface the learner engines use.

``AnthropicChat.chat(messages, purpose=..., tools=..., max_tokens=...)`` takes the OpenAI-style message list the
engines build (system / user / assistant-with-tool_calls / tool) and returns a ``swm.llm.ChatResult`` whose ``raw``
has the ``choices[0].message`` shape they read back. Every call is booked to the track's cost ledger (provider
"anthropic") and refused once the run id reaches its cap.

Model notes (claude-haiku-5-5; per the Anthropic model documentation, checked 2026-12-12): adaptive thinking is on
by default when no ``thinking`` parameter is sent (none is sent here), ``output_config.effort`` is supported and
defaults to medium (sent only when ``effort`` is given), manual budgets / sampling parameters / prefill are rejected
(none is sent), and refusals have no server-side fallback (the fallback beta is not requested for it).

Model notes (claude-opus-5-5): thinking is always on (no ``thinking`` parameter is sent; adaptive), effort defaults
to medium, forced tool choice is not available (``auto`` only), and thinking blocks must be passed back unchanged:
the original content blocks of every assistant turn are kept in ``self._turns`` and replayed verbatim, keyed by the
turn's tool-call ids, so the engines' lossy OpenAI-style copy of the turn is never what the API sees.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

import anthropic

from swm.llm import DEFAULT_LEDGER, BudgetExceeded, ChatResult, Usage

# USD per million tokens (list price): input, cache read, cache write (5-minute), output.
# Checked 2026-12-12 against https://platform.claude.com/docs/en/about-claude/pricing ("Model pricing" table):
#   Claude Opus 5.5:  $4 input, $5 5m cache write, $0.20 cache hit, $20 output;
#   Claude Haiku 5.5: $0.10 / $0.125 / $0.01 / $0.50 for prompts up to 100,000 tokens and
#                     $0.50 / $0.625 / $0.05 / $2.50 for prompts over 100,000 tokens ("Long context pricing": a
#                     request's prompt length counts ALL its input tokens, cache reads and writes included, and each
#                     request is priced on its own).
PRICES = {"claude-opus-5-5": (4.00, 0.20, 5.00, 20.00),
          "claude-haiku-5-5": (0.10, 0.01, 0.125, 0.50)}
LONG_PROMPT = {"claude-haiku-5-5": (100_000, (0.50, 0.05, 0.625, 2.50))}   # (threshold tokens, prices above it)
NO_SERVER_FALLBACK = {"claude-haiku-5-5"}   # refusals on Haiku 5.5 have no server-side fallback: never send the beta


def prices_for(model: str, prompt_tokens: int) -> tuple[float, float, float, float]:
    """The price row of one request (Haiku 5.5 has a second row for prompts over 100,000 tokens)."""
    limit, high = LONG_PROMPT.get(model, (None, None))
    return high if limit is not None and prompt_tokens > limit else PRICES[model]
_lock = threading.Lock()


class AnthropicChat:
    provider = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5", *, run_id: str, run_cap_usd: float,
                 ledger: Path = DEFAULT_LEDGER, effort: str | None = None, max_retries: int = 4,
                 timeout_s: float = 600.0, cache_last: bool = False, thinking: bool | None = None) -> None:
        # thinking: None = send no ``thinking`` parameter (the model's default: adaptive on Haiku 5.5 / Opus 5.5);
        # False = ``{"type": "disabled"}`` (accepted by Haiku 5.5 at effort high or below; a 400 on Opus 5.5).
        self.thinking = thinking
        if model not in PRICES:
            raise ValueError(f"no price registered for {model!r}")
        self.model, self.alias, self.run_id, self.cap, self.ledger = model, model, run_id, float(run_cap_usd), Path(ledger)
        self.effort = effort
        self.cache_last = cache_last  # also mark the newest message: a growing conversation is then read from cache
        self.client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout_s)  # credentials from the environment
        self.total = Usage()
        self._turns: dict[str, list[dict[str, Any]]] = {}  # first tool-call id of a turn -> its original blocks
        # dropped for the rest of the run if the API rejects the parameter; never sent to models without it
        self._fallbacks = model not in NO_SERVER_FALLBACK

    def no_thinking_extra(self) -> dict[str, Any]:
        """Per-call switch used by the learner's forced continuation (``chat(extra=...)``); Haiku 5.5 only."""
        return {"thinking": {"type": "disabled"}} if self.model == "claude-haiku-5-5" else {}

    # ------------------------------------------------------------------ budget
    def spend(self) -> float:
        """Spend of this run id for this provider. Incremental: the ledger is append-only, so only the bytes added
        since the last call are read (re-reading a 100+ MB ledger on every model call cost seconds per call)."""
        if not self.ledger.exists():
            return 0.0
        off, tot = getattr(self, "_spend_cache", (0, 0.0))
        try:
            size = self.ledger.stat().st_size
        except OSError:
            return tot
        if size < off:  # ledger was replaced or truncated: start over
            off, tot = 0, 0.0
        if size > off:
            with self.ledger.open("rb") as f:
                f.seek(off)
                chunk = f.read(size - off)
            end = chunk.rfind(b"\n") + 1  # only whole lines; a partial last line is read next time
            for raw in chunk[:end].splitlines():
                if self.run_id.encode() not in raw:
                    continue
                try:
                    r = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if r.get("run_id") == self.run_id and r.get("provider") == self.provider:
                    tot += float(r.get("cost_usd", 0.0))
            off += end
        self._spend_cache = (off, tot)
        return tot

    # ------------------------------------------------------------------ translation
    def _convert(self, messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        system = "\n\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
        out: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []  # tool results of one assistant turn go back in ONE user message

        def flush() -> None:
            nonlocal pending
            if pending:
                out.append({"role": "user", "content": pending})
                pending = []
        for m in messages:
            role = m.get("role")
            if role == "system":
                continue
            if role == "tool":
                pending.append({"type": "tool_result", "tool_use_id": m.get("tool_call_id", ""),
                                "content": str(m.get("content") or "")})
                continue
            flush()
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                key = tcs[0].get("id", "") if tcs else ""
                if key and key in self._turns:
                    blocks = self._turns[key]
                else:  # a turn this client did not produce (should not happen in the learner engines)
                    blocks = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + [
                        {"type": "tool_use", "id": tc.get("id", ""), "name": tc["function"]["name"],
                         "input": json.loads(tc["function"].get("arguments") or "{}")} for tc in tcs]
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": "user", "content": [{"type": "text", "text": str(m.get("content") or "")}]})
        flush()
        if out and out[0]["role"] == "user":  # the material is the large stable prefix: cache it
            out[0]["content"][-1]["cache_control"] = {"type": "ephemeral"}
        if self.cache_last and len(out) > 1 and out[-1]["role"] == "user":
            out[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
        return system, out

    @staticmethod
    def _tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        out = []
        for t in tools or []:
            fn = t.get("function", t)
            out.append({"name": fn["name"], "description": fn.get("description", ""),
                        "input_schema": fn.get("parameters") or {"type": "object", "properties": {}}})
        return out

    # ------------------------------------------------------------------ call
    def chat(self, messages: list[dict[str, Any]], *, purpose: str, max_tokens: int = 4096,
             tools: list[dict[str, Any]] | None = None, meta: dict[str, Any] | None = None,
             extra: dict[str, Any] | None = None, **_: Any) -> ChatResult:
        spent = self.spend()
        if spent >= self.cap:
            raise BudgetExceeded(f"run {self.run_id} reached its anthropic cap ${self.cap:.2f} (ledger ${spent:.4f})")
        system, msgs = self._convert(messages)
        kw: dict[str, Any] = {"model": self.model, "max_tokens": max(int(max_tokens), 8000), "messages": msgs}
        if system:
            kw["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        tl = self._tools(tools)
        if tl:
            kw["tools"] = tl
        call_extra = dict(extra or {})
        extra = {}
        if self.effort:
            extra["output_config"] = {"effort": self.effort}
        if self.thinking is False or (call_extra.get("thinking") or {}).get("type") == "disabled":
            kw["thinking"] = {"type": "disabled"}
        t0 = time.time()
        resp = self._create(kw, extra)
        latency = time.time() - t0
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"model refused the request ({getattr(resp, 'stop_details', None)})")
        blocks = [b.model_dump(exclude_none=True) for b in resp.content]
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        tool_calls = [{"id": b["id"], "type": "function",
                       "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})}}
                      for b in blocks if b.get("type") == "tool_use"]
        if tool_calls:
            self._turns[tool_calls[0]["id"]] = blocks
        u = resp.usage
        fresh = int(getattr(u, "input_tokens", 0) or 0)
        read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
        write = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
        out_tok = int(getattr(u, "output_tokens", 0) or 0)
        p_in, p_read, p_write, p_out = prices_for(self.model, fresh + read + write)
        cost = (fresh * p_in + read * p_read + write * p_write + out_tok * p_out) / 1e6
        usage = Usage(fresh + read + write, read, out_tok, 0, cost, 1, latency)
        raw = {"choices": [{"message": {"role": "assistant", "content": text, "tool_calls": tool_calls},
                            "finish_reason": resp.stop_reason}], "model": resp.model, "id": resp.id}
        res = ChatResult(text=text, reasoning="", usage=usage, raw=raw, tool_calls=tool_calls)
        self.total.add(usage)
        rec = {"ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "run_id": self.run_id,
               "provider": self.provider, "model": self.model, "purpose": purpose, **usage.as_dict(),
               "cache_write_tokens": write, "stop_reason": resp.stop_reason,
               "response_sha256": hashlib.sha256((text + "\x00" + json.dumps(tool_calls, sort_keys=True)).encode()).hexdigest()}
        if meta:
            rec["meta"] = meta
        with _lock, self.ledger.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return res

    def _create(self, kw: dict[str, Any], extra: dict[str, Any]) -> Any:
        """One request. Server-side refusal fallback is opted into (beta); if this SDK/API combination rejects the
        parameter, it is dropped for the rest of the run and the plain request is sent."""
        if self._fallbacks:
            try:
                return self.client.beta.messages.create(
                    **kw, betas=["server-side-fallback-2026-07-01"], extra_body={**extra, "fallbacks": "default"})
            except anthropic.BadRequestError as e:
                if "fallback" not in str(e).lower() and "beta" not in str(e).lower():
                    raise
                self._fallbacks = False
        return self.client.messages.create(**kw, extra_body=extra or None)
