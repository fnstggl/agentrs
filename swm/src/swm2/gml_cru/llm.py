"""Model access for GML-CRU. Paid calls go ONLY to claude-haiku-5-5 through the session's guarded client (one
session-wide hard cap plus the group sub-cap ``GROUP_CAP`` for every run id starting with ``GROUP``); the API key is
taken from the environment by ``experiments/swm3/transfer/common.py`` and never printed or logged.

``ScriptedLLM`` answers from a function of the prompt at $0 (plumbing tests)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Callable

MODEL = "claude-haiku-5-5"
GROUP = "p3x_gml_cru"
GROUP_CAP = 5.00
TRANSFER_DIR = "/home/user/agentrs/swm/experiments/swm3/transfer"


def make_llm(runname: str) -> Any:
    if TRANSFER_DIR not in sys.path:
        sys.path.insert(0, TRANSFER_DIR)
    import common  # noqa: F401  (sets the session ledger and the API key env before the client is imported)
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    inner = AnthropicChat(MODEL, run_id=f"{GROUP}_{runname}", run_cap_usd=5.0, timeout_s=600.0)
    inner._fallbacks = False
    return GuardedChat(inner, common.BUDGET, log_path=None, group=GROUP, group_cap=GROUP_CAP)


def group_spent() -> float:
    if TRANSFER_DIR not in sys.path:
        sys.path.insert(0, TRANSFER_DIR)
    import common
    return common.BUDGET.spent(GROUP)


@dataclass
class _Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class _Res:
    text: str
    usage: _Usage


class ScriptedLLM:
    """``reply(messages, purpose) -> text``; usage counts characters/4 as tokens, cost 0."""

    def __init__(self, reply: Callable[[list[dict], str], str]):
        self.reply = reply
        self.calls: list[dict] = []

    def chat(self, messages: list[dict], purpose: str = "", max_tokens: int = 8000, **_: Any) -> _Res:
        text = self.reply(messages, purpose)
        n_in = sum(len(str(m.get("content") or "")) for m in messages) // 4
        self.calls.append({"purpose": purpose, "messages": messages, "reply": text})
        return _Res(text, _Usage(n_in, len(text) // 4, 0.0))


def is_budget_error(e: BaseException) -> bool:
    return type(e).__name__ == "BudgetExceeded"


__all__ = ["MODEL", "GROUP", "GROUP_CAP", "make_llm", "group_spent", "ScriptedLLM", "is_budget_error"]
