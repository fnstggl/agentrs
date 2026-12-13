"""Teacher/executor separation (ARCHITECTURE_V2 §1.6): every LLM the system uses is wrapped in ``Metered`` with a
role, and ``UsageBook`` keeps executor and learner usage apart (learner per level)."""
from __future__ import annotations

import dataclasses
from typing import Any

from swm.llm import Usage

ROLES = ("executor", "learner_L1", "learner_L2", "learner_L3")


class UsageBook:
    def __init__(self) -> None:
        self.by_role: dict[str, Usage] = {r: Usage() for r in ROLES}

    def add(self, role: str, u: Usage) -> None:
        self.by_role.setdefault(role, Usage()).add(u)

    def as_dict(self) -> dict[str, Any]:
        out = {r: u.as_dict() for r, u in self.by_role.items()}
        learner = Usage()
        for r, u in self.by_role.items():
            if r.startswith("learner"):
                learner.add(u)
        out["learner_total"] = learner.as_dict()
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "UsageBook":
        b = cls()
        names = {f.name for f in dataclasses.fields(Usage)}
        for r, u in (d or {}).items():
            if r == "learner_total" or not isinstance(u, dict):
                continue
            b.by_role[r] = Usage(**{k: v for k, v in u.items() if k in names})
        return b


class Metered:
    """Pass-through LLM wrapper that books usage under ``role``."""

    def __init__(self, llm: Any, book: UsageBook, role: str) -> None:
        self.llm = llm
        self.book = book
        self.role = role

    @property
    def wants_structured(self) -> bool:
        return bool(getattr(self.llm, "wants_structured", False))

    @property
    def model(self) -> str:
        return str(getattr(self.llm, "alias", getattr(self.llm, "model", type(self.llm).__name__)))

    def no_thinking_extra(self) -> dict[str, Any]:
        f = getattr(self.llm, "no_thinking_extra", None)
        return dict(f()) if callable(f) else {}

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        res = self.llm.chat(messages, **kw)
        self.book.add(self.role, res.usage)
        return res
