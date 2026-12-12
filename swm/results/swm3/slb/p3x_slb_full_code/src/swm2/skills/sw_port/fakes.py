"""A scripted BUILDER for dry runs of the SkillWeaver port inside a harness -- MECHANICS ONLY, NOT EVIDENCE.

``ScriptedPracticeBuilder`` answers every builder purpose the loop uses, from the prompt text alone:

* ``skill_synthesize`` / ``skill_repair``: ``swm2.skills.fakes.TemplateSkillWriter`` (the generic template the
  component's own dry runs use);
* ``sw_propose``: one generic practice task (it knows no instance, so the task names no order or record);
* ``sw_practice_args``: the skill's parameters filled from the "Task text of this instance" the prompt shows, when
  that text lists ``order <id>: ... $<amount>`` requests (the toy shop) and the signature asks for exactly
  ``order_id`` and ``amount``; otherwise ``{"args": null}`` (the loop then skips the test);
* ``sw_judge``: ALWAYS success -- a maximally lenient judge, the worst case for keeping ``practice_judged`` out of
  L2;
* ``sw_gap`` / ``sw_fill``: no gap, nothing filled (the fill proposer then declines).

Every answer is a fake call (``llmlog.origin_of`` -> "fake"): records it writes are accepted only with
``allow_fake`` and never count as learned.
"""
from __future__ import annotations

import json
import re
from typing import Any

from swm2.core.fakes import _result
from swm2.skills.fakes import TemplateSkillWriter

_SIG = re.compile(r"def \w+\(([^)]*)\)")
_ORDER = re.compile(r"order (\S+?): .*?\$([0-9.]+)")
PROPOSED_TASK = "Handle the first customer request of this task with the matching tool, then reply 'done'."


class ScriptedPracticeBuilder:
    alias = "fake-practice-builder"

    def __init__(self) -> None:
        self.writer = TemplateSkillWriter()
        self.calls: dict[str, int] = {}

    @staticmethod
    def _user(messages: list[dict[str, Any]]) -> str:
        return "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")

    def chat(self, messages: list[dict[str, Any]], *, purpose: str = "", **kw: Any) -> Any:
        self.calls[purpose] = self.calls.get(purpose, 0) + 1
        if purpose in ("skill_synthesize", "skill_repair"):
            return self.writer.chat(messages, purpose=purpose, **kw)
        user = self._user(messages)
        if purpose == "sw_propose":
            ans: dict[str, Any] = {"step_by_step_reasoning": "fake", "proposed_skill": PROPOSED_TASK}
        elif purpose == "sw_practice_args":
            ans = {"step_by_step_reasoning": "fake", "args": self._args(user)}
        elif purpose == "sw_judge":
            ans = {"step_by_step_reasoning": "fake lenient judge", "success": True}
        elif purpose == "sw_gap":
            ans = {"unmet": []}
        elif purpose == "sw_fill":
            ans = {}
        else:
            ans = {}
        res = _result(json.dumps(ans), None, user)
        res.raw.setdefault("choices", [{}])[0]["finish_reason"] = "stop"
        return res

    @staticmethod
    def _args(user: str) -> dict[str, Any] | None:
        m = _SIG.search(user)
        params = {p.split(":", 1)[0].split("=", 1)[0].strip() for p in (m.group(1).split(",") if m else [])} - {""}
        text = user.split("Task text of this instance:", 1)[-1]
        o = _ORDER.search(text)
        if params != {"order_id", "amount"} or o is None:
            return None
        return {"order_id": o.group(1), "amount": float(o.group(2))}


__all__ = ["ScriptedPracticeBuilder", "PROPOSED_TASK"]
