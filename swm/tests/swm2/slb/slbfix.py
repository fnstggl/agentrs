"""Helpers shared by the SLB v2 adapter tests (imported by ``conftest.py`` and the test modules)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

TRACK = Path(__file__).resolve().parents[3]
if importlib.util.find_spec("swm2") is None:
    sys.path.insert(0, str(TRACK / "src"))

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "banking_l1_serving_visible.jsonl"
MARK = "HIDDEN-MARK-7f3a9c"  # planted in every field the learner must never see


def load_episodes() -> list[dict[str, Any]]:
    return [json.loads(x) for x in FIXTURE.read_text().splitlines() if x.strip()]


class Result:
    """An ``EpisodeResult`` look-alike whose ``task_id`` (which can encode family/slice labels) must never be read,
    carrying extra hidden-looking attributes with the marker."""

    def __init__(self, d: dict[str, Any]) -> None:
        self.instruction = d["instruction"]
        self.timestamp = d["timestamp"]
        self.reward = d["reward"]
        self.record = d["record"]
        self.family = MARK
        self.slice = MARK

    @property
    def task_id(self) -> str:
        raise AssertionError("the method read task_id")


class Secret:
    """A hidden bundle field: any use fails the test."""

    def __getattr__(self, k: str) -> Any:
        raise AssertionError(f"hidden bundle field touched: .{k}")

    def __getitem__(self, k: Any) -> Any:
        raise AssertionError(f"hidden bundle field touched: [{k!r}]")

    def __iter__(self) -> Any:
        raise AssertionError("hidden bundle field iterated")

    def __call__(self, *a: Any, **k: Any) -> Any:
        raise AssertionError("hidden bundle field called")

    def __repr__(self) -> str:
        raise AssertionError("hidden bundle field rendered")


class Tool:
    def __init__(self, name: str) -> None:
        self.name = name

    def get_info(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": f"{self.name} tool"}}


TOOLS = ("get_case_details", "get_account_details", "get_merchant_details", "get_payee_details", "read_docs",
         "approve_case", "deny_case", "escalate_case", "finish")


def make_bundle(domain: str = "banking") -> dict[str, Any]:
    return {"meta": {"domain": domain, "hidden_policy": MARK, "family_labels": MARK},
            "tools": [Tool(n) for n in TOOLS], "rules": Secret(), "serving": Secret(), "test_set": Secret(),
            "world": Secret(), "WINDOW_STARTS": Secret()}


def results(block: list[dict[str, Any]]) -> list[Result]:
    return [Result(d) for d in reversed(block)]  # the runner hands blocks over in completion order


def scan(root: Path, needle: str = MARK) -> list[str]:
    """Files under ``root`` whose bytes contain ``needle``."""
    hits = []
    for p in root.rglob("*"):
        if p.is_file():
            try:
                if needle.encode() in p.read_bytes():
                    hits.append(str(p))
            except OSError:
                continue
    return hits


def recording_learner(**kw: Any) -> Any:
    """``swm2.core.fakes.ScriptedL2`` (deterministic, tool-using, reads the STRUCTURED_JSON part of the material)
    that keeps every prompt and the ``max_tokens`` it was offered."""
    from swm2.core.fakes import ScriptedL2

    class RecordingL2(ScriptedL2):
        alias = "rec-scripted-l2"

        def __init__(self) -> None:
            super().__init__(**kw)
            self.prompts: list[str] = []
            self.max_tokens: list[Any] = []
            self.tool_names: list[list[str]] = []

        def chat(self, messages: list[dict[str, Any]], **k: Any) -> Any:
            self.prompts.append(json.dumps(messages, default=str))
            self.max_tokens.append(k.get("max_tokens"))
            self.tool_names.append([t["function"]["name"] for t in k.get("tools") or []])
            return super().chat(messages, **k)
    return RecordingL2()


class NoCallLLM:
    """A learner that must not be called (restore fast-forwards blocks with no LLM call)."""
    alias = "rec-scripted-l2"
    wants_structured = True

    def chat(self, *a: Any, **k: Any) -> Any:
        raise AssertionError("learner called during restore")
