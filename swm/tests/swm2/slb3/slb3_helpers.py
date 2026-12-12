"""Shared helpers of the SLB3 tests (imported by name, so that this directory's conftest does not clash with
``tests/swm2/slb/conftest.py`` when both suites run in one session)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

TRACK = Path(__file__).resolve().parents[3]
for p in (TRACK / "src", TRACK / "experiments" / "swm3" / "slb"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SLICE = ["--scenario", "banking_l1", "--windows", "0,1", "--serving-per-window", "9", "--test-per-window", "2",
         "--fake"]


class Recorder:
    """Wraps a fake executor and keeps what it was sent (system prompt, tools) per call."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.seen = inner, []

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        self.seen.append({"system": str(messages[0].get("content", "")),
                          "tools": [t["function"]["name"] for t in kw.get("tools") or []]})
        return self.inner.chat(messages, **kw)
