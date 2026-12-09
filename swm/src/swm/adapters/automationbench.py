"""AutomationBench adapter (zapier/AutomationBench v1.0.6 @ 4a8e106, MIT).

Must run inside the AutomationBench virtualenv (Python 3.13) with the upstream checkout importable:
    SWM_AB_ROOT=/home/user/swm_ext/AutomationBench  (default)
Reuses upstream code only: task rows from ``automationbench.domains.DOMAINS``, the world from
``WorldState``, the three upstream agent tools of the ``api`` toolset (``api_search``, ``api_fetch``,
``base64_encode``) with their upstream docstrings, and the upstream end-state rubric
(``partial_credit`` / ``task_completed_correctly``). The rubric and assertions are never shown to the agent
or the learner.

Feedback protocol (what the learner may see after a learning-stream task): pass/fail and the upstream
partial-credit score -- scalar feedback only, identical for every condition. (The blog does not say what
feedback NeoCognition gave on AutomationBench; scalar feedback is the conservative choice.)
"""
from __future__ import annotations

import copy
import functools
import json
import os
import sys
from pathlib import Path
from typing import Any

from ..agent import Episode, Task
from ..learner import Outcome

AB_ROOT = Path(os.environ.get("SWM_AB_ROOT", "/home/user/swm_ext/AutomationBench"))
if str(AB_ROOT) not in sys.path:
    sys.path.insert(0, str(AB_ROOT))

from automationbench.domains import DOMAINS  # noqa: E402
from automationbench.rubric import partial_credit, task_completed_correctly  # noqa: E402
from automationbench.runner import compute_allowed_services, strip_none_values  # noqa: E402
from automationbench.schema.world import WorldState  # noqa: E402
from automationbench.tools.api import api_fetch, api_search  # noqa: E402
from automationbench.tools.api.encode import base64_encode  # noqa: E402

SPLIT_FILE = Path(__file__).resolve().parents[3] / "archaeology" / "raw" / "F2" / "automationbench_split_seed0.json"


def _doc(fn: Any) -> str:
    return (fn.__doc__ or "").strip()


TOOLS = [
    {"type": "function", "function": {
        "name": "api_search", "description": _doc(api_search)[:1500],
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Space-separated keywords"},
            "top_k": {"type": "integer", "description": "Maximum number of results (default 5)"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "api_fetch", "description": _doc(api_fetch)[:1500],
        "parameters": {"type": "object", "properties": {
            "method": {"type": "string", "description": "GET, POST, PUT, PATCH or DELETE"},
            "url": {"type": "string", "description": "Full API URL from api_search results"},
            "params": {"type": "string", "description": "Query parameters as a JSON string"},
            "body": {"type": "string", "description": "Request body as a JSON string"}},
            "required": ["method", "url"]}}},
    {"type": "function", "function": {
        "name": "base64_encode", "description": _doc(base64_encode)[:1500],
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
]


@functools.lru_cache(maxsize=None)
def _domain_rows(domain: str) -> dict[str, dict[str, Any]]:
    ds = DOMAINS[domain]()
    out = {}
    for row in ds:
        info = json.loads(row["info"])
        out[info["task_name"]] = {"prompt": row["prompt"], "info": info}
    return out


def load_split(path: Path = SPLIT_FILE) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


class ABEnv:
    """One task's world. ``execute`` maps tool calls onto the upstream functions."""

    def __init__(self, info: dict[str, Any]) -> None:
        self.info = info
        self.init = strip_none_values(info["initial_state"])
        self.world = WorldState(**copy.deepcopy(self.init))
        self.world.meta.allowed_services = compute_allowed_services(self.init, info["assertions"],
                                                                    info.get("zapier_tools") or [])

    def tool_schemas(self) -> list[dict[str, Any]]:
        return TOOLS

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        try:
            if name == "api_search":
                out = api_search(str(args.get("query", "")), int(args.get("top_k") or 5))
            elif name == "api_fetch":
                p, b = args.get("params"), args.get("body")
                if isinstance(p, (dict, list)):
                    p = json.dumps(p)
                if isinstance(b, (dict, list)):
                    b = json.dumps(b)
                out = api_fetch(self.world, str(args.get("method", "GET")), str(args.get("url", "")), p, b)
            elif name == "base64_encode":
                out = base64_encode(str(args.get("text", "")))
            else:
                return False, f"unknown tool {name}"
        except Exception as e:  # upstream raised: report as a tool error
            return False, f"{type(e).__name__}: {e}"
        ok = True
        if isinstance(out, str) and out.startswith('{"error"'):
            ok = False
        return ok, out

    def state(self) -> dict[str, Any]:
        return {"info": self.info, "world": self.world, "initial_state": copy.deepcopy(self.init)}


class AutomationBenchAdapter:
    name = "automationbench"
    obs_limit = 12000  # api_search results carry full endpoint specs; same limit for every condition

    def __init__(self, split: dict[str, Any] | None = None) -> None:
        self.split = split or load_split()

    def task_refs(self, which: str) -> list[str]:
        """'learn' or 'held_out' stream, in the split's fixed (hashed) order."""
        key = {"learn": "learn", "held_out": "held_out", "test": "held_out"}[which]
        refs = self.split[key]
        return [r if isinstance(r, str) else r["task_name"] for r in refs]

    def make(self, ref: str) -> tuple[ABEnv, Task]:
        domain = ref.split(".", 1)[0]
        row = _domain_rows(domain)[ref]
        system = next((m["content"] for m in row["prompt"] if m["role"] == "system"), "")
        user = "\n\n".join(m["content"] for m in row["prompt"] if m["role"] == "user")
        env = ABEnv(row["info"])
        task = Task(id=ref, instruction=user, domain=domain,
                    meta={"system": system + "\n\nWhen you have finished, reply with a short summary and no tool call."})
        return env, task

    def evaluate(self, ref: str, env: ABEnv, ep: Episode) -> Outcome:
        st = env.state()
        try:
            score = float(partial_credit(st))
            ok = bool(task_completed_correctly(st))
        except Exception as e:  # grader crash counts as failure, recorded
            return Outcome(False, 0.0, f"grader error: {e}")
        return Outcome(ok, score)

    def feedback(self, ref: str, outcome: Outcome) -> Outcome:
        fb = ("The reviewer checked the end state of the systems: the task was completed correctly."
              if outcome.success else
              f"The reviewer checked the end state of the systems: the task was NOT completed correctly "
              f"(partial credit {outcome.score:.2f} of the required end-state checks passed).")
        return Outcome(outcome.success, outcome.score, fb)

    @staticmethod
    def action_key(name: str, args: dict[str, Any]) -> str:
        """Map key for an action: endpoints, not the generic fetch tool (ids normalised to {id})."""
        if name != "api_fetch":
            return name
        import re
        url = str(args.get("url", "")).split("?")[0]
        url = re.sub(r"https?://", "", url)
        segs = [("{id}" if (re.search(r"\d", s) and len(s) > 3) or len(s) > 24 else s) for s in url.split("/")]
        return f"{str(args.get('method', 'GET')).upper()} {'/'.join(segs)}"

    @staticmethod
    def is_write(key: str) -> bool:
        """State-changing action keys (used by the skill replay gate): non-GET API calls."""
        return key.split(" ", 1)[0] in ("POST", "PUT", "PATCH", "DELETE")

    def action_descriptions(self) -> dict[str, str]:
        return {t["function"]["name"]: t["function"]["description"].split("\n")[0] for t in TOOLS}
