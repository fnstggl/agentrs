"""PRIVILEGED TEST HELPER -- reads AppWorld ground truth. Tests only; never imported by src/.

The gold solution's recorded API calls (``tasks/<id>/ground_truth/api_calls.json``: the requests the compiled
gold solution made) are mapped to (app, api, args) with the agent-visible docs (``docs.match_route``; path
parameters from the URL, types from the documented parameter types) and replayed through the adapter by a scripted,
LLM-free executor inside ``swm2.runtime.run_task`` -- so the recorded trace is exactly what the runtime records for
an agent. These traces are for MECHANICS tests (adapter round trip, evaluate() pass, determinism, skills discovery and
gate); they never feed a learner, and they are stored only under /home/user/swm_ext/p2_appworld.

Development ids only (``require_dev`` before any file is opened).
"""
from __future__ import annotations

import json
from typing import Any

from swm.llm import ChatResult, Usage
from swm2.appworld import docs
from swm2.appworld.splits import AW_DATA, OUT_ROOT, require_dev

TRACE_DIR = OUT_ROOT / "traces" / "gold_mechanics"


def _gt_dir(task_id: str):
    return AW_DATA / "tasks" / require_dev(task_id) / "ground_truth"


def gold_num_calls(task_id: str) -> int:
    return int(json.loads((_gt_dir(task_id) / "metadata.json").read_text()).get("num_api_calls", 10 ** 6))


def gold_calls(task_id: str) -> list[tuple[str, dict[str, Any]]]:
    """[(tool name, tool args)] for the adapter: ``call_api`` per request, ``complete_task`` for the last one."""
    out = []
    for c in json.loads((_gt_dir(task_id) / "api_calls.json").read_text()):
        m = docs.match_route(c["method"], c["url"])
        if m is None:
            raise KeyError(f"no documented API for {c['method']} {c['url']}")
        d, path_params = m
        args = docs.coerce_args(d.app, d.api, {**path_params, **(c.get("data") or {})})
        if d.key == "supervisor.complete_task":
            out.append(("complete_task", {k: v for k, v in args.items() if k in ("answer", "status")}))
        else:
            out.append(("call_api", {"app": d.app, "api": d.api, "args": args}))
    return out


class GoldScript:
    """A scripted ChatModel: one gold call per turn, then a final message. Zero cost, no LLM."""

    def __init__(self, calls: list[tuple[str, dict[str, Any]]]):
        self.calls = list(calls)
        self.i = 0

    def chat(self, messages, *, purpose, tools=None, max_tokens=4096, meta=None, **kw) -> ChatResult:
        if self.i < len(self.calls):
            n, a = self.calls[self.i]
            self.i += 1
            tc = [{"id": f"g{self.i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}]
            return ChatResult("", "", Usage(calls=1), {"choices": [{"message": {"content": ""}}]}, tc)
        return ChatResult("done (gold replay)", "", Usage(calls=1), {"choices": [{"message": {"content": "done"}}]}, [])


def replay(task_id: str, env=None):
    """Run the gold calls through ``run_task`` on a fresh world. Returns (episode, env) -- env left open."""
    from swm2.appworld.env import AppWorldEnv
    from swm2.runtime import run_task
    calls = gold_calls(task_id)
    env = env or AppWorldEnv(task_id)
    task = env.task()
    ep, _ctx = run_task(GoldScript(calls), env, task, [], env_name="appworld", max_turns=len(calls) + 2,
                        max_actions=len(calls) + 2, obs_limit=20000)
    return ep, env


def save_traces(traces, name: str) -> str:
    from swm2.appworld.splits import assert_outside_repo
    from swm2.skills.capture import TraceStore
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    p = assert_outside_repo(TRACE_DIR / f"{name}.jsonl")
    TraceStore(traces).save(p)
    return str(p)
