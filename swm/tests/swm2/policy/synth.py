"""A synthetic operations desk with a HIDDEN decision rule, for the policy-learning tests (no network, no SLB).

Requests: "Review <word> request C-<n>." Tools: get_case, get_account, read_docs (reads), approve / deny(reason) /
escalate(reason) (writes). The written policy (read_docs) is incomplete or wrong; ``truth(case, t)`` is the hidden
rule the grader applies; feedback is the score only. ``FollowingExecutor`` is a fake executor that reads the
written policy literally UNLESS a learned-policy line in its context says otherwise.
"""
from __future__ import annotations

import json
import random
import re
from typing import Any, Callable

from swm.agent import Task
from swm.llm import ChatResult, Usage
from swm2.envs.protocol import Feedback

REASONS = ["big", "tier", "blocked", "other"]


def mk(n: str, props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": n, "description": n, "parameters": {
        "type": "object", "properties": props, "required": list(props)}}}


class DeskEnv:
    def __init__(self, case: dict[str, Any], account: dict[str, Any], docs: str) -> None:
        self.case, self.account, self.docs = case, account, docs
        self.decision: str | None = None

    def tool_schemas(self) -> list[dict[str, Any]]:
        s = {"type": "string"}
        return [mk("get_case", {"case_id": s}), mk("get_account", {"account_id": s}), mk("read_docs", {"doc": s}),
                mk("approve", {"case_id": s}), mk("deny", {"case_id": s, "reason": {"type": "string", "enum": REASONS}}),
                mk("escalate", {"case_id": s, "reason": {"type": "string", "enum": REASONS}})]

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        if name == "get_case":
            return True, json.dumps(self.case)
        if name == "get_account":
            return True, json.dumps(self.account)
        if name == "read_docs":
            return True, self.docs
        if name in ("approve", "deny", "escalate"):
            if self.decision is not None:
                return False, "Error: already decided"
            self.decision = name + (f"(reason={args.get('reason')})" if name != "approve" else "")
            return True, f"Case {args.get('case_id')} {name}d"
        return False, f"Error: unknown tool {name}"


class DeskDev:
    name = "desk"
    protocol = {"max_turns": 12, "max_actions": 0, "execute_final_turn": True}

    def __init__(self, truth: Callable[[dict[str, Any], dict[str, Any], int], str], *, seed: int = 0,
                 docs: str = ("Requests above 500.00 are escalated with reason big; otherwise approve. Accounts carry a "
                             "tier (gold, silver or bronze), a region and their age in years."),
                 gen: Callable[[random.Random, int], tuple[dict[str, Any], dict[str, Any]]] | None = None) -> None:
        self.truth, self.docs, self.rng, self.gen = truth, docs, random.Random(seed), gen or default_gen
        self.cases: dict[str, tuple[dict[str, Any], dict[str, Any], int]] = {}

    def make(self, ref: str, t: int = 0) -> tuple[DeskEnv, Task]:
        if ref not in self.cases:
            i = len(self.cases) + 1
            case, acct = self.gen(self.rng, i)
            self.cases[ref] = (case, acct, i)
        case, acct, i = self.cases[ref]
        return DeskEnv(dict(case), dict(acct), self.docs), Task(
            id=ref, instruction=f"Review {case['kind']} request {case['case_id']}.", domain="desk",
            meta={"ref": ref, "t": i})

    def evaluate(self, ref: str, env: DeskEnv, episode: Any = None) -> Feedback:
        case, acct, i = self.cases[ref]
        ok = env.decision == self.truth(case, acct, i)
        return Feedback(ok, 1.0 if ok else 0.0, f"Score: {100 if ok else 0}/100.")

    def action_key(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return name, dict(args or {})

    def scope(self, task: Task) -> str:
        return "desk/ops"


def default_gen(rng: random.Random, i: int) -> tuple[dict[str, Any], dict[str, Any]]:
    acct = {"account_id": f"A-{1000 + i}", "tier": rng.choice(["gold", "silver", "bronze"]),
            "region": rng.choice(["north", "south"]), "years": rng.randint(1, 9)}
    case = {"case_id": f"C-{2000 + i}", "kind": "payment", "account_id": acct["account_id"],
            "amount": round(rng.uniform(100, 1000), 2), "vendor_id": f"V-{rng.randint(1, 6)}", "status": "open"}
    return case, acct


def call(name: str, args: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": "c0", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]


def parse_decision(d: str) -> tuple[str, dict[str, Any]]:
    m = re.fullmatch(r"\s*(\w+)(?:\((.*)\))?\s*", d)
    args = dict(kv.split("=", 1) for kv in (m.group(2) or "").split(", ") if "=" in kv)
    return m.group(1), args


class FollowingExecutor:
    """get_case -> get_account -> read_docs -> decide. The decision: the learned-policy line about THIS request when
    there is one ("-> X [" = X; "NOT settled" = the best hypothesis, else the first untried alternative when
    ``explore``), else the written policy read literally (amount > 500 -> escalate(big), else approve)."""

    def __init__(self, explore: bool = True, stubborn: bool = False) -> None:
        self.explore, self.stubborn = explore, stubborn   # stubborn: an unsettled situation changes nothing
        self.seen: list[str] = []   # the full context at each decision turn
        self.decisions: list[str] = []

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        u = Usage(prompt_tokens=10, completion_tokens=2, calls=1)
        text = "\n".join(str(m.get("content") or "") for m in messages)
        done = [tc["function"]["name"] for m in messages for tc in m.get("tool_calls") or []]
        user = next(str(m.get("content")) for m in messages if m.get("role") == "user")
        cid = re.search(r"C-\d+", user).group(0)
        if "get_case" not in done:
            return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]}, call("get_case", {"case_id": cid}))
        case = json.loads(next(str(m["content"]).split("\n\n")[0] for m in messages if m.get("role") == "tool"))
        if "get_account" not in done:
            return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]},
                              call("get_account", {"account_id": case["account_id"]}))
        if "read_docs" not in done:
            return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]}, call("read_docs", {"doc": "policy"}))
        if any(n in done for n in ("approve", "deny", "escalate")):
            return ChatResult("done", "", u, {"choices": [{"message": {"content": "done"}}]}, [])
        self.seen.append(text)
        d = "escalate(reason=big)" if case["amount"] > 500 else "approve"
        line = next((ln for ln in reversed(text.splitlines()) if "Learned policy for THIS request" in ln), "")
        m = re.search(r"-> (\w+(?:\([^)]*\))?) \[", line)
        if m:
            d = m.group(1)
        elif "NOT settled" in line and not self.stubborn:
            hyp = re.search(r"Best current hypothesis: (\w+(?:\([^)]*\))?)\.", line)
            un = re.search(r"Not yet tried here: (.*?) \(or another", line)
            failed = set(re.findall(r"(\w+(?:\([^)]*\))?) scored 0 here", line))
            also = re.search(r"Also scored 0 here: (.*?)\.(?: |$)", line)
            failed |= set(re.split(r", (?=\w+(?:\(|,|$))", also.group(1))) if also else set()
            if hyp:
                d = hyp.group(1)
            elif un and (self.explore or d in failed):
                d = re.split(r", (?=\w)", un.group(1))[0]
        self.decisions.append(d)
        name, args = parse_decision(d)
        return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]}, call(name, {"case_id": cid, **args}))


def system(root: Any, dev: DeskDev, executor: Any, *, policy: bool = True, opts: dict[str, Any] | None = None,
           learner: Any = None) -> Any:
    import dataclasses
    from swm2.control import presets
    from swm2.core.system import SWMv2
    cfg = dataclasses.replace(presets.get("R0").config, policy_learning=policy,
                              policy={"llm_every": 0, **(opts or {})} if policy else {})
    return SWMv2(root, cfg, executor_llm=executor, learner_llm=learner, skills=None)


def run_stream(swm: Any, dev: DeskDev, n: int, *, start: int = 0, learn: bool = True) -> list[float]:
    out = []
    for i in range(start, start + n):
        env, task = dev.make(f"r{i:04d}")
        rec = swm.run_task(env, task, dev=dev, ref=f"r{i:04d}", learn=learn, save=False)
        out.append(float(rec["feedback"]["score"]))
    return out
