"""Shared fixtures for the swm2.skills tests: a toy tool environment with a read-back, its SkillEnv adapter, and a
fake chat model with the swm.llm.LLMClient.chat interface. The skill code a fake model returns is test input
playing the role of an LLM output; it enters the library only through the logged-call provenance path, exactly
like real synthesis output (it is never written into the library directly)."""
from __future__ import annotations

import json
from typing import Any

from swm.agent import Task
from swm.llm import ChatResult, Usage

from swm2.skills.catalogue import tool_catalogue
from swm2.skills.envs import BaseSkillEnv, ReadbackProbe

INSTANCES = {
    "toy.t1": {"contacts": [{"id": "c1", "email": "ann@a.example", "tier": "gold"},
                            {"id": "c2", "email": "bob@b.example", "tier": "basic"}],
               "instruction": "Email the gold contact ann@a.example with subject 'Renewal' and body 'Your plan renews soon.'"},
    "toy.t2": {"contacts": [{"id": "c7", "email": "cy@c.example", "tier": "gold"}],
               "instruction": "Email the gold contact cy@c.example with subject 'Upgrade' and body 'An upgrade is available.'"},
    "toy.t3": {"contacts": [{"id": "c9", "email": "di@d.example", "tier": "gold"}],
               "instruction": "Email the gold contact di@d.example with subject 'Welcome' and body 'Welcome aboard.'"},
    "toy.t4": {"contacts": [{"id": "c4", "email": "ed@e.example", "tier": "basic"}],
               "instruction": "Email ed@e.example with subject 'Hi' and body 'Hello.'"},
}

SCHEMAS = [
    {"type": "function", "function": {"name": "list_contacts", "description": "List contacts",
                                      "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "send_email", "description": "Send an email",
                                      "parameters": {"type": "object", "properties": {
                                          "to": {"type": "string"}, "subject": {"type": "string"},
                                          "body": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "get_message", "description": "Read a sent message",
                                      "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "delete_all", "description": "Delete every message",
                                      "parameters": {"type": "object", "properties": {}}}},
]


class ToyEnv:
    def __init__(self, ref: str):
        self.ref = ref
        self.contacts = [dict(c) for c in INSTANCES[ref]["contacts"]]
        self.sent: dict[str, dict] = {}
        self.n = 0
        self.log: list[tuple[str, dict]] = []

    def tool_schemas(self):
        return SCHEMAS

    def execute(self, name: str, args: dict) -> tuple[bool, str]:
        self.log.append((name, dict(args)))
        if name == "list_contacts":
            return True, json.dumps({"contacts": self.contacts})
        if name == "send_email":
            if "@" not in str(args.get("to", "")):
                return False, json.dumps({"error": "invalid recipient"})
            self.n += 1
            mid = f"m{self.ref[-1]}{self.n:03d}"
            self.sent[mid] = {"id": mid, **{k: args.get(k) for k in ("to", "subject", "body")}}
            return True, json.dumps({"id": mid, "status": "sent"})
        if name == "get_message":
            m = self.sent.get(args.get("id"))
            return (m is not None), json.dumps(m or {"error": "not found"})
        if name == "delete_all":
            self.sent.clear()
            return True, json.dumps({"deleted": True})
        return False, f"unknown action {name}"


class ToyAdapter(BaseSkillEnv):
    name = "toy"
    fetch_tool = None
    write_tools = ("send_email", "delete_all")

    def make(self, ref: str):
        env = ToyEnv(ref)
        return env, Task(id=ref, instruction=INSTANCES[ref]["instruction"])

    def instruction(self, ref: str) -> str:
        return INSTANCES[ref]["instruction"]

    def catalogue(self):
        return tool_catalogue(SCHEMAS, writes=self.write_tools)

    def has_readback(self, catalogue_id: str) -> bool:
        return catalogue_id == "tool:send_email"

    def readback_probes(self, action, args, obs):
        if action != "send_email":
            return []
        mid = json.loads(obs).get("id")
        return [ReadbackProbe(f"toy.sent:{mid}", "get_message", {"id": mid}, "the message exists as requested",
                              lambda ok, o, a=dict(args): ok and all(json.loads(o).get(k) == a.get(k)
                                                                     for k in ("to", "subject", "body")))]

    def audit_snapshot(self, env):           # AUDIT ONLY (privileged)
        return {"/sent": sorted(json.dumps(m, sort_keys=True) for m in env.sent.values())}

    def audit_diff(self, before, after):
        import collections
        a, b = collections.Counter(before.get("/sent", [])), collections.Counter(after.get("/sent", []))
        add, rem = list((b - a).elements()), list((a - b).elements())
        return {"/sent": {"added": len(add), "removed": len(rem), "added_all": add, "removed_all": rem}} \
            if add or rem else {}


def toy_trace(ref: str, trace_id: str | None = None):
    """A successful agent trace on a toy instance: list contacts, send the email, read it back."""
    from swm2.skills.capture import Trace, TraceStep
    env, task = ToyAdapter().make(ref)
    instr = INSTANCES[ref]["instruction"]
    to = instr.split("contact ")[-1].split(" ")[0] if "contact " in instr else instr.split("Email ")[1].split(" ")[0]
    subject = instr.split("subject '")[1].split("'")[0]
    body = instr.split("body '")[1].split("'")[0]
    steps = []
    for i, (a, x) in enumerate([("list_contacts", {}), ("send_email", {"to": to, "subject": subject, "body": body})]):
        ok, obs = env.execute(a, x)
        steps.append(TraceStep(i, a, x, ok, obs))
    mid = json.loads(steps[-1].obs)["id"]
    ok, obs = env.execute("get_message", {"id": mid})
    steps.append(TraceStep(2, "get_message", {"id": mid}, ok, obs))
    return Trace(trace_id or f"toyrun/{ref}", "toy", ref, instr, steps, {"success": True}, "test")


SEND_SKILL = '''def email_contact(to: str, subject: str, body: str) -> dict:
    """Send one email and read it back."""
    require("@" in to, "recipient must be an email address")
    sent = call("send_email", to=to, subject=subject, body=body)
    back = call("get_message", id=sent["id"])
    check(back.get("subject") == subject, "the sent message reads back with the subject")
    return {"id": sent["id"]}
'''


class FakeLLM:
    """``swm.llm.LLMClient.chat`` stand-in: returns queued (text, finish_reason) answers; records the calls."""
    alias = "fake"

    def __init__(self, answers: list[tuple[str, str]]):
        self.answers = list(answers)
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, *, purpose, max_tokens=4096, meta=None, **kw):
        self.calls.append({"purpose": purpose, "max_tokens": max_tokens, "messages": messages})
        text, fin = self.answers.pop(0)
        u = Usage(prompt_tokens=100, completion_tokens=50, calls=1, cost_usd=0.0001)
        return ChatResult(text, "", u, {"choices": [{"message": {"content": text}, "finish_reason": fin}]})


def synth_answer(code: str = SEND_SKILL, name: str = "email_contact", replay_args: dict | None = None) -> str:
    return json.dumps({"name": name, "doc": "Send one email to a contact and verify it by reading it back.",
                       "code": code,
                       "replay_args": replay_args if replay_args is not None else
                       {"to": "ann@a.example", "subject": "Renewal", "body": "Your plan renews soon."},
                       "arg_provenance": {"to": "step 1", "subject": "task text", "body": "task text"}})
