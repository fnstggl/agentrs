"""Shared fixture for the SWM3 contract / planner tests: a small record-workflow environment with agent-visible
read-backs, its SkillEnv adapter, the "LLM outputs" a scripted model returns for it, and a helper that takes those
through the real pipeline (logged fake call -> candidate -> S, L1, L2 -> admitted through the library API).

    records: {id, status: draft | approved | published, locked: bool, channel, title}
    get_record(id)         read
    approve(id)            draft -> approved          (on some instances it also LOCKS the record: ``lock_on_approve``)
    publish(id, channel)   approved and not locked -> published, channel set
    unlock(id)             locked -> not locked
    touch(id, label)       idempotent write (the same call twice leaves the same state): sets ``label``

MECHANICS ONLY: the skill code below is test input playing the role of a model output; it reaches the library only
as the answer of a logged ``skill_synthesize`` call (accepted with ``allow_fake=True``, never counted as learned).
"""
from __future__ import annotations

import json
from typing import Any

from swm.agent import Task

from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator
from swm2.skills.capture import Trace, TraceStep, TraceStore
from swm2.skills.catalogue import tool_catalogue
from swm2.skills.envs import BaseSkillEnv, ReadbackProbe
from swm2.skills.learner_tools import SkillsKit

from swm2_skills_toy import FakeLLM


def _rec(rid: str, status: str, locked: bool = False, channel: str = "", title: str = "") -> dict[str, Any]:
    return {"id": rid, "status": status, "locked": locked, "channel": channel, "title": title or f"Report {rid}",
            "label": ""}


INSTANCES: dict[str, dict[str, Any]] = {
    # training instances: one draft, one approved, one approved + locked record each (different ids everywhere)
    "flow.t1": {"records": [_rec("rec_a1", "draft"), _rec("rec_b1", "approved"), _rec("rec_c1", "approved", True)],
                "channel": "news"},
    "flow.t2": {"records": [_rec("rec_a2", "draft"), _rec("rec_b2", "approved"), _rec("rec_c2", "approved", True)],
                "channel": "sales"},
    "flow.t3": {"records": [_rec("rec_a3", "draft"), _rec("rec_b3", "approved"), _rec("rec_c3", "approved", True)],
                "channel": "legal"},
    # unseen instances (never part of any validation case)
    "flow.x": {"records": [_rec("rec_x7", "draft")], "channel": "press"},
    "flow.y": {"records": [_rec("rec_y7", "draft")], "channel": "press", "lock_on_approve": ["rec_y7"]},
    "flow.z": {"records": [_rec("rec_z7", "published", channel="old")], "channel": "press"},
    "flow.p": {"records": [_rec("rec_p7", "approved")], "channel": "press"},
    "flow.q": {"records": [_rec("rec_q7", "approved", True)], "channel": "press"},
}


def _instruction(ref: str) -> str:
    rs = INSTANCES[ref]["records"]
    if len(rs) < 3:
        return f"Publish record {rs[0]['id']} to channel {INSTANCES[ref]['channel']}."
    return (f"Approve record {rs[0]['id']}. Publish record {rs[1]['id']} to channel {INSTANCES[ref]['channel']}. "
            f"Unlock record {rs[2]['id']}. Touch record {rs[0]['id']} with label seen-{INSTANCES[ref]['channel']}.")


def _schema(name: str, desc: str, **props: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in props.items()}}}}


SCHEMAS = [_schema("get_record", "Read one record", id="string"), _schema("approve", "Approve a draft", id="string"),
           _schema("publish", "Publish an approved record", id="string", channel="string"),
           _schema("unlock", "Unlock a record", id="string"), _schema("touch", "Label a record", id="string", label="string")]


class FlowEnv:
    def __init__(self, ref: str):
        self.ref = ref
        self.records = {r["id"]: dict(r) for r in INSTANCES[ref]["records"]}
        self.lock_on_approve = set(INSTANCES[ref].get("lock_on_approve") or [])
        self.log: list[tuple[str, dict]] = []
        self.down = False                       # the service is not connected
        self.fail_publish_after_write = False   # the publish is applied, then the call reports an error
        self.silent_publish = False             # publish answers ok but changes nothing
        self.publish_channel_override = None    # publish goes to this channel whatever was asked
        self.touch_flaky = 0                    # this many touch calls are applied but answer with an error
        self.read_fails = False                 # get_record errors (not "not found")

    def tool_schemas(self):
        return SCHEMAS

    def execute(self, name: str, args: dict) -> tuple[bool, str]:
        self.log.append((name, dict(args)))
        if self.down:
            return False, json.dumps({"error": "service not connected"})
        r = self.records.get(args.get("id"))
        if name == "get_record":
            if self.read_fails:
                return False, json.dumps({"error": "internal error, try later"})
            return (r is not None), json.dumps(r or {"error": "record not found"})
        if r is None:
            return False, json.dumps({"error": "record not found"})
        if name == "approve":
            if r["status"] != "draft":
                return False, json.dumps({"error": "only a draft can be approved"})
            r["status"] = "approved"
            if r["id"] in self.lock_on_approve:
                r["locked"] = True
            return True, json.dumps({"id": r["id"], "status": "approved"})
        if name == "publish":
            if r["status"] != "approved" or r["locked"]:
                return False, json.dumps({"error": "only an unlocked approved record can be published"})
            if self.silent_publish:
                return True, json.dumps({"id": r["id"], "status": "published"})
            r["status"], r["channel"] = "published", self.publish_channel_override or args.get("channel")
            if self.fail_publish_after_write:
                return False, json.dumps({"error": "timeout while confirming"})
            return True, json.dumps({"id": r["id"], "status": "published"})
        if name == "unlock":
            if not r["locked"]:
                return False, json.dumps({"error": "the record is not locked"})
            r["locked"] = False
            return True, json.dumps({"id": r["id"], "locked": False})
        if name == "touch":
            r["label"] = args.get("label")
            if self.touch_flaky > 0:
                self.touch_flaky -= 1
                return False, json.dumps({"error": "timeout while confirming"})
            return True, json.dumps({"id": r["id"], "label": r["label"]})
        return False, f"unknown action {name}"


def _field_is(field: str, want: Any):
    def pred(ok: bool, obs: str) -> bool:
        try:
            return bool(ok) and json.loads(obs).get(field) == want
        except (ValueError, AttributeError):
            return False
    return pred


class FlowAdapter(BaseSkillEnv):
    name = "flow"
    fetch_tool = None
    write_tools = ("approve", "publish", "unlock", "touch")
    idempotent_tools = ("touch",)
    schemas = SCHEMAS

    def make(self, ref: str):
        return FlowEnv(ref), Task(id=ref, instruction=_instruction(ref))

    def instruction(self, ref: str) -> str:
        return _instruction(ref)

    def catalogue(self):
        return tool_catalogue(self.schemas, writes=self.write_tools)

    def idempotent(self, capability: str) -> bool:
        return capability in self.idempotent_tools

    def has_readback(self, catalogue_id: str) -> bool:
        return catalogue_id.split(":", 1)[-1] in self.write_tools

    def readback_probes(self, action, args, obs):
        want = {"approve": ("status", "approved"), "publish": ("status", "published"), "unlock": ("locked", False),
                "touch": ("label", args.get("label"))}.get(action)
        if want is None:
            return []
        rid = args.get("id")
        return [ReadbackProbe(f"flow.{action}:{rid}", "get_record", {"id": rid},
                              f"get_record shows {want[0]} == {want[1]!r}", _field_is(*want))]


def flow_trace(ref: str) -> Trace:
    """A successful agent trace on a training instance: read, write, read back -- for each of the four writes."""
    env, _ = FlowAdapter().make(ref)
    a, b, c = (r["id"] for r in INSTANCES[ref]["records"])
    ch = INSTANCES[ref]["channel"]
    plan = [("get_record", {"id": a}), ("approve", {"id": a}), ("get_record", {"id": a}),
            ("get_record", {"id": b}), ("publish", {"id": b, "channel": ch}), ("get_record", {"id": b}),
            ("get_record", {"id": c}), ("unlock", {"id": c}), ("get_record", {"id": c}),
            ("get_record", {"id": a}), ("touch", {"id": a, "label": f"seen-{ch}"}), ("get_record", {"id": a})]
    steps = []
    for i, (act, args) in enumerate(plan):
        ok, obs = env.execute(act, args)
        steps.append(TraceStep(i, act, args, ok, obs))
    return Trace(f"flowrun/{ref}", "flow", ref, _instruction(ref), steps, {"success": True}, "test")


APPROVE = '''def approve_record(record_id: str) -> dict:
    """Approve a draft record and read it back."""
    rec = call("get_record", id=record_id)
    require(rec.get("status") == "draft", "the record must be a draft")
    call("approve", id=record_id)
    after = call("get_record", id=record_id)
    check(after.get("status") != rec.get("status") and after.get("status") == "approved",
          "the record reads back approved")
    return {"status": after.get("status")}
'''
PUBLISH = '''def publish_record(record_id: str, channel: str) -> dict:
    """Publish an approved, unlocked record to a channel and read it back."""
    rec = call("get_record", id=record_id)
    require(rec.get("status") == "approved", "the record must be approved")
    require(rec.get("locked") == False, "the record must not be locked")
    call("publish", id=record_id, channel=channel)
    after = call("get_record", id=record_id)
    check(after.get("status") == "published" and after.get("channel") == channel, "published to the channel")
    return {"status": after.get("status"), "channel": after.get("channel")}
'''
UNLOCK = '''def unlock_record(record_id: str) -> dict:
    """Unlock a locked record and read it back."""
    rec = call("get_record", id=record_id)
    require(rec.get("locked") == True, "the record must be locked")
    call("unlock", id=record_id)
    after = call("get_record", id=record_id)
    check(after.get("locked") != rec.get("locked") and after.get("locked") == False,
          "the record reads back unlocked")
    return {"locked": after.get("locked")}
'''
# its own check is weaker than what its validation runs showed: it never looks at the channel
PUBLISH_WEAK = '''def publish_weak(record_id: str, channel: str) -> dict:
    """Publish an approved, unlocked record to a channel."""
    rec = call("get_record", id=record_id)
    require(rec.get("status") == "approved", "the record must be approved")
    require(rec.get("locked") == False, "the record must not be locked")
    call("publish", id=record_id, channel=channel)
    after = call("get_record", id=record_id)
    check(after.get("status") != rec.get("status") and after.get("status") == "published",
          "the record reads back published")
    return {"status": "published", "channel": channel}
'''
TOUCH = '''def touch_record(record_id: str, label: str) -> dict:
    """Label a record (idempotent: the same call twice leaves the same state) and read it back."""
    call("touch", id=record_id, label=label)
    after = call("get_record", id=record_id)
    check(after.get("label") == label, "the record reads back with the label")
    return {"label": after.get("label")}
'''
# write step of each skill in flow_trace, and the replay arguments on flow.t1
UNITS = {"approve_record": (APPROVE, 1, {"record_id": "rec_a1"}),
         "publish_record": (PUBLISH, 4, {"record_id": "rec_b1", "channel": "news"}),
         "unlock_record": (UNLOCK, 7, {"record_id": "rec_c1"}),
         "publish_weak": (PUBLISH_WEAK, 4, {"record_id": "rec_b1", "channel": "news"}),
         "touch_record": (TOUCH, 10, {"record_id": "rec_a1", "label": "seen-news"})}


def answer(name: str, code: str, replay: dict[str, Any], contract: dict[str, Any] | None = None) -> str:
    d = {"name": name, "doc": (code.split('"""')[1] if '"""' in code else name), "code": code,
         "replay_args": replay, "arg_provenance": {k: "task text" for k in replay}}
    if contract is not None:
        d["contract"] = contract
    return json.dumps(d)


class World:
    """One "process": everything opened from ``root`` (library, call log), a fresh adapter and validator."""

    def __init__(self, root, backend: str = "interp", adapter: Any = None):
        self.root = root
        self.backend = backend
        self.ad = adapter or FlowAdapter()
        self.log = LLMCallLog(root / "llm_calls.jsonl")
        self.lib = SkillLibrary.open(root / "lib", self.log, allow_fake=True)      # mechanics mode
        self.traces = TraceStore([flow_trace(r) for r in ("flow.t1", "flow.t2", "flow.t3")])
        self.val = Validator(self.ad, run_id="swm3_flow", audit=AuditLog(root / "audit.jsonl"), backend=backend)

    def kit(self, answers: list[str]) -> SkillsKit:
        return SkillsKit(self.lib, self.ad, FakeLLM([(a, "stop") for a in answers]), self.log, self.val,
                         traces=self.traces, learner_run="swm3_flow")

    def learn(self, name: str, *, code: str | None = None, contract: dict[str, Any] | None = None) -> dict[str, Any]:
        """Logged fake synthesis -> candidate -> the admission ladder (S, L1, L2). Returns the ladder summary."""
        src, step, replay = UNITS[name]
        kit = self.kit([answer(name, code or src, replay, contract)])
        out = kit.synthesize(f"flowrun/flow.t1#{step}")
        assert out["ok"], out
        return kit.admit(out["name"], int(out["record_id"].rsplit("-v", 1)[1]))      # this version, not "current"

    def learn_all(self, names=("approve_record", "publish_record", "unlock_record")) -> None:
        for n in names:
            res = self.learn(n)
            assert res["status"] == "admitted_L2", (n, res)


class Ctx:
    """A minimal run context over one environment instance (what ``run_task`` gives a plugin tool)."""

    def __init__(self, env: Any):
        self.env = env
        self.events: list[tuple] = []
        self.sources: list[str] = []

    def execute(self, action: str, args: dict, *, source: str = "llm"):
        self.sources.append(source)
        return self.env.execute(action, args)

    def log(self, *a: Any, **k: Any) -> None:
        self.events.append((a, k))


def record_entity(rid: Any) -> dict[str, Any]:
    """The observable entity "record ``rid``" as the contracts name it (the read that shows it)."""
    return {"type": "get_record", "action": "get_record", "args": {"id": rid if isinstance(rid, dict) else {"lit": rid}}}
