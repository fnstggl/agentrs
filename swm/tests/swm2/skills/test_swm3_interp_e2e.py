"""End to end on the interpreter backend (runs on macOS; MECHANICS ONLY: a scripted fake model, never evidence):

    candidate --S + L1--> admitted_L1 --L2 on two other instances--> admitted_L2 --> executed through the executor
    plugin inside run_task --> the process "restarts" (everything is re-opened from disk: the library, the call log,
    a new adapter, a new validator, a new plugin) --> listed again, re-bound, executed again --> L3 settles.

Backend ``interp`` is forced, so the same test runs on Linux; it is repeated with ``interp-proc`` where that
backend can run. Nothing here weakens the ladder: the thresholds are the library's (``L2_MIN_INSTANCES``), the
provenance is the logged fake call (accepted only with ``allow_fake=True``, never counted as learned), the contract
is the one recorded at admission.
"""
from __future__ import annotations

import json

import pytest

from swm.agent import Task
from swm.llm import ChatResult, Usage
from swm2.runtime import run_task
from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator, admit
from swm2.skills.admission import lift_l2
from swm2.skills.capture import TraceStore
from swm2.skills.learner_tools import SkillsKit
from swm2.skills.library import ProvenanceError
from swm2.skills.plugin import SkillsPlugin
from swm2.skills.record import L2_MIN_INSTANCES
from swm2.skills.sandbox_exec import backend_status

from swm2_skills_toy import FakeLLM, ToyAdapter, ToyEnv, synth_answer, toy_trace

# the "LLM output": a skill that uses what real synthesised skills use (nested def, loops, try/except, f-strings,
# comprehensions, dict / str methods, json helpers), with a read before the write and a read-back after it
SKILL = '''def email_contact(to: str, subject: str, body: str) -> dict:
    """Send one email to a known contact and verify it by reading it back."""
    def norm(value):
        return str(value or "").strip().lower()
    require("@" in to, "recipient must be an email address")
    listing = call("list_contacts")
    contacts = listing.get("contacts") if isinstance(listing, dict) else []
    known = {norm(c.get("email")): c for c in contacts if isinstance(c, dict)}
    require(norm(to) in known, f"{to} is not a known contact")
    tier = known[norm(to)].get("tier") or "unknown"
    sent = call("send_email", to=to, subject=subject, body=body)
    message_id = sent["id"] if isinstance(sent, dict) else json_loads(sent)["id"]
    back = None
    for attempt in range(2):
        try:
            back = call("get_message", id=message_id)
            break
        except ToolError:
            continue
    check(isinstance(back, dict) and back.get("subject") == subject, "the sent message reads back with the subject")
    check(back.get("to") == to and back.get("body") == body, "the sent message reads back as requested")
    return {"id": message_id, "tier": tier, "summary": f"{len(body)} chars for {to!r}"}
'''
REPLAY = {"to": "ann@a.example", "subject": "Renewal", "body": "Your plan renews soon."}
NEW_TASK = Task(id="toy.t4", instruction="Email ed@e.example with subject 'Hi' and body 'Hello.'")
NEW_ARGS = {"to": "ed@e.example", "subject": "Hi", "body": "Hello."}


class ScriptedExecutor:
    """Executor stand-in: one call of the learned skill tool, then done."""

    def __init__(self, tool: str, args: dict):
        self.turns = [[(tool, args)], "done"]

    def chat(self, messages, *, purpose, tools=None, max_tokens=4096, meta=None, **kw):
        t = self.turns.pop(0)
        u = Usage(prompt_tokens=1, completion_tokens=1, calls=1)
        if isinstance(t, str):
            return ChatResult(t, "", u, {"choices": [{"message": {"content": t}}]})
        tcs = [{"id": "c0", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in t]
        return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]}, tcs)


def _open(root):
    """What a process start does: open everything from disk."""
    log = LLMCallLog(root / "calls.jsonl")
    return ToyAdapter(), log, SkillLibrary.open(root / "lib", log, allow_fake=True)   # mechanics mode


@pytest.mark.parametrize("backend", ["interp", "interp-proc"])
def test_full_ladder_execute_restart_execute(tmp_path, backend):
    if not backend_status(backend)[0]:
        pytest.skip(f"backend {backend} unavailable here: {backend_status(backend)[1]}")
    # ------------------------------------------------------------------ process 1: learn
    ad, log, lib = _open(tmp_path)
    traces = TraceStore([toy_trace(r) for r in ("toy.t1", "toy.t2", "toy.t3")])
    val = Validator(ad, run_id="swm3_e2e", audit=AuditLog(tmp_path / "audit.jsonl"), audit_reference=True,
                    backend=backend)
    kit = SkillsKit(lib, ad, FakeLLM([(synth_answer(code=SKILL, replay_args=REPLAY), "stop")]), log, val,
                    traces=traces, learner_run="swm3_e2e")
    out = kit.synthesize("toyrun/toy.t1#1")                       # the code enters ONLY as a logged model output
    assert out["ok"], out
    name = out["name"]
    rec = lib.current(name)
    assert rec.status == "candidate" and rec.provenance.origin == "fake" and rec.provenance.llm_call_ids
    plugin = SkillsPlugin(lib, ad, run_id="swm3_e2e", backend=backend)
    assert plugin.tools(NEW_TASK) == [] and plugin.brief(NEW_TASK) == ""             # a candidate is invisible

    # rung S + L1 (the source instance only): candidate -> admitted_L1
    res = admit(lib, rec, val, traces=[traces.get("toyrun/toy.t1")])
    assert res.status == "admitted_L1", res.reasons
    rec = lib.current(name)
    assert rec.status == "admitted_L1" and rec.route_default == "advise" and rec.meta["validated_backend"] == backend
    assert [(e.level, e.verdict) for e in rec.evidence if e.level in ("S", "L1")] == [("S", "pass"), ("L1", "pass")]
    assert plugin.tools(NEW_TASK) == [] and "suggestion (not a tool" in plugin.brief(NEW_TASK)   # advise, not execute
    assert not plugin.invoke(None, name, NEW_ARGS).ok                                 # L1 is never executable

    # one other instance is not enough: the threshold is the library's, untouched
    cases = kit.l2_cases(rec)
    assert L2_MIN_INSTANCES == 2 and {c.instance_ref for c in cases} == {"toy.t2", "toy.t3"}
    varying, _n = kit.varying(rec)
    res = lift_l2(lib, rec, val, cases[:1], traces=traces.all(), varying_values=varying)
    assert lib.current(name).status == "admitted_L1" and any("need 2" in r for r in res.reasons), res.reasons
    # L2 on two other instances: admitted_L1 -> admitted_L2
    rec = lib.current(name)
    res = lift_l2(lib, rec, val, cases, traces=traces.all(), varying_values=varying)
    rec = lib.current(name)
    assert res.status == "admitted_L2" and rec.status == "admitted_L2", res.reasons
    assert rec.route_default == "execute" and rec.l2_instances_passed() == {"toy.t2", "toy.t3"}
    assert rec.meta["validated_backend"] == backend and isinstance(rec.meta.get("contract"), dict)
    ev = [e for e in rec.evidence if e.level in ("S", "L1", "L2") and e.verdict == "pass"]
    assert {e.level for e in ev} == {"S", "L1", "L2"} and all(e.detail["backend"] == backend for e in ev)
    assert all(e.detail["readbacks"] and all(r["holds"] for r in e.detail["readbacks"])
               for e in ev if e.level in ("L1", "L2") and e.case)
    assert AuditLog(tmp_path / "audit.jsonl").agreement()["disagreements"] == []      # audit channel agrees

    # executed through the executor plugin, on an instance it was never validated on
    specs = plugin.tools(NEW_TASK)
    assert [s.name for s in specs] == ["skill__" + name] and "admitted_L2" in specs[0].description
    env = ToyEnv("toy.t4")
    ep, _ctx = run_task(ScriptedExecutor("skill__" + name, NEW_ARGS), env, NEW_TASK, [plugin], env_name="toy")
    # every action goes through ctx.execute: the dry-run precondition check (its read, stopped before the write),
    # then the run itself
    assert [t.source for t in ep.transitions].count(f"skill:{name}") == 4
    assert [a for a, _ in env.log] == ["list_contacts", "list_contacts", "send_email", "get_message"]
    assert list(env.sent.values()) == [{"id": "m4001", **NEW_ARGS}]
    use = plugin.uses[-1]
    assert use["ok"] and use["readbacks_hold"] and use["backend"] == backend and not use["contract_violations"]
    plugin.settle(episode_ok=True)
    assert lib.current(name).uses_ok == 1
    digest_before, version_before = lib.current(name).digest, lib.current(name).version
    del ad, log, lib, val, kit, plugin, traces

    # ------------------------------------------------------------------ process 2: restart, re-bind, execute
    ad2, log2, lib2 = _open(tmp_path)
    rec2 = lib2.current(name)
    assert rec2.status == "admitted_L2" and (rec2.digest, rec2.version) == (digest_before, version_before)
    assert rec2.meta["validated_backend"] == backend and rec2.uses_ok == 1 and rec2.code == SKILL
    assert lib2.verify_provenance(rec2) == []                                         # still the logged output
    with pytest.raises(ProvenanceError):                                              # and still not "learned":
        SkillLibrary.open(tmp_path / "lib_prod", log2).propose(                       # production refuses fakes
            type(rec2).from_payload({**rec2.to_payload(), "status": "candidate"}))
    plugin2 = SkillsPlugin(lib2, ad2, run_id="swm3_e2e_restart", backend=backend)
    assert [s.name for s in plugin2.tools(NEW_TASK)] == ["skill__" + name]
    env2 = ToyEnv("toy.t4")
    ep2, _ = run_task(ScriptedExecutor("skill__" + name, NEW_ARGS), env2, NEW_TASK, [plugin2], env_name="toy")
    assert [a for a, _ in env2.log] == ["list_contacts", "list_contacts", "send_email", "get_message"]
    assert list(env2.sent.values()) == [{"id": "m4001", **NEW_ARGS}]
    assert plugin2.uses[-1]["ok"] and plugin2.uses[-1]["readbacks_hold"] and plugin2.uses[-1]["backend"] == backend
    # the contract recorded at admission is enforced after the restart too: an unknown recipient never gets a write
    env3 = ToyEnv("toy.t4")
    plugin2.tools(NEW_TASK)

    class Ctx:
        def execute(self, action, args, *, source="llm"):
            return env3.execute(action, args)

        def log(self, *a, **k):
            pass
    bad = plugin2.invoke(Ctx(), name, {**NEW_ARGS, "to": "stranger@x.example"})
    assert not bad.ok and env3.sent == {} and "send_email" not in [a for a, _ in env3.log]
    # what the executor is told after a good call: the interpreter's plain result, the actions, the read-back
    good = plugin2.invoke(Ctx(), name, NEW_ARGS)
    obs = json.loads(good.observation)
    assert good.ok and obs["ok"] and obs["violations"] is None and obs["suspect"] is None
    assert obs["result"] == {"id": "m4001", "tier": "basic", "summary": "6 chars for 'ed@e.example'"}
    assert obs["actions"] == ["list_contacts", "send_email", "get_message"] and obs["readbacks"][0]["holds"]
    # L3 bookkeeping continues on the reloaded record; the regression cases still pass after the restart
    plugin2.uses = [u for u in plugin2.uses if u.get("ok")][:1]
    plugin2.settle(episode_ok=True)
    assert lib2.current(name).uses_ok == 2 and lib2.current(name).status == "admitted_L2"
    val2 = Validator(ad2, run_id="swm3_e2e_restart", backend=backend)
    again = [val2.run_case(lib2.current(name), c, lib2.sources_for(lib2.current(name)))
             for c in lib2.current(name).regression_cases]
    assert again and all(r.verdict == "pass" and r.backend == backend for r in again)
