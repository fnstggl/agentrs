"""swm2.skills end to end on a toy environment (no network, no paid calls): discovery -> synthesis (fake model,
logged) -> library (provenance) -> static gate -> sandboxed L1/L2 -> plugin in run_task -> L3 -> maintenance ->
repair, and the learner tools. Needs the swm2 sandbox (skipped where it cannot run)."""
from __future__ import annotations

import json

import pytest

from swm.agent import Task
from swm.llm import ChatResult, Usage
from swm2.learner.engine import LearnBudget, LearnSession
from swm2.runtime import run_task
from swm2.skills import (AuditLog, LLMCallLog, ProvenanceError, SkillLibrary, StatusError, Validator, admit,
                         discover, families)
from swm2.skills.admission import l2_case_from_unit
from swm2.skills.capture import TraceStore
from swm2.skills.generalize import apply_bindings, infer_bindings
from swm2.skills.learner_tools import SkillsKit
from swm2.skills.maintain import record_use, recover, rerun
from swm2.skills.plugin import SkillsPlugin
from swm2.skills.record import Provenance, SkillRecord
from swm2.skills.repair import repair
from swm2.skills.synthesis import synthesize

from swm2_skills_toy import SEND_SKILL, FakeLLM, ToyAdapter, ToyEnv, synth_answer, toy_trace


def _sandbox_ok() -> bool:
    """A capability probe, not a platform check: some skill executor backend (nsbox on Linux, else the dialect
    interpreter) runs a trivial skill behind a broker."""
    from swm3_backends import executor_ok
    return executor_ok()


pytestmark = pytest.mark.skipif(not _sandbox_ok(), reason="no skill executor backend can run here")


@pytest.fixture()
def world(tmp_path):
    ad = ToyAdapter()
    log = LLMCallLog(tmp_path / "calls.jsonl")
    lib = SkillLibrary.open(tmp_path / "lib", log, allow_fake=True)   # mechanics mode: fake-model provenance
    traces = TraceStore([toy_trace("toy.t1"), toy_trace("toy.t2"), toy_trace("toy.t3"), toy_trace("toy.t4")])
    val = Validator(ad, run_id="p2dev_test", audit=AuditLog(tmp_path / "audit.jsonl"), audit_reference=True)
    return ad, log, lib, traces, val


def _unit(ad, traces, ref="toy.t1"):
    units = discover(traces.all(), ad)
    return next(u for u in units if u.instance_ref == ref), units


def test_discovery_units_and_families(world):
    ad, _, _, traces, _ = world
    u, units = _unit(ad, traces)
    assert u.catalogue_id == "tool:send_email" and u.has_readback and u.write_step == 1
    assert u.key == "tool:send_email|body,subject,to"     # plain tool: its argument names
    fams = families(units)
    assert len(fams) == 1 and len(fams[0].traces) == 4
    origins = {v.path: v.origin for v in u.values}
    assert origins["args.to"] in ("instruction", "observation")


def test_synthesis_truncation_retry_and_failure(world):
    ad, log, lib, traces, _ = world
    u, units = _unit(ad, traces)
    tr = traces.get(u.trace_id)
    # first output cut off (finish_reason=length) -> retried once with a larger budget -> ok
    llm = FakeLLM([(synth_answer()[:80], "length"), (synth_answer(), "stop")])
    res = synthesize(llm, log, u, tr, ad, learner_run="p2dev_test")
    assert res.status == "ok" and len(res.call_ids) == 2
    assert llm.calls[1]["max_tokens"] > llm.calls[0]["max_tokens"]
    first, second = log.get(res.call_ids[0]), log.get(res.call_ids[1])
    assert first["finish_reason"] == "length" and first["status"] == "truncated" and first["text"]
    assert second["retry_of"] == first["call_id"] and second["finish_reason"] == "stop"
    # the prompt holds the dialect contract, the slice and the catalogue entry
    prompt = llm.calls[0]["messages"][-1]["content"]
    assert "json_dumps" in prompt and "next" in prompt and "tool:send_email" in prompt and "[step 1]" in prompt
    # truncated twice -> logged as failed, nothing proposed
    llm2 = FakeLLM([("{\"name\": \"x\", \"code\": \"def", "length"), ("{\"name\": \"x\"", "length")])
    res2 = synthesize(llm2, log, u, tr, ad, learner_run="p2dev_test")
    assert res2.status == "failed" and log.get(res2.call_ids[-1])["status"] == "failed"
    assert lib.records() == []


def test_library_rejects_hand_written_and_unverified(world):
    ad, log, lib, traces, _ = world
    hand = SkillRecord(name="email_contact", version=1, code=SEND_SKILL)
    with pytest.raises(ProvenanceError):
        lib.propose(hand)                                           # no provenance at all
    forged = SkillRecord(name="email_contact", version=1, code=SEND_SKILL,
                         provenance=Provenance("p2dev_test", ["trace:x#1"], ["llm-deadbeefdeadbeef"], "llm"))
    with pytest.raises(ProvenanceError, match="not in the call log"):
        lib.propose(forged)                                         # a call id that was never made
    u, _ = _unit(ad, traces)
    res = synthesize(FakeLLM([(synth_answer(), "stop")]), log, u, traces.get(u.trace_id), ad, learner_run="p2dev_test")
    edited = SkillRecord(name="email_contact", version=1, code=SEND_SKILL.replace("subject=subject", "subject='x'"),
                         provenance=res.record.provenance)
    with pytest.raises(ProvenanceError, match="not the output"):
        lib.propose(edited)                                         # code edited after the call
    other = SkillRecord(name="email_contact", version=1, code=SEND_SKILL,
                        provenance=Provenance("", [], res.record.provenance.llm_call_ids, "llm"))
    with pytest.raises(ProvenanceError, match="no learner_run"):
        lib.propose(other)                                          # no learner run / source transitions
    assert res.record.provenance.origin == "fake" and log.get(res.call_ids[-1])["origin"] == "fake"
    prod = SkillLibrary.open(log.path.parent / "lib_prod", log)          # production: no fake provenance
    with pytest.raises(ProvenanceError, match="fake-model call"):
        prod.propose(res.record)
    lib.propose(res.record)                                         # the genuine output enters as a candidate
    assert [r.status for r in lib.records()] == ["candidate"] and lib.admitted() == []
    with pytest.raises(StatusError):
        lib.set_status(res.record, "trusted", "skip the ladder")


def _admitted(world, ref="toy.t1", code=SEND_SKILL):
    ad, log, lib, traces, val = world
    kit = SkillsKit(lib, ad, FakeLLM([(synth_answer(code=code), "stop")]), log, val, traces=traces,
                    learner_run="p2dev_test")
    u, _ = _unit(ad, traces, ref)
    out = kit.synthesize(u.unit_id)
    assert out["ok"], out
    return kit, out


def test_ladder_L1_L2_and_audit(world):
    ad, log, lib, traces, val = world
    kit, out = _admitted(world)
    res = kit.admit(out["name"])
    rec = lib.current("email_contact")
    assert res["status"] == "admitted_L2", res
    assert rec.status == "admitted_L2" and rec.route_default == "execute"   # writes confirmed by read-back
    assert {c.instance_ref for c in rec.regression_cases if c.level == "L2"} >= {"toy.t2", "toy.t3"}
    l1 = [e for e in rec.evidence if e.level == "L1"][0]
    assert l1.verdict == "pass" and l1.detail["readbacks"][0]["holds"]
    assert l1.audit and "audit_id" in l1.audit and "skill_diff" not in l1.audit   # evidence holds a pointer only
    # the audit channel is separate and agrees with the verdicts
    agree = AuditLog(val.audit.path).agreement()
    assert agree["n"] >= 1 and agree["disagreements"] == []
    # L2 arguments were bound from the other traces' requests, LLM-free
    b = infer_bindings({"to": "ann@a.example", "subject": "Renewal", "body": "Your plan renews soon."},
                       kit.unit("toyrun/toy.t1#1").request)
    assert apply_bindings(b, kit.unit("toyrun/toy.t2#1").request) == \
        {"to": "cy@c.example", "subject": "Upgrade", "body": "An upgrade is available."}


def test_memorised_literal_is_held(world):
    ad, log, lib, traces, val = world
    memo = SEND_SKILL.replace('require("@" in to', 'require(to != "bob@b.example" and "@" in to')
    kit, out = _admitted(world, code=memo)
    res = kit.admit(out["name"])
    assert res["status"] == "candidate"
    assert any("bob@b.example" in h for h in res["holds"])           # copied from an observation of the source


def test_wrong_request_fails_L1_with_field_diff(world):
    bad = SEND_SKILL.replace("subject=subject", "subject=subject.upper()")
    kit, out = _admitted(world, code=bad)
    res = kit.admit(out["name"])
    assert res["status"] == "candidate"
    assert any("args.subject differs" in str(r) for r in res["l1"][0][2]), res


def test_plugin_exposes_only_admitted_and_routes_through_ctx(world):
    ad, log, lib, traces, val = world
    plugin = SkillsPlugin(lib, ad, run_id="p2dev_test")
    task = Task(id="toy.t4", instruction="Email ed@e.example with subject 'Hi' and body 'Hello.'")
    kit, out = _admitted(world)
    assert plugin.tools(task) == [] and plugin.brief(task) == ""     # a candidate is invisible
    kit.admit(out["name"])
    specs = plugin.tools(task)
    assert [s.name for s in specs] == ["skill__email_contact"]
    assert "admitted_L2" in specs[0].description and specs[0].parameters["properties"]["to"]["type"] == "string"

    class Exec:
        def __init__(self):
            self.turns = [[("skill__email_contact", {"to": "ed@e.example", "subject": "Hi", "body": "Hello."})],
                          "done"]

        def chat(self, messages, *, purpose, tools=None, max_tokens=4096, meta=None, **kw):
            t = self.turns.pop(0)
            u = Usage(prompt_tokens=1, completion_tokens=1, calls=1)
            if isinstance(t, str):
                return ChatResult(t, "", u, {"choices": [{"message": {"content": t}}]})
            tcs = [{"id": "c0", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in t]
            return ChatResult("", "", u, {"choices": [{"message": {"content": ""}}]}, tcs)

    env = ToyEnv("toy.t4")
    ep, ctx = run_task(Exec(), env, task, [plugin], env_name="toy")
    sources = [t.source for t in ep.transitions]
    assert sources.count("skill:email_contact") >= 2                                 # brokered via ctx.execute
    # review 3 (R2.8b iv): the skill's own read, as the broker logged it, confirms the write -- no extra probe needed
    assert "probe:skills" not in sources
    assert list(env.sent.values())[0]["to"] == "ed@e.example"
    assert plugin.uses[-1]["ok"] and plugin.uses[-1]["readbacks_hold"]
    # L3: three successful uses promote to trusted; a failure in use makes it suspect; regression passes -> back
    for _ in range(2):
        plugin.uses.append(dict(plugin.uses[-1]))
    plugin.settle(episode_ok=True)
    assert lib.current("email_contact").status == "trusted"
    rec = record_use(lib, lib.current("email_contact"), ok=False, readbacks_hold=False, episode_ok=False,
                     run_id="p2dev_test")
    assert rec.status == "suspect" and plugin.tools(task) == []      # suspect: not exposed
    rec, fails = recover(lib, rec, val)
    assert fails == [] and rec.status == "trusted"


def test_drift_rerun_marks_suspect(world, monkeypatch):
    ad, log, lib, traces, val = world
    kit, out = _admitted(world)
    kit.admit(out["name"])
    orig = ToyEnv.execute

    def drifted(self, name, args):                 # the environment changed: subjects are now upper-cased
        if name == "send_email":
            args = {**args, "subject": str(args.get("subject")).upper()}
        return orig(self, name, args)
    monkeypatch.setattr(ToyEnv, "execute", drifted)
    rep = rerun(lib, val, endpoints=["tool:send_email"], reason="drift on send_email")
    assert rep.suspect == ["s-email-contact-v1"] and lib.current("email_contact").status == "suspect"


def test_repair_makes_new_version_and_never_replaces_admitted(world):
    ad, log, lib, traces, val = world
    bad = SEND_SKILL.replace("subject=subject", "subject=subject.upper()")
    kit, out = _admitted(world, code=bad)
    kit.admit(out["name"])
    rec = lib.current("email_contact")
    assert rec.status == "candidate"
    # round 1: draw 1 still wrong, draw 2 fixed
    kit.llm = FakeLLM([(json.dumps({"name": "email_contact", "doc": "d", "code": bad.replace(".upper()", ".lower()")}), "stop"),
                       (json.dumps({"name": "email_contact", "doc": "Send one email and read it back.",
                                    "code": SEND_SKILL, "diagnosis": "subject was altered"}), "stop")])
    r = kit.repair("email_contact")
    assert r["ok"] and r["fixed"] == "s-email-contact-v3", r
    assert [x["status"] for x in r["attempts"]] == ["candidate", "admitted_L2"]
    assert kit.llm.calls[0]["purpose"] == "skill_repair" and "do NOT hardcode" in kit.llm.calls[0]["messages"][-1]["content"]
    assert lib.current("email_contact").version == 3
    assert lib.get("email_contact", 1).status == "retired"          # superseded once v3 was admitted
    # a later unverified version never displaces the admitted one
    kit.llm = FakeLLM([(json.dumps({"name": "email_contact", "doc": "d", "code": bad}), "stop")] * 2)
    v3 = lib.current("email_contact")
    v3.uses_failed += 1
    lib.set_status(v3, "suspect", "failure in use")
    kit.repair("email_contact")
    assert lib.current("email_contact").version == 3                # the suspect v3 still beats unverified v4/v5


def test_third_repair_retires(world):
    ad, log, lib, traces, val = world
    bad = SEND_SKILL.replace("subject=subject", "subject=subject.upper()")
    kit, out = _admitted(world, code=bad)
    rec = lib.current("email_contact")
    rec.repairs = 2
    lib.save(rec, "two repairs so far")
    r = repair(FakeLLM([]), log, lib, rec, [], val, learner_run="p2dev_test")
    assert r.retired and lib.get("email_contact", 1).status == "retired"


def test_learner_tools(world):
    ad, log, lib, traces, val = world
    kit = SkillsKit(lib, ad, FakeLLM([(synth_answer(), "stop")]), log, val, traces=traces, learner_run="p2dev_test")
    tools = kit.tools()
    assert [t.name for t in tools] == ["skill_candidates", "skill_synthesize", "skill_admit", "skill_repair",
                                       "skill_status"]
    s = LearnSession("L2", "material", tools, LearnBudget())
    cands = json.loads(s.call_tool("skill_candidates", {}).observation)
    uid = cands["units"][0]["unit_id"]
    r = s.call_tool("skill_synthesize", {"unit_id": uid})
    assert r.ok, r.observation
    name = json.loads(r.observation)["name"]
    r = s.call_tool("skill_admit", {"name": name})
    assert r.ok and json.loads(r.observation)["status"] == "admitted_L2"
    st = json.loads(s.call_tool("skill_status", {}).observation)
    assert st[0]["status"] == "admitted_L2" and "read-back" in st[0]["evidence"]


def test_l2_without_reference_needs_readback(world):
    """An L2 case without a reference request passes only through read-back; with none it is inconclusive."""
    ad, log, lib, traces, val = world
    kit, out = _admitted(world)
    kit.admit(out["name"])
    rec = lib.current("email_contact")
    from swm2.skills.record import RegressionCase
    case = RegressionCase("L2:toy.t4:fixture", "toy.t4", {"to": "ed@e.example", "subject": "Hi", "body": "Hello."},
                          "L2", "fixture:analyst", {}, [], False)
    r = val.run_case(rec, case, lib.sources_for(rec))
    assert r.verdict == "pass" and r.readbacks and r.readbacks[0]["holds"]

    class NoProbe(ToyAdapter):
        def readback_probes(self, action, args, obs):
            return []
    r2 = Validator(NoProbe(), run_id="p2dev_test").run_case(rec, case, lib.sources_for(rec))
    assert r2.verdict == "inconclusive"


def test_failing_l2_case_blocks_promotion(world):
    """Two passing L2 instances do not promote a skill that fails a third one (a known failing regression case
    would make the next maintenance rerun mark it suspect anyway)."""
    ad, log, lib, traces, val = world
    kit, out = _admitted(world)
    rec = lib.get(out["name"])
    cases = kit.l2_cases(rec)
    assert len({c.instance_ref for c in cases}) >= 2
    from swm2.skills.admission import admit
    from swm2.skills.record import RegressionCase
    t4 = [c for c in cases if c.instance_ref == "toy.t4"] or cases[-1:]
    wrong = RegressionCase("L2:toy.t4:mismatch", "toy.t4", dict(t4[0].args, subject="Changed"), "L2", "test",
                           {}, t4[0].expected_requests, True)      # the args no longer produce the reference
    res = admit(lib, rec, val, traces=[traces.get(kit.unit(out["unit"]).trace_id)],
                l2_cases=[c for c in cases if c.instance_ref != "toy.t4"] + [wrong])
    assert res.status == "admitted_L1", res.summary()
    assert any("L2 blocked" in r for r in res.reasons)
    assert lib.current("email_contact").status == "admitted_L1"
