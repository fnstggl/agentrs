"""Backend selection of sandbox_exec.run_sandboxed (nsbox | interp | interp-proc), what is recorded about it, and
the fail-closed paths:

* selection: argument > set_backend() > $SWM2_SKILL_BACKEND > nsbox when it works > interp; unknown names refused;
* an nsbox that was asked for and cannot run: a recorded ``SandboxUnavailable`` run (no exception, nothing
  executed, no in-process fallback), no leaked pipe descriptors, and a machine-readable reason on the candidate;
* admission evidence names the backend; a skill validated under one backend family is refused by the plugin under
  the other until ``revalidate_backend`` has re-run its cases;
* the static gate rejects non-interpretable code at rung S when an interpreter backend is the active one (and only
  flags it under nsbox);
* interp-proc: the parent is the wall clock (a stuck child is killed).
"""
from __future__ import annotations

import json
import os

import pytest

from swm.agent import Task
from swm2.sandbox import runner
from swm2.sandbox.skills import SkillLimits, run_skill
from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator
from swm2.skills import sandbox_exec as SE
from swm2.skills.admission import revalidate_backend
from swm2.skills.capture import TraceStore
from swm2.skills.learner_tools import SkillsKit
from swm2.skills.plugin import SkillsPlugin
from swm2.skills.record import EvidenceItem, SkillRecord
from swm2.skills.sandbox_exec import (BACKEND_ENV, BACKENDS, EffectBroker, backend_family, backend_status,
                                      run_sandboxed, select_backend, set_backend)
from swm2.skills.static_gate import static_gate

from swm2_skills_toy import SEND_SKILL, FakeLLM, ToyAdapter, ToyEnv, synth_answer, toy_trace

ARGS = {"to": "ed@e.example", "subject": "Hi", "body": "Hello."}


@pytest.fixture(autouse=True)
def _clean_selection(monkeypatch):
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    set_backend(None)
    yield
    set_backend(None)


def _broker(env=None, grant=("send_email", "get_message")):
    env = env or ToyEnv("toy.t4")
    return EffectBroker(env.execute, list(grant), key_fn=lambda a, k: a,
                        is_write=lambda a, k: a in ToyAdapter.write_tools), env


def _nsbox_down(monkeypatch, why="the namespace sandbox needs Linux namespaces (test)"):
    """Make nsbox statically unavailable, as on macOS (on Linux this simulates it; on macOS it is the truth)."""
    monkeypatch.setattr(SE, "unavailable_reason", lambda: why)
    monkeypatch.setattr(runner, "unavailable_reason", lambda: why)
    monkeypatch.setitem(SE._probe_cache, "nsbox", (False, why))


# ----------------------------------------------------------------------------------------------- selection
def test_selection_order_and_unknown_names(monkeypatch):
    assert BACKENDS == ("nsbox", "interp", "interp-proc")
    auto = select_backend()
    assert auto == ("nsbox" if backend_status("nsbox")[0] else "interp")       # nsbox when it works, else interp
    monkeypatch.setenv(BACKEND_ENV, "interp-proc")
    assert select_backend() == "interp-proc"
    set_backend("interp")
    assert select_backend() == "interp"                                         # config beats the environment
    assert select_backend("nsbox") == "nsbox"                                   # the argument beats both
    set_backend(None)
    monkeypatch.setenv(BACKEND_ENV, "exec")
    with pytest.raises(ValueError, match="unknown skill backend 'exec'"):
        select_backend()
    with pytest.raises(ValueError):
        set_backend("in-process")
    with pytest.raises(ValueError):
        run_sandboxed({"f": "def f():\n    return 1\n"}, "f", {}, _broker()[0], backend="python")
    assert backend_family("nsbox") == "python" and backend_family("interp") == backend_family("interp-proc") == "interp"
    assert backend_status("interp") == (True, "") and not backend_status("nope")[0]


def test_auto_selection_falls_back_to_interp_only_when_nsbox_cannot_run(monkeypatch):
    _nsbox_down(monkeypatch)
    assert select_backend() == "interp"
    broker, env = _broker()
    run = run_sandboxed({"email_contact": SEND_SKILL}, "email_contact", ARGS, broker)
    assert run.ok and run.backend == "interp" and len(env.sent) == 1
    monkeypatch.setitem(SE._probe_cache, "nsbox", (True, ""))                   # a host where the probe run works
    assert select_backend() == "nsbox"


@pytest.mark.parametrize("how", ["argument", "environment", "config"])
def test_requested_nsbox_unavailable_fails_closed_and_leaks_no_fd(monkeypatch, how):
    _nsbox_down(monkeypatch)
    kw = {}
    if how == "argument":
        kw["backend"] = "nsbox"
    elif how == "environment":
        monkeypatch.setenv(BACKEND_ENV, "nsbox")
    else:
        set_backend("nsbox")
    before = len(os.listdir("/dev/fd"))
    for _ in range(20):
        broker, env = _broker()
        run = run_sandboxed({"email_contact": SEND_SKILL}, "email_contact", ARGS, broker, **kw)   # no exception
        assert not run.ok and not run.claimed_ok and run.backend == "nsbox"
        assert run.error_type == "SandboxUnavailable" and run.error.startswith("sandbox unavailable:")
        assert "nothing was executed" in run.error and "Linux namespaces" in run.error
        assert env.log == [] and broker.log == [] and run.result is None       # no fallback ran the skill
    assert len(os.listdir("/dev/fd")) == before


def test_popen_failure_inside_the_nsbox_path_closes_the_pipes(monkeypatch):
    """The audit's leak: popen raised after the four pipe ends were opened. Now every start failure closes them and
    is a recorded SandboxUnavailable (OSError / SandboxUnavailable), in sandbox_exec and in sandbox.skills."""
    monkeypatch.setattr(SE, "unavailable_reason", lambda: "")                  # pretend the static check passed

    def boom(spec, **kw):
        raise runner.SandboxUnavailable("os.memfd_create is not available")
    monkeypatch.setattr(SE, "popen", boom)
    before = len(os.listdir("/dev/fd"))
    for _ in range(20):
        broker, env = _broker()
        run = run_sandboxed({"email_contact": SEND_SKILL}, "email_contact", ARGS, broker, backend="nsbox")
        assert run.error_type == "SandboxUnavailable" and "memfd_create" in run.error and env.log == []
    assert len(os.listdir("/dev/fd")) == before
    import swm2.sandbox.skills as SK
    monkeypatch.setattr(SK, "popen", boom)
    for _ in range(20):
        with pytest.raises(runner.SandboxUnavailable):
            run_skill("def f():\n    return 1\n", "f", {})
    assert len(os.listdir("/dev/fd")) == before


def test_runner_reports_why_it_is_unavailable(monkeypatch):
    monkeypatch.setattr(runner.sys, "platform", "darwin")
    assert "darwin" in runner.unavailable_reason()
    with pytest.raises(runner.SandboxUnavailable, match="Linux namespaces"):
        runner.popen(runner.SandboxSpec(argv=["/usr/bin/true"]))
    monkeypatch.setattr(runner.sys, "platform", "linux")
    monkeypatch.delattr(runner.os, "memfd_create", raising=False)
    assert "memfd_create" in runner.unavailable_reason()


# ----------------------------------------------------------------------------------------------- admission records
def _world(tmp_path, backend):
    ad = ToyAdapter()
    log = LLMCallLog(tmp_path / "calls.jsonl")
    lib = SkillLibrary.open(tmp_path / "lib", log, allow_fake=True)            # mechanics mode: fake provenance
    traces = TraceStore([toy_trace(r) for r in ("toy.t1", "toy.t2", "toy.t3", "toy.t4")])
    val = Validator(ad, run_id="swm3_test", audit=AuditLog(tmp_path / "audit.jsonl"), backend=backend)
    kit = SkillsKit(lib, ad, FakeLLM([(synth_answer(), "stop")]), log, val, traces=traces, learner_run="swm3_test")
    out = kit.synthesize("toyrun/toy.t1#1")
    assert out["ok"], out
    return ad, lib, val, kit, out["name"]


def test_candidate_carries_a_machine_readable_reason_when_the_sandbox_is_unavailable(tmp_path, monkeypatch):
    _nsbox_down(monkeypatch)
    ad, lib, val, kit, name = _world(tmp_path, "nsbox")
    res = kit.admit(name)                                                        # no uncaught AttributeError
    assert res["status"] == "candidate"
    rec = SkillLibrary.open(tmp_path / "lib", LLMCallLog(tmp_path / "calls.jsonl"), allow_fake=True).current(name)
    assert rec.status == "candidate"                                             # read back from disk
    err = rec.meta["sandbox_error"]
    assert err["error_type"] == "SandboxUnavailable" and err["backend"] == "nsbox" and err["cases"]
    assert "Linux namespaces" in err["reason"] and err["run_id"] == "swm3_test"
    s_ev = [e for e in rec.evidence if e.level == "S"][-1]
    l1_ev = [e for e in rec.evidence if e.level == "L1"][-1]
    assert s_ev.verdict == "pass" and s_ev.detail["backend"] == "nsbox"          # the static-gate evidence is kept
    assert l1_ev.verdict == "fail" and l1_ev.detail["backend"] == "nsbox"
    assert l1_ev.detail["error_type"] == "SandboxUnavailable" and "sandbox unavailable" in l1_ev.detail["error"]
    assert any("SandboxUnavailable" in r for r in l1_ev.reasons)
    assert "validated_backend" not in rec.meta
    # the same candidate under the interpreter: admitted, the stale reason is cleared, the evidence says which
    val.backend = "interp"
    res = kit.admit(name)
    rec = lib.current(name)
    assert res["status"] == "admitted_L2" and "sandbox_error" not in rec.meta
    assert rec.meta["validated_backend"] == "interp"
    passed = [e for e in rec.evidence if e.level in ("L1", "L2") and e.verdict == "pass" and e.case
              and not e.case.startswith("revalidate")]
    assert len(passed) >= 3 and all(e.detail["backend"] == "interp" for e in passed)
    assert [e for e in rec.evidence if e.level == "S"][-1].detail["backend"] == "interp"


class _Ctx:
    def __init__(self, env):
        self.env = env
        self.events = []

    def execute(self, action, args, *, source="llm"):
        return self.env.execute(action, args)

    def log(self, *a, **k):
        self.events.append((a, k))


def test_plugin_refuses_a_skill_validated_under_another_backend_until_revalidated(tmp_path, monkeypatch):
    ad, lib, val, kit, name = _world(tmp_path, "interp")
    assert kit.admit(name)["status"] == "admitted_L2"
    task = Task(id="toy.t4", instruction="Email ed@e.example with subject 'Hi' and body 'Hello.'")
    same = SkillsPlugin(lib, ad, run_id="swm3_test", backend="interp")
    assert [t.name for t in same.tools(task)] == ["skill__" + name]
    assert same.invoke(_Ctx(ToyEnv("toy.t4")), name, ARGS).ok and same.uses[-1]["backend"] == "interp"
    if backend_status("interp-proc")[0]:                      # same family (the same interpreter): no re-validation
        proc = SkillsPlugin(lib, ad, run_id="swm3_test", backend="interp-proc")
        proc.tools(task)
        assert proc.invoke(_Ctx(ToyEnv("toy.t4")), name, ARGS).ok and proc.uses[-1]["backend"] == "interp-proc"
    # another family: not listed, and invoke refuses before anything runs
    other = SkillsPlugin(lib, ad, run_id="swm3_test", backend="nsbox")
    assert other.tools(task) == []
    env = ToyEnv("toy.t4")
    res = other.invoke(_Ctx(env), name, ARGS)
    assert not res.ok and "validated under skill backend 'interp'" in res.observation and env.log == []
    assert "re-validated" in res.observation and other.uses == []
    # a record from before backends existed was validated under nsbox: refused under the interpreter ...
    rec = lib.current(name)
    rec.meta = {k: v for k, v in rec.meta.items() if k != "validated_backend"}
    lib.save(rec, "test: a record admitted before validated_backend existed")
    legacy = SkillsPlugin(lib, ad, run_id="swm3_test", backend="interp")
    assert legacy.tools(task) == []
    env = ToyEnv("toy.t4")
    res = legacy.invoke(_Ctx(env), name, ARGS)
    assert not res.ok and "validated under skill backend 'nsbox'" in res.observation and env.log == []
    # ... until its regression cases have been re-run under the interpreter
    n_before = len(lib.current(name).evidence)
    ok, fails = revalidate_backend(lib, lib.current(name), val)
    rec = lib.current(name)
    assert ok and fails == [] and rec.meta["validated_backend"] == "interp" and rec.status == "admitted_L2"
    assert len(rec.evidence) == n_before + len(rec.regression_cases)
    assert all(e.detail["backend"] == "interp" for e in rec.evidence[n_before:])
    assert [t.name for t in legacy.tools(task)] == ["skill__" + name]
    assert legacy.invoke(_Ctx(ToyEnv("toy.t4")), name, ARGS).ok
    # re-validation under a backend that cannot run fails, records why, and moves nothing
    _nsbox_down(monkeypatch)
    val.backend = "nsbox"
    ok, fails = revalidate_backend(lib, lib.current(name), val)
    rec = lib.current(name)
    assert not ok and fails and rec.meta["validated_backend"] == "interp" and rec.status == "admitted_L2"
    assert rec.meta["sandbox_error"]["error_type"] == "SandboxUnavailable"


def test_revalidation_does_not_inflate_l2_or_touch_thresholds(tmp_path):
    from swm2.skills.record import L2_MIN_INSTANCES
    ad, lib, val, kit, name = _world(tmp_path, "interp")
    kit.admit(name)
    rec = lib.current(name)
    inst = rec.l2_instances_passed()
    revalidate_backend(lib, rec, val)
    revalidate_backend(lib, lib.current(name), val)
    assert lib.current(name).l2_instances_passed() == inst and L2_MIN_INSTANCES == 2


# ----------------------------------------------------------------------------------------------- static gate
DUNDER_ATTRIBUTE = '''def email_contact(to: str, subject: str, body: str) -> dict:
    """Send one email and read it back."""
    sent = call("send_email", to=to, subject=subject, body=body)
    back = call("get_message", id=sent["id"])
    check(back.get("subject") == subject, "the sent message reads back with the subject")
    return {"id": sent["id"], "kind": sent.__class__.__name__}
'''
WITH_BLOCK = SEND_SKILL.replace('    return {"id": sent["id"]}\n',
                                '    label = "id {0}".format(sent["id"])\n    return {"id": sent["id"], "l": label}\n')


def test_static_gate_rejects_non_interpretable_code_under_the_interp_backend():
    ad = ToyAdapter()
    ok = static_gate(SEND_SKILL, "email_contact", ad, backend="interp")
    assert ok.passed and not ok.failed("interp")
    for backend in ("interp", "interp-proc"):
        rep = static_gate(WITH_BLOCK, "email_contact", ad, backend=backend)
        assert not rep.passed and rep.failed("interp")
        why = [r for r in rep.rejections if r.startswith("interp:")][0]
        assert "line 7" in why and "method .format() is not available" in why and "f-string" in why   # repairable
    # under nsbox (full Python) the same finding is a portability flag, not a rejection
    rep = static_gate(WITH_BLOCK, "email_contact", ad, backend="nsbox")
    assert rep.passed and any(f.startswith("interp:") for f in rep.flags)
    # nothing else is relaxed: v1's dialect check still rejects first what it always rejected
    rep = static_gate(DUNDER_ATTRIBUTE, "email_contact", ad, backend="interp")
    assert not rep.passed and rep.failed("dialect")


def test_admission_stops_at_S_with_the_repairable_reason(tmp_path):
    ad = ToyAdapter()
    log = LLMCallLog(tmp_path / "calls.jsonl")
    lib = SkillLibrary.open(tmp_path / "lib", log, allow_fake=True)
    traces = TraceStore([toy_trace(r) for r in ("toy.t1", "toy.t2", "toy.t3")])
    val = Validator(ad, run_id="swm3_test", backend="interp")
    kit = SkillsKit(lib, ad, FakeLLM([(synth_answer(code=WITH_BLOCK), "stop")]), log, val, traces=traces,
                    learner_run="swm3_test")
    out = kit.synthesize("toyrun/toy.t1#1")
    res = kit.admit(out["name"])
    rec = lib.current(out["name"])
    assert res["status"] == "candidate" and rec.status == "candidate"
    s_ev = [e for e in rec.evidence if e.level == "S"][-1]
    assert s_ev.verdict == "fail" and s_ev.detail["backend"] == "interp"
    assert any("method .format() is not available" in r and "line 7" in r for r in s_ev.reasons)
    assert not [e for e in rec.evidence if e.level == "L1"]                      # rejected at rung S: nothing ran


# ----------------------------------------------------------------------------------------------- interp-proc
def test_interp_proc_parent_kills_a_stuck_child(tmp_path, monkeypatch):
    """The cooperative limits live in the child; the wall clock that cannot be ignored is the parent's: a child that
    never answers (here: a stand-in script that sleeps) is killed and the run is a recorded Timeout."""
    if not backend_status("interp-proc")[0]:
        pytest.skip("backend interp-proc unavailable here")
    stuck = tmp_path / "stuck_child.py"
    stuck.write_text("import time\ntime.sleep(600)\n")
    monkeypatch.setattr(SE, "INTERP_CHILD", stuck)
    broker, env = _broker()
    run = run_sandboxed({"email_contact": SEND_SKILL}, "email_contact", ARGS, broker, backend="interp-proc",
                        limits=SkillLimits(wall_s=0.5, cpu_s=2))
    assert not run.ok and run.timed_out and run.error_type == "Timeout" and run.wall_s < 10
    assert run.exit_code is not None and run.exit_code != 0 and env.log == []
    assert "broker deadline passed" in run.violations


def test_interp_proc_unavailable_is_recorded_not_raised(monkeypatch):
    monkeypatch.setitem(SE._probe_cache, "interp-proc", (False, "probe run failed: test"))
    broker, env = _broker()
    run = run_sandboxed({"email_contact": SEND_SKILL}, "email_contact", ARGS, broker, backend="interp-proc")
    assert not run.ok and run.error_type == "SandboxUnavailable" and "probe run failed" in run.error
    assert env.log == []


def test_evidence_items_round_trip_with_the_backend(tmp_path):
    ad, lib, val, kit, name = _world(tmp_path, "interp")
    kit.admit(name)
    payload = json.loads(json.dumps(lib.current(name).to_payload()))
    again = SkillRecord.from_payload(payload)
    assert again.meta["validated_backend"] == "interp"
    assert all(isinstance(e, EvidenceItem) for e in again.evidence)
    assert {e.detail.get("backend") for e in again.evidence if e.level in ("S", "L1", "L2") and e.detail} == {"interp"}
