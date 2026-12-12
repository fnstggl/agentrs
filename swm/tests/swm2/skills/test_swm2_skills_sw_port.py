"""swm2.skills.sw_port: SkillWeaver's explore -> practice -> refine loop on the skills path (P2 round 3, Team SW).

Everything runs on fakes ($0): a fake AutomationBench-like world with two apps (``sw_fake_ab``), a scripted builder
and a scripted executor. No test reads a grader: the only outcome signal is the protocol's stream outcome bit
(``sw_fake_ab.StreamOutcome``), which refuses any non-stream instance.

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python -m pytest -q \\
        tests/swm2/skills/test_swm2_skills_sw_port.py
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sw_fake_ab as F  # noqa: E402

from swm.llm import BudgetExceeded  # noqa: E402
from swm2.runtime.loop import run_task  # noqa: E402
from swm2.skills import AuditLog, SkillLibrary, Validator  # noqa: E402
from swm2.skills.ab import ReservedTaskError  # noqa: E402
from swm2.skills.admission import l2_case_from_unit  # noqa: E402
from swm2.skills.discovery import discover  # noqa: E402
from swm2.skills.plugin import SkillsPlugin  # noqa: E402
from swm2.skills.record import ADMITTED, L2_MIN_INSTANCES  # noqa: E402
from swm2.skills.routing import route  # noqa: E402
from swm2.skills.sw_port import (COUNTS_TOWARD_L2, NATURAL, PRACTICE, PRACTICE_HOLD, REATTEMPT, ClassedStore,  # noqa: E402
                                 EvidenceClassError, FillArgProposer, RunGuard, SWBudget, SWConfig, SWEvidenceLog,
                                 SWLoop, TaskBudgetExceeded, check_l2_cases, make_clients, replay_after_update)
from swm2.skills.sw_port import prompts as P  # noqa: E402
from swm2.skills.sw_port.evidence import tag  # noqa: E402
from swm2.skills.sw_port.inputgate import material_gate  # noqa: E402
from swm2.skills.sw_port.sw_synth import sw_synthesize  # noqa: E402

SW_PORT = Path(__file__).resolve().parents[3] / "src" / "swm2" / "skills" / "sw_port"
SW_UPSTREAM = Path("/home/user/swm_ext/SkillWeaver")


def _sandbox_ok() -> bool:
    """A capability probe, not a platform check: some skill executor backend (nsbox on Linux, else the dialect
    interpreter) runs a trivial skill behind a broker."""
    from swm3_backends import executor_ok
    return executor_ok()


needs_sandbox = pytest.mark.skipif(not _sandbox_ok(), reason="no skill executor backend can run here")


@pytest.fixture(autouse=True)
def _reset_fake():
    F.FakeABWorld.drift = False
    F.ACCESS.clear()
    yield
    F.FakeABWorld.drift = False


def make_loop(tmp_path, *, builder=None, executor=None, stream=None, pool=None, budget=None, config=None,
              outcome=True, practice_instances=None, test_partition=None, run="swp_test"):
    ad = F.FakeABAdapter()
    cl = make_clients(builder or F.ScriptedBuilder(), executor or F.ScriptedExecutor(), tmp_path, learner_run=run,
                      budget=budget or SWBudget(run_cap_usd=1.0))
    lib = SkillLibrary.open(tmp_path / "lib", cl.builder_log, allow_fake=True)   # mechanics mode (fake models)
    val = Validator(ad, run_id=run, audit=AuditLog(tmp_path / "audit.jsonl"), audit_reference=True)
    st = list(stream if stream is not None else F.STREAM)
    oc = F.StreamOutcome(st) if outcome else None
    loop = SWLoop(adapter=ad, library=lib, validator=val, clients=cl, root=tmp_path, learner_run=run, stream=st,
                  pool=list(pool if pool is not None else F.POOL), is_dev=F.is_dev,
                  test_partition=test_partition if test_partition is not None else F.TEST_PARTITION,
                  stream_outcome=oc, practice_instances=practice_instances,
                  config=config or SWConfig(max_turns=8, refine=True, repair=True))
    return loop, ad, lib, val, cl, oc


def _skill(lib, name):
    return lib.current(name)


# ----------------------------------------------------------------------------------------------- end to end
@needs_sandbox
def test_discovered_L1_then_natural_pool_lifts_to_L2_execute(tmp_path):
    loop, ad, lib, val, cl, oc = make_loop(tmp_path, stream=["fab.chat_01"],
                                           budget=SWBudget(run_cap_usd=1.0, synthetic=0, reattempts=0))
    tr = loop.run_stream_task("fab.chat_01")
    assert tr.outcome == {"success": True} and tr.meta["evidence_class"] == NATURAL
    # a skill is discovered from the stream trace and synthesized
    syn = loop.synthesize_new()
    assert [s["name"] for s in syn if s.get("ok")] == ["post_message"]
    # L1: admitted on its source instance only (no other natural instance yet) -> advise
    loop.ladder_due()
    rec = _skill(lib, "post_message")
    assert rec.status == "admitted_L1" and rec.route_default == "advise"
    assert rec.l2_instances_passed() == set()
    # natural pool: the executor (no skill) runs pool tasks whose text needs the unit
    ran = loop.run_pool()
    assert set(ran) == {"fab.chat_02", "fab.chat_03"}                  # ranked by plausibility, mail tasks not run
    rows = loop.evlog.rows(NATURAL, "pool_episode")
    assert {r["instance"] for r in rows} == set(ran) and all(r["counts_toward_L2"] for r in rows)
    # lift on natural evidence, through the unchanged admit (L2_MIN_INSTANCES other instances)
    res = loop.ladder_due()
    rec = _skill(lib, "post_message")
    assert rec.status == "admitted_L2", res
    assert route(rec).route == "execute" and rec.route_default == "execute"
    assert len(rec.l2_instances_passed()) >= L2_MIN_INSTANCES
    l2 = [c for c in rec.regression_cases if c.level == "L2"]
    assert l2 and all(loop.natural.get(c.source[len("trace:"):].rsplit("#", 1)[0]).meta["sw_origin"] == "pool"
                      for c in l2)
    # the regression cases of the admitted skills were replayed after the update (CUAWright port)
    assert any(e["kind"] == "regression_replay" and rec.record_id in e["changed"] for e in loop.events)
    # -> execute: the production plugin serves it, and an executor uses it on a fresh dev instance
    plug = SkillsPlugin(lib, ad, run_id="swp_test_use")
    env, task = ad.make("fab.chat_02")
    ep, _ = run_task(F.ScriptedExecutor(), env, task, [plug], env_name=ad.name, max_turns=4)
    assert any(c["name"] == "skill__post_message" and c["ok"] for c in ep.tool_calls)
    assert any(p["text"] == "Standup in five minutes" for p in env.posts["C02"])


@needs_sandbox
def test_full_loop_two_apps_reaches_execute_and_logs_are_chained(tmp_path):
    loop, ad, lib, val, cl, oc = make_loop(tmp_path)
    rep = loop.run()
    by = {s["record_id"]: s for s in rep["skills"]}
    for name in ("send_email", "post_message"):
        rec = _skill(lib, name)
        assert rec.status == "admitted_L2" and route(rec).route == "execute", by
        assert lib.verify_provenance(rec) == []
    assert rep["evidence_log_ok"] and rep["builder_log_ok"] and rep["executor_log_ok"]
    # builder / executor split: separate models, separate hash-chained logs, disjoint purposes
    bp = {c["purpose"] for c in cl.builder_log.all()}
    ep = {c["purpose"] for c in cl.executor_log.all()}
    assert ep == {"act"} and "act" not in bp and "skill_synthesize" in bp
    assert all(p in ("skill_synthesize", "skill_repair") or p.startswith("sw_") for p in bp)
    assert all(v == "ok" for v in cl.builder_log.chain().values())
    assert all(v == "ok" for v in cl.executor_log.chain().values())
    assert all(c["nonce"] and c["origin"] == "fake" and c["meta"].get("msgs_sha") for c in cl.executor_log.all())
    assert {c["purpose"] for c in cl.builder.llm.calls} == bp and {c["purpose"] for c in cl.executor.llm.calls} == {"act"}
    # the outcome bit was asked for stream tasks only
    assert oc.asked and set(oc.asked) <= set(F.STREAM)


# ----------------------------------------------------------------------------------------------- practice_judged
@needs_sandbox
def test_practice_judged_alone_never_lifts_anything(tmp_path):
    """No natural pool. SkillWeaver practice runs many judged-successful episodes of BOTH units on OTHER dev
    instances (the mail skill is tested there too): nothing goes above admitted_L1, the chat skill discovered in
    practice stays a held candidate without an L1 case, and practice cases are refused as L2 evidence."""
    builder = F.ScriptedBuilder(judge_success=True, proposals=[
        F._chat("practice ping", "C02"), F._mail("p1@p.example", "P1", "practice one."),
        F._chat("another ping", "C01"), F._mail("p2@p.example", "P2", "practice two.")])
    loop, ad, lib, val, cl, oc = make_loop(
        tmp_path, builder=builder, stream=["fab.mail_01"], pool=[],
        practice_instances=["fab.mail_02", "fab.mail_03", "fab.chat_02", "fab.chat_03"],
        budget=SWBudget(run_cap_usd=1.0, practice_episodes=8, synthetic=6, reattempts=0, pool_episodes=0),
        config=SWConfig(max_turns=8, test_probability=0.5, seed=3))
    loop.run()
    assert loop.practice.all() and len(loop.evlog.rows(PRACTICE)) >= 4
    assert not COUNTS_TOWARD_L2[PRACTICE]
    assert all(r["counts_toward_L2"] is False for r in loop.evlog.rows(PRACTICE))
    judged = [t for t in loop.practice.all() if t.meta["judge"]["success"]]
    assert {u.key.split("|")[0] for t in judged for u in discover([t], ad)} == \
        {"mail.messages.send", "chat.chat.postMessage"}
    recs = [r for r in lib.records() if r.status != "retired"]
    assert recs and all(r.status in ("candidate", "admitted_L1") for r in recs)
    assert all(not r.l2_instances_passed() for r in lib.records())
    mail = _skill(lib, "send_email")
    assert mail.status == "admitted_L1" and route(mail).route == "advise"
    chat = _skill(lib, "post_message")
    assert chat.status == "candidate" and chat.meta["sw_practice_only"] and PRACTICE_HOLD in chat.holds
    assert chat.regression_cases == []                       # its practice replay args are kept aside
    # practice traces never enter the natural store, and a practice case is refused as L2 evidence
    with pytest.raises(EvidenceClassError):
        loop.natural.add(judged[0])
    u = next(u for u in discover([judged[0]], ad))
    case = l2_case_from_unit(mail, judged[0], u.write_step, {"to": "x@y.example", "subject": "s", "text": "t"}, ad)
    with pytest.raises(EvidenceClassError):
        check_l2_cases([case], loop.natural, natural_instances=loop.natural_instances())
    # laddering again changes nothing
    loop.ladder_due()
    assert _skill(lib, "send_email").status == "admitted_L1" and _skill(lib, "post_message").status == "candidate"


@needs_sandbox
def test_practice_discovered_skill_needs_natural_instances(tmp_path):
    """Coverage from practice: the chat skill is discovered only in judged practice; it is admitted only after
    natural pool instances exist -- its L1 case is then bound (LLM-free) to a NATURAL instance, its L2 cases too."""
    builder = F.ScriptedBuilder(proposals=[F._chat("practice ping", "C02")])
    loop, ad, lib, val, cl, oc = make_loop(
        tmp_path, builder=builder, stream=["fab.mail_01"], pool=[],
        practice_instances=["fab.mail_02"],
        budget=SWBudget(run_cap_usd=1.0, synthetic=1, reattempts=0, pool_episodes=0),
        config=SWConfig(max_turns=8, test_probability=0.0))
    loop.run_stream_task("fab.mail_01")
    loop.step("fab.mail_01")
    chat = _skill(lib, "post_message")
    assert chat.status == "candidate" and chat.meta["sw_practice_only"]
    # natural evidence arrives: the harness gives the loop more pool tasks
    loop.pool = ["fab.chat_02", "fab.chat_03", "fab.chat_01"]
    loop.budget.pool_episodes = 3
    loop.clients.guard.begin_task("pool-extension")
    loop.episodes_task = 0
    assert set(loop.run_pool()) == {"fab.chat_01", "fab.chat_02", "fab.chat_03"}
    loop.ladder_due()
    chat = _skill(lib, "post_message")
    assert chat.status == "admitted_L2" and route(chat).route == "execute"
    assert not chat.meta["sw_practice_only"] and PRACTICE_HOLD not in chat.holds
    l1 = [c for c in chat.regression_cases if c.level == "L1"]
    assert len(l1) == 1 and l1[0].source.startswith("sw_port:natural:")
    for c in chat.regression_cases:
        tid = (c.source[len("trace:"):] if c.source.startswith("trace:") else
               c.source[len("sw_port:natural:"):]).rsplit("#", 1)[0]
        assert loop.natural.get(tid).meta["evidence_class"] == NATURAL


# ----------------------------------------------------------------------------------------------- re-attempts
@needs_sandbox
def test_reattempt_is_diagnostic_and_feeds_refine(tmp_path):
    builder = F.ScriptedBuilder(mail_code=F.MAIL_SKILL_BROKEN, repair_code=F.MAIL_SKILL)
    loop, ad, lib, val, cl, oc = make_loop(
        tmp_path, builder=builder, stream=["fab.mail_01"], pool=[],
        budget=SWBudget(run_cap_usd=1.0, synthetic=0, reattempts=1, pool_episodes=0),
        config=SWConfig(max_turns=8, repair=False, refine=True))
    loop.run_stream_task("fab.mail_01")
    out = loop.step("fab.mail_01")
    assert out["reattempts"] and out["reattempts"][0]["outcome"] is False and out["reattempts"][0]["skill_used"]
    rows = loop.evlog.rows(REATTEMPT)
    assert rows and all(r["counts_toward_L2"] is False for r in rows)
    assert loop.reattempt_store.all() and not any(t.meta["sw_kind"] == "reattempt" for t in loop.natural.all())
    # the failure fed SkillWeaver's refine prompt; the new version climbs the unchanged ladder
    assert out["refine"] and out["refine"][0]["new"] == "s-send-email-v2"
    v2 = lib.get("send_email", 2)
    assert v2.provenance.parent == "s-send-email-v1" and v2.provenance.transform == "sw_refine"
    assert v2.status == "admitted_L1" and lib.verify_provenance(v2) == []
    refine_call = next(c for c in cl.builder_log.all() if c["purpose"] == "skill_repair")
    assert "previous trials" in refine_call["messages"][1]["content"]
    assert "failure (protocol bit)" in refine_call["messages"][1]["content"]
    assert oc.asked == ["fab.mail_01", "fab.mail_01"]
    with pytest.raises(ValueError):
        loop.reattempt("fab.mail_02")                         # never on a non-stream task (no outcome there)


# ----------------------------------------------------------------------------------------------- guards
def test_reserved_tasks_are_refused_before_anything_is_opened(tmp_path):
    for kw in ({"pool": F.POOL + ["fab.heldout_01"]}, {"stream": ["fab.heldout_02"]},
               {"practice_instances": ["fab.heldout_01"]}, {"pool": ["fab.unknown_task"]}):
        with pytest.raises(ReservedTaskError):
            make_loop(tmp_path / str(len(F.ACCESS)), **kw)
    assert F.ACCESS["fab.heldout_01"] == 0 and F.ACCESS["fab.heldout_02"] == 0    # never made, never read
    with pytest.raises(ValueError):
        make_loop(tmp_path / "t", pool=F.POOL + ["fab.mail_09"])                 # the test partition is off limits
    loop, ad, *_ = make_loop(tmp_path / "ok")
    with pytest.raises(ReservedTaskError):
        loop._episode("fab.heldout_01")
    from swm2.skills.capture import Trace
    with pytest.raises(ReservedTaskError):
        loop.observe(Trace("x", "fake_ab", "fab.heldout_02", "", [], {}, "test"))
    assert ad.made["fab.heldout_01"] == 0 and ad.made["fab.heldout_02"] == 0
    assert F.ACCESS["fab.heldout_01"] == 0 and F.ACCESS["fab.heldout_02"] == 0
    with pytest.raises(ReservedTaskError):
        ad.make("fab.heldout_01")                                               # the adapter's own guard
    # one-shot iterables: the guard, the partition check and the pool all see the same refs
    kw = dict(adapter=ad, library=loop.library, validator=loop.validator, clients=loop.clients,
              root=tmp_path / "gen", learner_run="swp_gen", stream=iter(["fab.mail_01"]), is_dev=F.is_dev,
              test_partition=F.TEST_PARTITION)
    with pytest.raises(ValueError):
        SWLoop(pool=iter(F.POOL + ["fab.mail_09"]), **kw)
    kw["stream"] = iter(["fab.mail_01"])
    with pytest.raises(ReservedTaskError):
        SWLoop(pool=iter(["fab.mail_02", "fab.heldout_01"]), **kw)
    kw["stream"] = iter(["fab.mail_01"])
    assert SWLoop(pool=(r for r in F.POOL), **kw).pool == [r for r in F.POOL if r != "fab.mail_01"]


def test_no_grader_anywhere():
    """Static: no sw_port module (nor this test's fake) imports a grader, the AB evaluation, or reads task files."""
    banned_mods = ("rubric", "automationbench", "swm2.envs.ab", "grader")
    for p in sorted(SW_PORT.glob("*.py")) + [Path(F.__file__)]:
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            else:
                continue
            assert not any(b in n for n in names for b in banned_mods), (p.name, names)
        src = p.read_text()
        assert ".evaluate(" not in src and "domains/" not in src, p.name
    # the outcome provider refuses any non-stream instance
    oc = F.StreamOutcome(["fab.mail_01"])
    with pytest.raises(PermissionError):
        oc("fab.mail_02", F.FakeABWorld("fab.mail_02"), None)


# ----------------------------------------------------------------------------------------------- budgets
@needs_sandbox
def test_budget_knobs_and_run_cap(tmp_path):
    # hard dollar cap per run: the builder costs $0.001 per call; the run stops once $0.0025 are spent
    loop, *_rest, cl, _oc = make_loop(tmp_path / "cap", builder=F.ScriptedBuilder(cost_per_call=0.001),
                                      budget=SWBudget(run_cap_usd=0.0025))
    rep = loop.run()
    assert rep["stopped"] and "run cap" in rep["stopped"]
    assert cl.guard.calls["builder"] <= 3 and cl.guard.total() <= 0.0035
    assert any(c["status"] == "failed" and "BudgetExceeded" in c["error"] for c in cl.builder_log.all())
    with pytest.raises(BudgetExceeded):
        cl.builder.chat([{"role": "user", "content": "x"}], purpose="sw_judge", max_tokens=10)
    # builder tokens per task: one call exhausts it; the next task starts with a fresh budget
    loop, *_rest, cl, _oc = make_loop(tmp_path / "tok", budget=SWBudget(run_cap_usd=1.0, builder_tokens_per_task=1,
                                                                        synthetic=1, reattempts=0))
    loop.run_stream_task("fab.mail_01")
    out = loop.step("fab.mail_01")
    assert out["task_budget"] and "builder token budget" in out["task_budget"] and not loop.stopped
    n_builder = cl.guard.calls["builder"]
    assert n_builder == 1
    cl.guard.begin_task("fab.chat_01")
    assert cl.guard.task_tripped is None
    cl.guard.task_tokens = 5
    with pytest.raises(TaskBudgetExceeded):
        cl.guard.before("builder", F.ScriptedBuilder())
    cl.guard.before("executor", F.ScriptedExecutor())         # the executor is not limited by builder tokens
    # practice episodes per task: at most N executor episodes beyond the stream episode
    loop, *_rest = make_loop(tmp_path / "ep", budget=SWBudget(run_cap_usd=1.0, practice_episodes=1, pool_episodes=4,
                                                               synthetic=3, reattempts=1))
    rep = loop.run()
    assert all(s["episodes"] <= 1 for s in rep["steps"])
    assert rep["episodes"] <= len(F.STREAM) * 2


def test_peak_hour_refusal_is_for_live_clients_only():
    from swm.llm import LLMClient
    live = object.__new__(LLMClient)                    # never constructed with a key, never called
    live.run_id, live.alias = "swp_test_never_used", "ds-pro"

    def _no_paid_call(*a, **k):
        raise AssertionError("no paid call in tests")
    live.chat = _no_paid_call
    peak = dt.datetime(2026, 12, 9, 7, 30, tzinfo=dt.timezone.utc)          # a Wednesday, 07:30 UTC
    off = dt.datetime(2026, 12, 12, 7, 30, tzinfo=dt.timezone.utc)          # a Saturday
    g = RunGuard(SWBudget(run_cap_usd=1.0), now=lambda: peak)
    g.before("builder", F.ScriptedBuilder())                                # fakes: never refused
    with pytest.raises(BudgetExceeded):
        g.before("builder", live)
    assert g.tripped and "peak" in g.tripped
    g2 = RunGuard(SWBudget(run_cap_usd=1.0), now=lambda: off)
    g2.before("builder", live)                                              # off-peak: allowed by the guard
    assert "swp_test_never_used" in g2.live_run_ids


# ----------------------------------------------------------------------------------------------- SW synthesizer
@needs_sandbox
def test_skillweaver_synthesizer_flag_retry_loop_and_gate(tmp_path):
    loop, ad, lib, val, cl, oc = make_loop(
        tmp_path, builder=F.ScriptedBuilder(bad_first=True), stream=["fab.mail_01"],
        budget=SWBudget(run_cap_usd=1.0, synthetic=0, reattempts=0),
        config=SWConfig(synthesizer="skillweaver", max_turns=8))
    loop.run_stream_task("fab.mail_01")
    loop.step("fab.mail_01")
    ev = next(e for e in loop.events if e["kind"] == "sw_synthesize")
    assert [a[1] for a in ev["attempts"]] == ["violations", "ok"]
    assert any("Import" in v for v in ev["attempts"][0][2])
    calls = [c for c in cl.builder_log.all() if c["purpose"] == "skill_synthesize"]
    assert len(calls) == 2 and "During attempt 1 of completion, your code violated some checks" in \
        calls[1]["messages"][-1]["content"]
    prompt = calls[0]["messages"][1]["content"]
    assert "Playwright" not in prompt and "page.goto" not in prompt and "**Selectors**" not in prompt
    assert "usage log" in prompt and "SKILL DIALECT" in prompt and '"code": "def ...' in prompt
    assert calls[0]["messages"][0]["content"] == P.UPDATE_SYSTEM
    rec = _skill(lib, "send_email")
    assert rec.meta["synthesizer"] == "skillweaver" and rec.gate["passed"] and not rec.gate["rejections"]
    assert [(p["name"], p["annotation"]) for p in rec.signature["params"]] == [("to", "str"), ("subject", "str"),
                                                                             ("text", "str")]
    assert rec.signature["typed_from"] == "annotations" and not rec.signature["untyped"]
    assert rec.status == "admitted_L2" and route(rec).route == "execute" and lib.verify_provenance(rec) == []


@needs_sandbox
def test_skillweaver_synthesizer_fails_instead_of_merging_violating_code(tmp_path):
    ad = F.FakeABAdapter()
    cl = make_clients(F.ScriptedBuilder(mail_code=F.MAIL_SKILL_BAD), F.ScriptedExecutor(), tmp_path,
                      learner_run="swp_bad")
    env, task = ad.make("fab.mail_01")
    ep, _ = run_task(F.ScriptedExecutor(), env, task, [], env_name=ad.name, max_turns=6)
    from swm2.skills.capture import from_episode
    tr = from_episode(ep, env_name=ad.name, feedback={"success": True}, trace_id="swp_bad:t")
    unit = discover([tr], ad)[0]
    res, tried = sw_synthesize(cl.builder, cl.builder_log, unit, tr, ad, learner_run="swp_bad", attempts=2)
    assert res.status == "failed" and res.record is None and len(tried) == 2
    assert all(a.status == "violations" for a in tried) and "violations after 2 attempt(s)" in res.error


def test_vendor_prompts_are_verbatim_and_edits_apply():
    from swm2.skills.sw_port import _vendor_prompts as V
    for kind, edits in P.EDITS.items():
        assert edits                                              # declared, and applied without PromptEditError
    assert P.procedural_base() and P.propose_skill(procedural_knowledge="", semantic_knowledge="", endpoints="x")
    if not SW_UPSTREAM.is_dir():
        pytest.skip("SkillWeaver checkout absent")
    t = SW_UPSTREAM / "skillweaver" / "templates"
    assert V.SW_KB_PROCEDURAL_UPDATE_BASE == (t / "kb_procedural_update_base.md").read_text()
    assert V.SW_KB_PROCEDURAL_UPDATE_SINGLE == (t / "kb_procedural_update_single.md").read_text()
    assert V.SW_KB_PROCEDURAL_UPDATE_MULTIPLE == (t / "kb_procedural_update_multiple.md").read_text()
    assert V.SW_PROPOSE_SKILL == (t / "propose_skill.md").read_text()
    assert V.SW_GENERATE_PRACTICE_ARGS == (t / "generate_practice_args.md").read_text()


# ----------------------------------------------------------------------------------------------- CUAWright ports
@needs_sandbox
def test_regression_replay_after_update_marks_drift_suspect(tmp_path):
    loop, ad, lib, val, cl, oc = make_loop(tmp_path, budget=SWBudget(run_cap_usd=1.0, synthetic=0, reattempts=0))
    loop.run()
    mail, chat = _skill(lib, "send_email"), _skill(lib, "post_message")
    assert mail.status == chat.status == "admitted_L2"
    F.FakeABWorld.drift = True                         # the mail API changes under the library
    rep = replay_after_update(lib, val, [chat.record_id], scope="dependents")
    assert mail.record_id not in rep.checked and _skill(lib, "send_email").status == "admitted_L2"
    rep = replay_after_update(lib, val, [chat.record_id], scope="all")
    assert mail.record_id in rep.suspect and chat.record_id in rep.checked and chat.record_id not in rep.suspect
    assert lib.get("send_email", mail.version).status == "suspect"


@needs_sandbox
def test_fill_proposer_fills_or_declines(tmp_path):
    loop, ad, lib, val, cl, oc = make_loop(tmp_path, stream=["fab.mail_01"], pool=[],
                                           budget=SWBudget(run_cap_usd=1.0, synthetic=0, reattempts=0))
    loop.run_stream_task("fab.mail_01")
    loop.synthesize_new()
    loop.ladder_due()
    rec = _skill(lib, "send_email")
    prop = FillArgProposer(cl.builder, cl.builder_log, learner_run="swp_test")
    args, prov, src = prop.propose(rec, "fab.mail_04", ad.instruction("fab.mail_04"))
    assert args == {"to": "ed@e.example", "subject": "Invoice", "text": "Your invoice is attached."}
    assert src.startswith("proposer:sw_fill:") and all("task text" in v for v in prov.values())
    with pytest.raises(ValueError, match="won't guess"):
        prop.propose(rec, "fab.misc_01", ad.instruction("fab.misc_01"))
    purposes = [c["purpose"] for c in cl.builder_log.all()]
    assert purposes.count("sw_gap") == 2 and purposes.count("sw_fill") == 2


def test_input_gate_methods(tmp_path):
    ad = F.FakeABAdapter()
    env, task = ad.make("fab.mail_02")
    ep, _ = run_task(F.ScriptedExecutor(), env, task, [], env_name=ad.name, max_turns=6)
    from swm2.skills.capture import from_episode
    tr = from_episode(ep, env_name=ad.name, trace_id="g:1")
    tr.meta["final"] = ep.final
    assert material_gate(tr, ad).method == "self_verify" and material_gate(tr, ad).admit
    tr.meta["final"] = "I was unable to send the email."
    assert not material_gate(tr, ad).admit
    tr.outcome = {"success": False}
    g = material_gate(tr, ad)
    assert g.method == "outcome" and not g.admit
    tr2 = tag(from_episode(ep, env_name=ad.name, trace_id="g:2"), PRACTICE, judge={"success": True})
    assert material_gate(tr2, ad).method == "judge" and material_gate(tr2, ad).admit


def test_evidence_log_is_hash_chained(tmp_path):
    log = SWEvidenceLog(tmp_path / "ev.jsonl")
    log.record(NATURAL, "pool_episode", instance="fab.mail_02")
    log.record(PRACTICE, "practice_test", instance="fab.mail_03", ok=True)
    assert log.verify() == [] and [r["counts_toward_L2"] for r in log.rows()] == [True, False]
    lines = (tmp_path / "ev.jsonl").read_text().splitlines()
    row = json.loads(lines[1])
    row["evidence_class"] = NATURAL                              # relabel practice as natural: detected
    (tmp_path / "ev.jsonl").write_text(lines[0] + "\n" + json.dumps(row) + "\n")
    assert log.verify()
    with pytest.raises(EvidenceClassError):
        log.record("synthetic", "x")
    st = ClassedStore(NATURAL)
    from swm2.skills.capture import Trace
    with pytest.raises(EvidenceClassError):
        st.add(Trace("u", "fake_ab", "fab.mail_02", "", [], {}, "test"))      # untagged


@needs_sandbox
def test_lift_l2_hook_blocked_lift_stores_nothing_then_lifts(tmp_path):
    """The skills team's hooks for the port: ``admission.lift_l2`` (replaces the former ``lift._ReadmitView``
    workaround) and the public ``SkillsKit.bind_args``."""
    from swm2.skills.admission import lift_l2
    from swm2.skills.record import StatusError
    from swm2.skills.sw_port.evidence import check_l2_cases
    from swm2.skills.sw_port.lift import admit_inputs
    loop, ad, lib, val, cl, oc = make_loop(tmp_path, stream=["fab.mail_01"],
                                           budget=SWBudget(run_cap_usd=1.0, synthetic=0, reattempts=0))
    loop.run_stream_task("fab.mail_01")
    loop.synthesize_new()
    loop.ladder_due()
    rec = _skill(lib, "send_email")
    assert rec.status == "admitted_L1"
    with pytest.raises(StatusError):
        lib.set_status(rec, "admitted_L1", "direct re-admission is still illegal in the library")
    res = lift_l2(lib, rec, val, list(rec.regression_cases))                 # nothing new: nothing runs
    assert res.lift == "no new L2 case" and res.l1 == [] and res.l2 == []
    # new natural instances arrive (pool episodes)
    assert loop.run_pool()
    kit = loop.kit()
    l2 = check_l2_cases(kit.l2_cases(rec), loop.natural, natural_instances=loop.natural_instances())
    assert len({c.instance_ref for c in l2}) >= L2_MIN_INSTANCES
    # bind_args is the public form of the private binding the port used
    src = kit.unit(kit.unit_of.get(rec.name) or rec.meta.get("unit"))
    l1_args = next(c.args for c in rec.regression_cases if c.level == "L1")
    for u in kit.same_key(src.key):
        assert kit.bind_args(rec, l1_args, src.request, u.request) == kit._bind_args_prov(rec, l1_args, src.request,
                                                                                          u.request)
    assert any(kit.bind_args(rec, l1_args, src.request, u.request) for u in kit.same_key(src.key)
               if u.unit_id != src.unit_id)
    # blocked: the mail API drifts, the L1 case fails again -> the admitted record is stored unchanged
    traces, varying = admit_inputs(kit, rec)
    head = lib.get(rec.name, rec.version).to_payload()
    F.FakeABWorld.drift = True
    res = lift_l2(lib, rec, val, l2, traces=traces, varying_values=varying)
    assert res.lift.startswith("blocked: ") and res.status == "admitted_L1", res.summary()
    assert any(c.verdict != "pass" for c in res.l1) and res.l2 == []
    assert lib.get(rec.name, rec.version).to_payload() == head and rec.to_payload() == head
    # the same lift without drift: every check re-run, promotion through set_status with L2_MIN_INSTANCES
    F.FakeABWorld.drift = False
    res = lift_l2(lib, rec, val, l2, traces=traces, varying_values=varying)
    assert res.lift == "re-validated" and res.status == "admitted_L2", res.summary()
    assert all(c.verdict == "pass" for c in res.l1) and len({c.instance_ref for c in res.l2}) >= L2_MIN_INSTANCES
    stored = lib.get(rec.name, rec.version)
    assert stored.status == rec.status == "admitted_L2" and stored.to_payload() == rec.to_payload()
    assert stored.meta.get("contract") and len(stored.l2_instances_passed()) >= L2_MIN_INSTANCES
    with pytest.raises(StatusError):
        lift_l2(lib, rec, val, l2)                                           # only an admitted_L1 record is lifted


def test_programs_in_output_reads_skillweaver_python_code():
    from swm2.skills.library import programs_in_output
    code = "def f(x):\n    return x\n"
    assert programs_in_output(json.dumps({"step_by_step_reasoning": "r", "python_code": code})) == [code]
    assert programs_in_output(json.dumps({"code": code, "notes": {"python_code": code}})) == [code, code]
    assert programs_in_output(json.dumps({"python_code": 3})) == []


# ----------------------------------------------------------------------------------------------- round 3 fix
# The 10:00 practice pilot ended on its 4th task: a native-synthesis record named by the JSON ``name`` field
# ("..._from_sheet") whose code defined another function made ``parse_function(code, rec.name)`` raise inside the
# admission ladder. Fixed in three places; each is tested here.
def test_record_name_follows_the_code():
    from swm2.skills.synthesis import _record_name
    assert _record_name({"name": "post_message_from_sheet", "code": "def post_message(a):\n    return a\n"}) == \
        "post_message"
    assert _record_name({"name": "post_message", "code": "x = 1\n"}) == "post_message"     # no def: JSON name kept
    assert _record_name({"name": "post_message", "code": "def Bad(a):\n    return a\n"}) == "post_message"


@needs_sandbox
def test_name_mismatch_is_a_gate_rejection_not_an_exception(tmp_path):
    import dataclasses
    loop, ad, lib, val, cl, oc = make_loop(tmp_path, stream=["fab.chat_01"],
                                           budget=SWBudget(run_cap_usd=1.0, synthetic=0, reattempts=0))
    tr = loop.run_stream_task("fab.chat_01")
    loop.synthesize_new()
    rec = _skill(lib, "post_message")
    bad = dataclasses.replace(rec, code=rec.code.replace("def post_message(", "def post_msg(", 1))
    assert bad.code != rec.code
    rep = val.gate(bad, traces=[tr])
    assert not rep.passed
    assert any(c.name == "dialect" and not c.ok and "expected" in c.detail for c in rep.checks)


@needs_sandbox
def test_ladder_error_on_one_record_does_not_end_the_loop(tmp_path, monkeypatch):
    import swm2.skills.sw_port.practice as PR
    loop, ad, lib, val, cl, oc = make_loop(tmp_path, stream=["fab.chat_01"],
                                           budget=SWBudget(run_cap_usd=1.0, synthetic=0, reattempts=0))
    loop.run_stream_task("fab.chat_01")
    loop.synthesize_new()

    def boom(*a, **k):
        raise RuntimeError("synthetic ladder failure")
    monkeypatch.setattr(PR, "ladder", boom)
    res = loop.ladder_due()
    assert res and all(not r["ok"] and r["error"].startswith("ladder error: RuntimeError") for r in res)
    assert any(e["kind"] == "ladder_error" for e in loop.events)
