"""Automatic skill acquisition (swm2.skills.auto, ``SWMConfig.skills_auto``) end to end, with fake models only:
the toy shop and the in-process fake AutomationBench world (sw_fake_ab.py). MECHANICS, never evidence of learning.

Each test fails when its mechanism is removed (the control inside the test, or the named assertion):

* the post-task learner never calls a skill tool (variant "swm3"; a learner that raises; a learner out of turns)
  -> skills are still synthesised, validated and admitted by the pipeline job; without ``skills_auto``: none;
* a kill at every step boundary of the job, then a restart -> exactly once (one paid synthesis call, one record
  version, the same admitted set as an uninterrupted run);
* a skill admitted after task k is offered and used at task k+1, and the executor's own action count drops
  against the same stream without skills;
* a skill whose effect is not confirmed at use is quarantined, the executor finishes by hand, and the skill is not
  offered again;
* admitted skills survive a process restart and are bound again without any ``bind`` call;
* a failing candidate gets exactly one repair call with the validator's message, then is parked with a reason code;
* the per-task and per-run spending bounds hold; pending candidates (one instance short) cost nothing;
* the acceptance script passes on a system produced by the pipeline and fails on one without genuine admission.

    PYTHONPATH=src python -m pytest tests/swm2/skills/test_swm3_auto.py -q -p no:cacheprovider
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auto_helpers as H  # noqa: E402
import sw_fake_ab as F  # noqa: E402
from swm3_backends import needs_executor  # noqa: E402

from swm2.core import SWMv2  # noqa: E402
from swm2.core.fakes import ScriptedL2  # noqa: E402
from swm2.envs.toy import ToyShopDev  # noqa: E402
from swm2.skills import auto as A  # noqa: E402
from swm2.skills.metrics import INVOCATION_KEYS, curve, episode_metrics, flat, render  # noqa: E402
from swm2.skills.sandbox_exec import backend_family, select_backend  # noqa: E402

TRACK = H.TRACK
WORKER = Path(__file__).resolve().parent / "auto_worker.py"
ACCEPT = TRACK / "experiments" / "swm3" / "accept_skills.py"
pytestmark = needs_executor


@pytest.fixture(autouse=True)
def _instances():
    added = H.install_instances()
    F.FakeABWorld.drift = False
    yield
    H.remove_instances(added)


def _stream(root: Path, n: int = 6, **kw):
    dev = H.FakeABDev(H.MAIL_REFS[:n], silent_corruption=kw.pop("silent_corruption", ()))
    swm = H.ab_system(root, dev, **kw)
    recs = swm.run_stream(dev, dev.task_refs(), stream="fab")
    return swm, dev, recs


@pytest.fixture(scope="module")
def ab_run(tmp_path_factory):
    added = H.install_instances()
    root = tmp_path_factory.mktemp("auto_ab") / "sys"
    swm, dev, recs = _stream(root, 7)
    yield {"swm": swm, "dev": dev, "recs": recs, "root": root}
    swm.close()
    H.remove_instances(added)


# ------------------------------------------------------------------------------- 1. independent of the learner LLM
def test_pipeline_admits_without_any_learner_skill_tool_call(ab_run):
    swm, root, recs = ab_run["swm"], ab_run["root"], ab_run["recs"]
    # the L2 learner (variant "swm3", ScriptedL2) never called a skill tool
    tools = [x["tool"] for r in recs for x in (json.loads(Path(r["trace_path"]).read_text()).get("l2") or {})
             .get("log", []) if x.get("kind") == "tool"]
    assert not [t for t in tools if t.startswith("skill_")], tools
    assert all(r["l2"]["engine"] for r in recs)                           # the learner did run after every task
    assert swm.config.l2_variant == "swm3"
    # ... and the job discovered, synthesised (ONE call), validated and admitted
    st = swm.skills.auto.status()
    assert st["synthesized"] == 1 and st["synth_calls"] == 1 and st["jobs"] == {"done": 7, "pending": 0}
    assert all(st["rungs"][r]["pass"] == 1 and st["rungs"][r]["fail"] == 0 for r in A.RUNGS)
    rec = swm.skills.library.get("send_email")
    assert rec.status in ("admitted_L2", "trusted") and rec.route_default == "execute"
    assert not swm.skills.library.status_errors(rec)                      # history, anchor, provenance, evidence
    assert rec.provenance.kind == "llm" and rec.provenance.llm_call_ids == [H.synth_calls(root)[0]["call_id"]]
    # the ladder was the ordinary one: S, L1 on the source, the contract rung, L2 on real other instances
    lv = {(e.level, e.verdict) for e in rec.evidence}
    assert {("S", "pass"), ("L1", "pass"), ("C", "pass"), ("L2", "pass")} <= lv
    assert len(rec.l2_instances_passed()) >= 2
    assert rec.contract.get("post") and not __import__("swm2.skills.skill_contract", fromlist=["x"]) \
        .executable_errors(rec.contract, writes=True)
    kinds = [e["kind"] for e in H.events(root)]
    assert "auto_job" in kinds and "auto_admitted" in kinds


def test_candidate_one_instance_short_is_pending_then_admitted_L1_then_lifted(ab_run):
    ev = [e for e in H.events(ab_run["root"]) if e["kind"] == "auto_job"]
    # after 1 task: one real instance -> pending, nothing synthesised, nothing paid
    assert not ev[0]["synthesized"] and ev[0]["library"]["candidate"] == 0 and ev[0]["cost_usd"] == 0
    # after 2 tasks (source + 1 other instance): synthesised; L2 needs 2 OTHER instances -> admitted_L1, not L2
    assert len(ev[1]["synthesized"]) == 1 and [a["status"] for a in ev[1]["admitted"]] == ["admitted_L1"]
    assert ev[1]["library"]["admitted_L1"] == 1 and ev[1]["library"]["executable"] == 0
    # after 3 tasks: the new instance is offered as an L2 case (no LLM call) -> admitted_L2, executable
    assert ev[2]["lifted"] and ev[2]["lifted"][0]["status"] == "admitted_L2" and not ev[2]["synthesized"]
    assert ev[2]["library"]["admitted_L2"] == 1 and ev[2]["library"]["executable"] == 1
    assert len(H.synth_calls(ab_run["root"])) == 1


def test_control_without_skills_auto_nothing_is_learned(tmp_path):
    swm, _dev, recs = _stream(tmp_path / "sys", 5, auto=False)
    assert swm.skills.name == "null" and not swm.skills.bound          # nobody bound it, nothing asked for it
    assert not H.synth_calls(tmp_path / "sys") and all("skills_auto" not in r for r in recs)
    assert all(r["skills"]["skill_actions"] == 0 for r in recs)


@pytest.mark.parametrize("mode", ["raising", "out_of_turns", "default_variant"])
def test_learner_failing_or_silent_does_not_stop_acquisition(tmp_path, mode):
    kw = {"raising": dict(learner=H.RaisingLearner()), "out_of_turns": dict(l2_max_turns=0),
          "default_variant": dict()}[mode]
    dev = H.FakeABDev(H.MAIL_REFS[:4])
    swm = H.ab_system(tmp_path / "sys", dev, **kw)
    if mode == "default_variant":
        import dataclasses
        swm.config = dataclasses.replace(swm.config, l2_variant="default")
        swm.set_llms(executor_llm=F.ScriptedExecutor(), learner_llm=ScriptedL2())
    recs = swm.run_stream(dev, dev.task_refs(), stream="fab")
    if mode == "raising":
        assert swm.learner_llm.llm.calls >= 4 and all(r["l2"]["stopped"] == "error" for r in recs)
    rec = swm.skills.library.get("send_email")
    assert rec is not None and rec.status == "admitted_L2", swm.skills.auto.status()
    assert recs[-1]["skills"]["skill_actions"] > 0


# ------------------------------------------------------------------------------- 2. kill / restart: exactly once
def _worker(root: Path, *extra: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(TRACK / "src")}
    env.pop("SWM_SKILLS_AUTO_KILL_AT", None)
    return subprocess.run([sys.executable, str(WORKER), str(root), *extra], capture_output=True, text=True, env=env,
                          timeout=600)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    root = tmp_path_factory.mktemp("auto_ref") / "sys"
    p = _worker(root, "--n", "5")
    assert p.returncode == 0, p.stderr[-2000:]
    return {"root": root, "out": json.loads(p.stdout.strip().splitlines()[-1])}


@pytest.mark.parametrize("point,after", [("synth_started", 1), ("synth_called", 1), ("proposed", 1),
                                         ("validated", 1), ("candidate_settled", 1), ("job_done", 1),
                                         ("candidates_listed", 2), ("job_done", 2)])
def test_kill_mid_job_then_restart_is_exactly_once(tmp_path, reference, point, after):
    root = tmp_path / "sys"
    p = _worker(root, "--n", "5", "--kill-at", point, "--after", str(after))
    assert p.returncode == -signal.SIGKILL, (p.returncode, p.stderr[-800:])     # it really died inside the job
    ck = json.loads((root / "ckpt" / "state.json").read_text())
    assert ck["n_episodes"] == after                                             # the killed task is not checkpointed
    p = _worker(root, "--n", "5")
    assert p.returncode == 0, p.stderr[-2000:]
    out, ref = json.loads(p.stdout.strip().splitlines()[-1]), reference["out"]
    assert out["n_episodes"] == 5
    # the same library as an uninterrupted run: one version per skill, same code and contract, same admitted set
    assert [r[:3] for r in out["records"]] == [r[:3] for r in ref["records"]]
    assert out["admitted"] == ref["admitted"] and len(out["records"]) == 1
    # exactly one PAID synthesis call in the append-only log: a call made before the kill is reused, not repeated
    calls = H.synth_calls(root)
    assert len(calls) == len(H.synth_calls(reference["root"])) == 1
    st = out["auto"]
    assert st["jobs"] == {"done": 5, "pending": 0} and st["synthesized"] == 1
    assert st["synth_calls"] + st["reused_calls"] == 1
    if point in ("synth_called", "proposed", "validated", "candidate_settled", "job_done") and after == 1:
        assert st["reused_calls"] == 1 and st["synth_calls"] == 0                # the logged answer was used
    # the record still verifies (lifecycle history, anchor, evidence that resolves) after the interrupted run
    again = SWMv2.load(root, executor_llm=F.ScriptedExecutor())
    from swm2.skills.component import bind_system
    bind_system(again, H.FakeABDev(H.MAIL_REFS[:5]), run_id="", llm=F.ScriptedBuilder(cost_per_call=0.0))
    rec = again.skills.library.get("send_email")
    assert rec.status in ("admitted_L2", "trusted") and not again.skills.library.status_errors(rec)
    again.close()


def test_a_done_job_is_never_run_twice(ab_run):
    auto = ab_run["swm"].skills.auto
    before = (len(H.synth_calls(ab_run["root"])), json.dumps(auto.state, sort_keys=True, default=str))
    assert auto.enqueue("ep0003") == "ep0003" and auto.drain() == []        # known, done: a no-op
    assert before == (len(H.synth_calls(ab_run["root"])), json.dumps(auto.state, sort_keys=True, default=str))


# ------------------------------------------------------------------------------- 3. offered and used at k+1
def test_skill_admitted_after_task_k_is_offered_and_used_at_k_plus_1(ab_run, tmp_path):
    recs = ab_run["recs"]
    jobs = [e for e in H.events(ab_run["root"]) if e["kind"] == "auto_job"]
    k = next(i for i, e in enumerate(jobs) if e["library"]["executable"] >= 1)       # 0-based index of task k
    assert k == 2
    nxt = json.loads(Path(recs[k + 1]["trace_path"]).read_text())
    # offered at task start (the plugin's own brief) and as a tool with a description generated from the contract
    cap = [e for e in H.events(ab_run["root"]) if e["kind"] == "capture"][k + 1]
    assert [o["skill"] for o in cap["offered"]] == ["send_email"]
    assert not [e for e in H.events(ab_run["root"]) if e["kind"] == "capture"][k]["offered"]
    # used: the environment actions of task k+1 were executed inside the skill, with its postconditions checked
    m = nxt["skills"]
    assert m["skill_actions"] == 2 and m["own_actions"] == 0 and m["skills_used"] == ["send_email"]
    assert m["invocations"]["attempted"] == 1 and m["invocations"]["succeeded"] == 1
    assert [t["source"] for t in nxt["transitions"]] == ["skill:send_email", "skill:send_email"]
    use = next(u for e in H.events(ab_run["root"]) if e["kind"] == "settle" for u in e["settled"])
    assert use["use"]["skill"] == "send_email" and use["use"]["ok"] is True
    # the measured own-action count drops: before admission, and against the same stream WITHOUT skills
    own = [r["skills"]["own_actions"] for r in recs]
    assert all(x >= 1 for x in own[: k + 1]) and all(x == 0 for x in own[k + 1:])
    _swm0, _dev0, recs0 = _stream(tmp_path / "noskills", 7, skills=None, auto=False)
    own0 = [r["skills"]["own_actions"] for r in recs0]
    assert own0[: k + 1] == own[: k + 1] and all(a < b for a, b in zip(own[k + 1:], own0[k + 1:]))
    assert all(r["skills"]["skill_actions"] == 0 for r in recs0)
    assert all(r["feedback"]["success"] for r in recs + recs0)                        # same outcome, less own work


def test_brief_and_tool_description_come_from_the_contract_and_are_bounded(ab_run):
    swm = ab_run["swm"]
    task = ab_run["dev"].make(H.MAIL_REFS[9])[1]
    plug = swm.skills.plugin(task)
    brief = plug.brief(task)
    assert brief.startswith("Verified procedures available as tools") and "skill__send_email(to, subject, text)" in brief
    assert "prefer them over doing the same steps by hand" in brief and len(brief) <= 200 * 4
    tool = next(t for t in plug.tools(task) if t.name == "skill__send_email")
    d = tool.description
    for part in ("Arguments: to (string, required), subject (string, required), text (string, required)",
                 "Applies when:", "Checked after the run", "Returns JSON", "Evidence: status"):
        assert part in d, (part, d)
    assert "mail.messages.send" in d or "POST mail.example.com/v1/messages" in d          # what it does (contract)
    # bounded: many admitted skills -> at most 5 named, at most 200 tokens
    from swm2.skills.describe import brief_lines
    rec = swm.skills.library.get("send_email")
    text, shown = brief_lines([rec] * 12, task.instruction, max_skills=5, max_tokens=200)
    assert len(shown) <= 5 and len(text) <= 800
    # a task that names nothing the skill does, in an environment that lacks its operation: not offered
    from swm2.skills.describe import match_score
    assert match_score(rec, task.instruction, None) > 1.0
    assert match_score(rec, "Count the contacts in the address book", None) == 0.0
    # the composition tool is behind its flag
    assert "skill_plan" not in [t.name for t in plug.tools(task)]
    plug.planner = True
    assert "skill_plan" in [t.name for t in plug.tools(task)]


def test_precondition_refusal_is_structured_and_actionable(ab_run):
    from swm2.runtime.loop import RunContext
    swm, dev = ab_run["swm"], ab_run["dev"]
    env, task = dev.make(H.MAIL_REFS[10])
    plug = swm.skills.plugin(task)
    plug.tools(task)
    ctx = RunContext(env, task, [plug], env_name=dev.name)
    r = plug.invoke(ctx, "send_email", {"to": "not-an-address", "subject": "x", "text": "y"})
    assert not r.ok and "DECISION:" in r.observation and "Nothing was written" in r.observation
    d = json.loads(r.observation.split("DECISION: ", 1)[1])
    assert d["code"] == "PRECONDITION_FALSE" and d["executed"] is False and d["next"]
    assert not [t for t in ctx.transitions if dev.adapter.is_write(t.action, t.args)]     # nothing was written
    m = episode_metrics({"transitions": [], "tool_calls": [{"name": "skill__send_email"}], "events": ctx.events})
    assert m["invocations"]["refused_precondition"] == 1 and m["invocations"]["succeeded"] == 0
    r = plug.invoke(ctx, "send_email", {"to": 5})
    assert json.loads(r.observation.split("DECISION: ", 1)[1])["code"] == "ARGUMENT_TYPE"
    swm.skills._plugin = None


# ------------------------------------------------------------------------------- 4. postcondition fails live
def test_unconfirmed_effect_quarantines_and_the_executor_continues_by_hand(tmp_path):
    bad, after = H.MAIL_REFS[4], H.MAIL_REFS[5]
    swm, dev, recs = _stream(tmp_path / "sys", 6, silent_corruption=(bad,), executor=H.ByHandAfterFailure())
    lib = swm.skills.library
    assert recs[3]["skills"]["invocations"]["succeeded"] == 1                    # in service before the bad task
    m = recs[4]["skills"]
    assert m["invocations"]["attempted"] == 1 and m["invocations"]["postcondition_failed"] == 1
    assert m["invocations"]["succeeded"] == 0
    tr = json.loads(Path(recs[4]["trace_path"]).read_text())
    src = [t["source"] for t in tr["transitions"]]
    assert src[:2] == ["skill:send_email", "skill:send_email"] and "llm" in src[2:]     # then by hand
    assert m["own_actions"] >= 1
    # quarantined with a machine-readable reason; the acquisition job does NOT put it back (its own check failed)
    rec = lib.get("send_email")
    assert rec.status == "suspect" and (rec.meta.get("quarantine") or {}).get("code") == "POSTCONDITION_FAILED"
    assert not [e for e in H.events(tmp_path / "sys") if e["kind"] == "auto_retest"]
    # not offered at the next task: the executor does that one by hand too
    assert recs[5]["skills"]["skill_actions"] == 0 and recs[5]["skills"]["invocations"]["attempted"] == 0
    assert recs[5]["skills"]["own_actions"] >= 1 and recs[5]["feedback"]["success"]
    cap = [e for e in H.events(tmp_path / "sys") if e["kind"] == "capture"]
    assert cap[4]["offered"] and not cap[5]["offered"]
    assert after in [e["instance"] for e in cap]


def test_quarantine_for_a_failed_episode_only_is_retested_with_a_bound(tmp_path):
    """SWM3 decision 3 (thick-skills round). A use whose own checks were TRUE in an episode that scored 0 (the toy
    executor's wrong decisions) is INCONCLUSIVE: no quarantine, no promotion. The consecutive-failure safeguard is
    kept: ``maintain.MAX_INCONCLUSIVE_STREAK`` such uses in a row quarantine the version (USE_FAILED), and the job
    retests it on its regression cases, at most 3 times in a row."""
    from swm2.skills.maintain import MAX_INCONCLUSIVE_STREAK
    dev = ToyShopDev(n_tasks=20, seed=0, orders_per_task=(2, 2), p_pending=0.0)
    swm = H.toy_system(tmp_path / "sys")
    swm.run_stream(dev, dev.task_refs(), stream="t")
    ev = H.events(tmp_path / "sys")
    settles = [e for e in ev if e["kind"] == "settle"]
    first_bad = next(e for e in settles if e["episode_ok"] is False)
    assert first_bad["settled"] and all(u["use"]["ok"] and u["status_after"] in ("admitted_L2", "trusted")
                                        for u in first_bad["settled"])               # not quarantined by the episode
    rec = swm.skills.library.get("do_escalate")
    l3 = [e.verdict for e in rec.evidence if e.level == "L3"]
    assert "inconclusive" in l3 and rec.uses_ok == l3.count("pass")                  # and not counted as a use
    # the safeguard: only a run of MAX_INCONCLUSIVE_STREAK inconclusive uses ends in a quarantine ...
    runs, n = [], 0
    for v in l3:
        n = n + 1 if v != "pass" else 0
        if v == "fail":
            runs.append(n)
            n = 0
    assert runs and all(r == MAX_INCONCLUSIVE_STREAK for r in runs)
    # ... which the job answers with its bounded retest on the regression cases
    rt = [e for e in ev if e["kind"] == "auto_retest"]
    assert len(rt) == len(runs) and all(e["status"] in ("admitted_L2", "trusted", "suspect") for e in rt)
    assert max(e["retest"] for e in rt) <= swm.skills.auto.max_retests
    assert any(e["status"] in ("admitted_L2", "trusted") for e in rt)                # back in service after its cases pass
    settled = [u for e in ev if e["kind"] == "settle" for u in e["settled"]]
    assert any(u["status_after"] == "suspect" and u["use"]["ok"] for u in settled)
    swm.close()


# ------------------------------------------------------------------------------- 5. restart: re-bound automatically
def test_admitted_skills_survive_restart_and_rebind_without_a_bind_call(ab_run, tmp_path):
    import shutil
    root = tmp_path / "copy"
    shutil.copytree(ab_run["root"], root, symlinks=True)
    d0 = ab_run["swm"].skills.digest()
    dev = H.FakeABDev(H.MAIL_REFS[:9])
    again = H.ab_system(root, dev, load=True)
    assert again.resumed and not again.skills.bound                       # nothing bound yet, and nobody calls bind
    n_calls = len(H.synth_calls(root))
    rec = again.step(dev, H.MAIL_REFS[7])
    assert again.skills.bound and again.skills.digest() == d0
    assert again.skills.run_id == ab_run["swm"].skills.run_id             # the run id of the checkpoint
    assert rec["skills"]["skill_actions"] == 2 and rec["skills"]["own_actions"] == 0
    assert rec["skills"]["invocations"]["succeeded"] == 1
    assert len(H.synth_calls(root)) == n_calls                            # nothing was synthesised again
    assert again.skills.auto.status()["jobs"]["done"] == 8
    # a frozen system (no learner, skills_auto off in the config) binds too, because the checkpoint was bound
    root2 = tmp_path / "copy2"
    shutil.copytree(ab_run["root"], root2, symlinks=True)
    frozen = H.ab_system(root2, dev, load=True, auto=False, l2=False)
    frozen.learner_llm = None
    frozen.skills_llm = None
    rec = frozen.step(dev, H.MAIL_REFS[8], learn=False)
    assert frozen.skills.bound and frozen.skills.auto is None and rec["skills"]["skill_actions"] == 2
    assert "skills_auto" not in rec
    again.close()
    frozen.close()


def test_backend_is_recorded_and_both_families_work(ab_run):
    """nsbox in the VM, the interpreter on macOS (``interp``; ``interp-proc`` below): the record names the backend
    its cases passed under, and its uses ran under the same family."""
    rec = ab_run["swm"].skills.library.get("send_email")
    active = select_backend()
    assert rec.meta["validated_backend"] == active
    uses = [e for e in rec.evidence if e.level == "L3"]
    assert uses and all(backend_family(e.detail.get("backend")) == backend_family(active) for e in uses)
    if sys.platform.startswith("linux"):
        assert active == "nsbox", "inside the VM skills must run under nsbox (scripts/vm/run.sh)"


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="the confined interpreter child is the macOS backend")
def test_interp_proc_backend_end_to_end(tmp_path):
    from swm2.skills import sandbox_exec as SX
    if not SX.backend_status("interp-proc")[0]:
        pytest.skip("interp-proc cannot run here: " + SX.backend_status("interp-proc")[1])
    SX.set_backend("interp-proc")
    try:
        swm, _dev, recs = _stream(tmp_path / "sys", 5)
        rec = swm.skills.library.get("send_email")
        assert rec.status == "admitted_L2" and rec.meta["validated_backend"] == "interp-proc"
        assert recs[-1]["skills"]["invocations"]["succeeded"] == 1 and recs[-1]["skills"]["own_actions"] == 0
        swm.close()
    finally:
        SX.set_backend(None)


# ------------------------------------------------------------------------------- 6. repair once, then parked
def test_failing_candidate_gets_one_repair_with_the_validator_message(tmp_path):
    builder = F.ScriptedBuilder(cost_per_call=0.0, mail_code=F.MAIL_SKILL_BROKEN, repair_code=F.MAIL_SKILL)
    swm, _dev, _recs = _stream(tmp_path / "sys", 5, builder=builder)
    calls = H.synth_calls(tmp_path / "sys")
    assert [c["purpose"] for c in calls] == ["skill_synthesize", "skill_repair"]
    prompt = calls[1]["messages"][-1]["content"]
    assert "Validator (L1_FAILED at rung L1)" in prompt and "run failed" in prompt       # the concrete failure
    st = swm.skills.auto.status()
    assert st["repair_calls"] == 1 and st["by_stage"] in ({"admitted": 1}, {"admitted_L1": 1})
    assert swm.skills.library.get("send_email").version == 2
    assert swm.skills.library.get("send_email").status in ("admitted_L1", "admitted_L2", "trusted")
    swm.close()


def test_candidate_that_stays_broken_is_parked_with_a_reason_code(tmp_path):
    builder = F.ScriptedBuilder(cost_per_call=0.0, mail_code=F.MAIL_SKILL_BROKEN, repair_code=F.MAIL_SKILL_BROKEN)
    swm, _dev, recs = _stream(tmp_path / "sys", 3, builder=builder)
    st = swm.skills.auto.status()
    assert st["by_stage"] == {"parked": 1} and st["parked_by_code"] == {"L1_FAILED": 1}
    p = st["parked"][0]
    assert p["code"] in A.REASON_CODES and p["rung"] == "L1" and "run failed" in p["message"]
    assert "after one repair" in p["message"]
    assert st["rungs"]["static_gate"]["pass"] == 1 and st["rungs"]["L1"]["fail"] == 1
    # one synthesis + ONE repair while the evidence does not double; never admitted; never offered
    assert [c["purpose"] for c in H.synth_calls(tmp_path / "sys")] == ["skill_synthesize", "skill_repair"]
    assert not swm.skills.library.admitted() and all(r["skills"]["skill_actions"] == 0 for r in recs)
    assert [e["code"] for e in H.events(tmp_path / "sys") if e["kind"] == "auto_parked"] == ["L1_FAILED"]
    swm.close()


def test_static_gate_rejection_is_classified(tmp_path):
    builder = F.ScriptedBuilder(cost_per_call=0.0, mail_code=F.MAIL_SKILL_BAD, repair_code=F.MAIL_SKILL_BAD)
    swm, _dev, _recs = _stream(tmp_path / "sys", 4, builder=builder)
    st = swm.skills.auto.status()
    assert st["parked_by_code"] == {"STATIC_GATE": 1} and st["rungs"]["static_gate"]["fail"] == 1
    assert not swm.skills.library.admitted()
    swm.close()


# ------------------------------------------------------------------------------- 7. spending bounds
def test_run_budget_and_per_task_bound(tmp_path):
    # budget 0: candidates are listed and deferred, nothing is called
    swm, _dev, _recs = _stream(tmp_path / "zero", 4, skills_auto_budget_usd=0.0)
    assert not H.synth_calls(tmp_path / "zero") and swm.skills.auto.status()["by_stage"] == {"ready": 1}
    jobs = [e for e in H.events(tmp_path / "zero") if e["kind"] == "auto_job"]
    assert jobs[-1]["deferred"] and "budget" in jobs[-1]["deferred"][0]["why"]
    swm.close()
    # a paid builder: the spend is booked, and the cap stops further calls
    builder = F.ScriptedBuilder(cost_per_call=0.30, mail_code=F.MAIL_SKILL_BROKEN, repair_code=F.MAIL_SKILL_BROKEN)
    swm, _dev, _recs = _stream(tmp_path / "cap", 3, builder=builder, skills_auto_budget_usd=0.25)
    st = swm.skills.auto.status()
    assert len(H.synth_calls(tmp_path / "cap")) == 1 and st["spent_usd"] == pytest.approx(0.30)
    assert st["parked"][0]["code"] == "L1_FAILED" and "no repair" in st["parked"][0]["message"]
    swm.close()


def test_two_ready_candidates_one_synthesis_per_task(tmp_path):
    refs = [H.MAIL_REFS[0], "fab.chat_01", H.MAIL_REFS[1], "fab.chat_02", H.MAIL_REFS[2], "fab.chat_03"]
    dev = H.FakeABDev(refs)
    swm = H.ab_system(tmp_path / "sys", dev)
    swm.run_stream(dev, refs, stream="fab")
    jobs = [e for e in H.events(tmp_path / "sys") if e["kind"] == "auto_job"]
    assert max(len(j["synthesized"]) for j in jobs) == 1 == swm.config.skills_auto_max_synth_per_task
    assert sorted(r.name for r in swm.skills.library.admitted()) == ["post_message", "send_email"]
    swm.close()


# ------------------------------------------------------------------------------- 8. measurement
def test_metrics_in_every_trace_and_the_curve(ab_run):
    recs = ab_run["recs"]
    for r in recs:
        tr = json.loads(Path(r["trace_path"]).read_text())
        m = tr["skills"]
        assert m == r["skills"] and set(m["invocations"]) == set(INVOCATION_KEYS)
        assert m["own_actions"] + m["skill_actions"] + m["probe_actions"] == len(tr["transitions"])
        assert m["turns"] >= 1 and m["prompt_tokens"] > 0
    rows = [{**flat(r["skills"]), "score": r["feedback"]["score"], "usage": r["usage_delta"]} for r in recs]
    cv = curve(rows, block=3)
    assert [c["n"] for c in cv] == [3, 3, 1]
    assert cv[0]["skill_share"] == 0.0 and cv[1]["skill_share"] == 1.0 and cv[1]["own_actions"] == 0
    assert cv[0]["own_actions"] > cv[1]["own_actions"] and cv[1]["skill_actions"] > cv[0]["skill_actions"]
    assert cv[1]["succeeded"] == 3 and cv[1]["tasks_using_skills"] == 3
    text = render(rows, block=3, events=H.events(ab_run["root"]), every=1)
    assert "OWN vs SKILL-RUN" in text and "SKILL LIBRARY SIZE BY STATE" in text and "admitted_L2" in text
    p = subprocess.run([sys.executable, "-m", "swm2.skills.metrics", "--rows", "/dev/stdin", "--block", "3"],
                       input="\n".join(json.dumps(r) for r in rows), capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(TRACK / "src")})
    assert p.returncode == 0 and "cost_per_task" in p.stdout


# ------------------------------------------------------------------------------- 9. the acceptance script
def _accept(root: Path) -> tuple[int, dict]:
    p = subprocess.run([sys.executable, str(ACCEPT), "--root", str(root), "--allow-fake"],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(TRACK / "src")},
                       timeout=600)
    try:
        rep = json.loads(p.stdout[p.stdout.index("{"):])
    except ValueError:
        rep = {"stdout": p.stdout[-1500:], "stderr": p.stderr[-1500:]}
    return p.returncode, rep


def test_accept_skills_passes_on_the_pipeline_system_and_fails_without_genuine_admission(ab_run, tmp_path):
    import shutil
    rc, rep = _accept(ab_run["root"])
    assert rc == 0, rep
    # (a) a system that ran the same stream without the pipeline: nothing admitted
    swm, _dev, _recs = _stream(tmp_path / "none", 5, auto=False)
    swm.close()
    assert _accept(tmp_path / "none")[0] == 1
    # (b) a system whose candidate never passed its validation: synthesised, parked, nothing admitted
    builder = F.ScriptedBuilder(cost_per_call=0.0, mail_code=F.MAIL_SKILL_BROKEN, repair_code=F.MAIL_SKILL_BROKEN)
    swm, _dev, _recs = _stream(tmp_path / "parked", 5, builder=builder)
    swm.close()
    assert _accept(tmp_path / "parked")[0] == 1
    # (c) the pipeline's system stopped before any live use: admitted, but never executed in a later task
    swm, _dev, _recs = _stream(tmp_path / "unused", 3)
    assert swm.skills.library.get("send_email").status == "admitted_L2"
    swm.close()
    assert _accept(tmp_path / "unused")[0] == 1
    # (d) the status written into the stored entry by hand (not through set_status), with the contract of a
    #     genuinely admitted skill copied in: not genuine
    import copy
    from swm2.knowledge import Repository
    from swm2.skills.library import SkillLibrary
    from swm2.skills.llmlog import LLMCallLog
    lib = SkillLibrary(Repository.open(tmp_path / "parked" / "knowledge"),
                       LLMCallLog(tmp_path / "parked" / "skills" / "llm_calls.jsonl"), allow_fake=True)
    cand = max(lib.records(), key=lambda r: r.version)
    assert cand.status == "candidate"
    forged = copy.deepcopy(cand)
    forged.status, forged.route_default = "admitted_L2", "execute"
    forged.contract = copy.deepcopy(ab_run["swm"].skills.library.get("send_email").contract)
    with lib.repo.transaction("hand edit", author="someone") as tx:
        tx.put(lib._entry(forged))
    rc, rep = _accept(tmp_path / "parked")
    assert rc == 1 and rep.get("by_stored_status", {}).get("admitted_L2") == 1, rep


def test_parked_candidate_is_reopened_once_its_real_instances_double(tmp_path):
    """Parked after one synthesis + one repair (2 instances); with 4 instances the unit is re-opened: one more
    synthesis from ANOTHER source unit and its own single repair -- here the builder has learned to write it."""
    builder = F.ScriptedBuilder(cost_per_call=0.0, mail_code=F.MAIL_SKILL_BROKEN, repair_code=F.MAIL_SKILL_BROKEN)
    dev = H.FakeABDev(H.MAIL_REFS[:8])
    swm = H.ab_system(tmp_path / "sys", dev, builder=builder)
    swm.run_stream(dev, dev.task_refs()[:3], stream="fab")
    st = swm.skills.auto.status()
    assert st["by_stage"] == {"parked": 1} and len(H.synth_calls(tmp_path / "sys")) == 2
    first_source = swm.skills.auto.state["candidates"]["mail.messages.send|subject,text,to"]["source_unit"]
    builder.mail_code = F.MAIL_SKILL                                   # the model's next answer is a working skill
    swm.run_stream(dev, dev.task_refs(), stream="fab")
    cd = swm.skills.auto.state["candidates"]["mail.messages.send|subject,text,to"]
    assert cd["reopens"] == 1 and cd["source_unit"] != first_source and cd["parked_history"][0]["code"] == "L1_FAILED"
    reopened = [e for e in H.events(tmp_path / "sys") if e["kind"] == "auto_reopened"]
    assert len(reopened) == 1 and reopened[0]["n_instances"] == 4
    assert [c["purpose"] for c in H.synth_calls(tmp_path / "sys")] == ["skill_synthesize", "skill_repair",
                                                                         "skill_synthesize"]
    rec = swm.skills.library.get("send_email")
    assert rec.version == 3 and rec.status in ("admitted_L2", "trusted")
    swm.close()


def test_new_instance_that_fails_L2_of_an_admitted_L1_skill_gets_the_one_repair(tmp_path):
    """A skill that only works for the two instances it saw (it hard-requires a short subject): admitted_L1 after 2
    tasks; the third real instance is a failing L2 case; its message goes to the single repair, which generalises."""
    narrow = F.MAIL_SKILL.replace('require("@" in to, "the recipient must be an email address")',
                                  'require(len(subject) <= 7, "only short subjects")')
    H.remove_instances({r: "" for r in H.MAIL_REFS})
    added = {H.MAIL_REFS[0]: F._mail("a@a.example", "Renewal", "Text one here."),
             H.MAIL_REFS[1]: F._mail("b@b.example", "Upgrade", "Text two here."),
             H.MAIL_REFS[2]: F._mail("c@c.example", "A much longer subject line", "Text three here."),
             H.MAIL_REFS[3]: F._mail("d@d.example", "Another long subject line", "Text four here."),
             H.MAIL_REFS[4]: F._mail("e@e.example", "Yet another long subject", "Text five here.")}
    F.INSTANCES.update(added)
    builder = F.ScriptedBuilder(cost_per_call=0.0, mail_code=narrow, repair_code=F.MAIL_SKILL)
    dev = H.FakeABDev(H.MAIL_REFS[:5])
    swm = H.ab_system(tmp_path / "sys", dev, builder=builder)
    recs = swm.run_stream(dev, dev.task_refs(), stream="fab")
    jobs = [e for e in H.events(tmp_path / "sys") if e["kind"] == "auto_job"]
    assert [a["status"] for a in jobs[1]["admitted"]] == ["admitted_L1"]
    assert jobs[2]["lifted"] and jobs[2]["lifted"][0]["status"] == "admitted_L1"       # the lift did not pass
    calls = H.synth_calls(tmp_path / "sys")
    assert [c["purpose"] for c in calls] == ["skill_synthesize", "skill_repair"]
    assert "Validator (L2_FAILED at rung L2)" in calls[1]["messages"][-1]["content"]
    rec = swm.skills.library.get("send_email")
    assert rec.version == 2 and rec.status in ("admitted_L2", "trusted"), swm.skills.auto.status()
    assert recs[-1]["skills"]["skill_actions"] == 2
    swm.close()


def test_admitted_but_advise_only_skill_gets_the_repair_that_makes_it_executable(tmp_path):
    """A skill whose only check compares the read-back with a constant passes every case, but is routed ``advise``
    (never executed). The job spends the candidate's single repair on exactly that; the repaired version replaces
    it only by being admitted at L2 itself."""
    weak = F.MAIL_SKILL.replace(
        'check(back.get("to") == to and back.get("subject") == subject and back.get("text") == text,',
        'check(back.get("status") != "draft",')
    builder = F.ScriptedBuilder(cost_per_call=0.0, mail_code=weak, repair_code=F.MAIL_SKILL)
    swm, _dev, recs = _stream(tmp_path / "sys", 6, builder=builder)
    calls = H.synth_calls(tmp_path / "sys")
    assert [c["purpose"] for c in calls] == ["skill_synthesize", "skill_repair"]
    assert "Validator (ADVISE_ONLY at rung rules)" in calls[1]["messages"][-1]["content"]
    lib = swm.skills.library
    v1, v2 = lib.get("send_email", 1), lib.get("send_email", 2)
    assert v1.post_kind == "request-equivalence" and v2.post_kind == "readback"
    assert v2.status in ("admitted_L2", "trusted") and v2.route_default == "execute"
    assert {(e.level, e.verdict) for e in v2.evidence} >= {("S", "pass"), ("L1", "pass"), ("C", "pass"), ("L2", "pass")}
    assert recs[-1]["skills"]["skill_actions"] == 2 and recs[-1]["skills"]["invocations"]["succeeded"] == 1
    # without the repair (repair_attempts=0) the skill stays advice and is never executed
    swm2 = H.ab_system(tmp_path / "ctl", H.FakeABDev(H.MAIL_REFS[:6]),
                       builder=F.ScriptedBuilder(cost_per_call=0.0, mail_code=weak, repair_code=F.MAIL_SKILL))
    from swm2.skills.component import bind_system
    bind_system(swm2, H.FakeABDev(H.MAIL_REFS[:6]), auto_options={"repair_attempts": 0})
    dev2 = swm2.skills.dev
    recs2 = swm2.run_stream(dev2, dev2.task_refs(), stream="fab")
    assert swm2.skills.library.get("send_email").route_default == "advise"
    assert all(r["skills"]["skill_actions"] == 0 for r in recs2)
    swm.close()
    swm2.close()


def test_optional_parameter_the_write_does_not_send_is_left_at_its_default(tmp_path):
    """The writer adds an optional parameter and gives it a replay value that no other instance's request can
    supply: without the default rule the skill never gets an L2 case (it stays admitted_L1 for ever)."""
    extra = F.MAIL_SKILL.replace("def send_email(to: str, subject: str, text: str) -> dict:",
                                 "def send_email(to: str, subject: str, text: str, sender: str | None = None) -> dict:")

    class Builder(F.ScriptedBuilder):
        def _answer(self, purpose, prompt, messages):
            out = json.loads(super()._answer(purpose, prompt, messages))
            if purpose == "skill_synthesize":
                out["replay_args"]["sender"] = "ops-desk"
            return json.dumps(out)
    swm, _dev, recs = _stream(tmp_path / "sys", 5, builder=Builder(cost_per_call=0.0, mail_code=extra))
    rec = swm.skills.library.get("send_email")
    assert rec.meta.get("replay_args_defaulted") == ["sender"] and rec.status in ("admitted_L2", "trusted")
    assert "sender" not in rec.regression_cases[0].args and not rec.meta.get("l2_unbound")
    assert recs[-1]["skills"]["skill_actions"] == 2
    swm.close()
