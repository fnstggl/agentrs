"""RF (directive 2026-12-03 section 13): the adaptive budget review under ``RuntimeConfig.progress_rule="consequence"``
distinguishes novel read-only observations, confirmed effects, observed consequences and pending consequences."""
from cam_live.contracts import (ActionResult, ActionSpec, Cost, Level, Limits, Modality, Observation, Provenance,
                                ResultStatus, SimClock, TaskSpec)
from cam_live.diagnostics.world import AllowAllPolicy
from cam_live.runtime.budget import ADAPTIVE_KEY, CONSEQUENCE, AdaptiveSettings, Budget
from cam_live.runtime.loop import EXHAUSTED, RUNNING, LiveRuntime, RuntimeConfig
from test_ar_adaptive_budget import ADAPTIVE, NoVerifier, PageAgent, PageEnv, events, page_task


def _make(tmp_path, script, rule):
    clock = SimClock()
    task = page_task(ADAPTIVE)
    rt = LiveRuntime(PageAgent(clock, script), PageEnv(clock), AllowAllPolicy(), NoVerifier(), task,
                     str(tmp_path / "run"), clock, RuntimeConfig(fsync=False, settle_after_finish_s=0.0,
                                                                 progress_rule=rule))
    return rt


def test_new_read_only_content_no_longer_extends_the_budget_indefinitely(tmp_path):
    novelty = _make(tmp_path / "a", lambda i: i, "novelty")               # every page is new
    novelty.run(max_iterations=60)
    assert novelty.status == RUNNING and not events(novelty, "budget_review_stalled")
    rt = _make(tmp_path / "b", lambda i: i, "consequence")
    rt.run(max_iterations=60)
    assert rt.status == EXHAUSTED and "stalled" in (rt.counters.get("stop_reason", "") or "stalled")
    reviews = [e["data"]["evidence"] for e in events(rt, "budget_extended", "budget_review", "budget_review_stalled")]
    assert reviews[0]["progress"] and reviews[0]["progress_kind"] == "information"     # information counts once
    assert all(not r["progress"] for r in reviews[1:]) and all(r["rule"] == "consequence" for r in reviews)
    assert rt.counters["decisions"] < novelty.counters["decisions"]


def _act(i):
    return ActionSpec(action_id=f"a{i}", operation="doc.read" if i % 2 else "post.write", modality=Modality.API,
                      level=Level.INTERVENTION, arguments={"i": i})


def _res(i, text):
    return ActionResult(action_id=f"a{i}", status=ResultStatus.OK, started=0.0, ended=1.0, verified=True,
                        observations=[Observation(obs_id=f"o{i}", ts=1.0, kind="tool_result", text=text,
                                                  provenance=Provenance(source="x"))])


def test_consequences_count_as_progress_and_pending_ones_defer_a_stall_a_bounded_number_of_times():
    st = AdaptiveSettings(enabled=True, review_every_decisions=4, max_information_reviews=1, max_awaiting_reviews=2)
    b = Budget(TaskSpec(objective_id="o", objective="x", limits=Limits(max_decisions=100)), st)
    b.rule = CONSEQUENCE
    for i in range(4):                                     # reads with new content: information, once
        b.note(_act(2 * i + 1), _res(2 * i + 1, f"text {i}"), "execute", False, "external_read")
    ev = b.assess(0.0)
    assert ev["progress"] and ev["progress_kind"] == "information" and ev["new_read_results"] == 4
    for i in range(4, 8):
        b.note(_act(2 * i + 1), _res(2 * i + 1, f"text {i}"), "execute", False, "external_read")
    ev = b.assess(0.0, pending_consequences=3)
    assert not ev["progress"] and ev["awaiting"]           # nothing new counts, consequences are still open
    ev = b.assess(0.0, pending_consequences=3)
    assert ev["awaiting"]
    ev = b.assess(0.0, pending_consequences=3)
    assert not ev["awaiting"] and not ev["progress"]       # an endless wait is not progress
    b.note_consequence(2)                                  # people responded to a message CAM posted
    ev = b.assess(0.0)
    assert ev["progress"] and ev["progress_kind"] == "consequence" and ev["consequences"] == 2
    b.s["verified_at_review"] = 0.0                       # (the loop records the reading of every review)
    ev = b.assess(1.0)
    assert ev["progress_kind"] == "verified"
    b.s["verified_at_review"] = 1.0
    b.note(_act(100), _res(100, "posted"), "execute", True, "external_write")
    assert b.assess(1.0)["progress_kind"] == "effect"


def test_consequences_carried_from_an_earlier_run_do_not_defer_this_runs_stall(tmp_path):
    from cam_live.contracts import OutcomeQuery
    rt = _make(tmp_path, lambda i: i, "consequence")
    rt.step()
    t0 = float(rt.started_at)
    carried = OutcomeQuery(query_id="q_old", metric="discord.invite_joins.AbC12", kind="count", horizon_s=86400.0,
                           issued_at=t0 - 3600.0, categories=["verifiable"])
    own = OutcomeQuery(query_id="q_new", metric="discord.invite_joins.XyZ34", kind="count", horizon_s=86400.0,
                       issued_at=t0 + 1.0, categories=["verifiable"])
    goal = OutcomeQuery(query_id="q_goal", metric="membership.confirmed", kind="count", horizon_s=60.0,
                        issued_at=t0 + 1.0, goal_relevant=True)
    rt.pending.add(carried, origin="environment")
    assert rt._open_consequences() == 0                      # an earlier run's invite: measured, but no deferral
    rt.pending.add(goal, origin="environment")
    assert rt._open_consequences() == 0                      # the objective's own readings never defer a stall
    rt.pending.add(own, origin="environment")
    assert rt._open_consequences() == 1
    rt.close()
