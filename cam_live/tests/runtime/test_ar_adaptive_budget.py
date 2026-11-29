"""AR (directive 2026-11-29e): adaptive, progress-aware soft budgets in the runtime loop.

A scripted learner reads pages of a deterministic environment: a new page returns a new result, the same page the
same result. Covered: extension while results are new; probation and then a stop at a checkpoint when the run
repeats itself; the stop before the signed authorization window ends; a task with fixed limits behaves as before;
the task schema; the learner never sees the adaptive block and cannot raise a hard bound."""
import os

from cam_live.contracts import (ActionResult, ActionSpec, Cost, Level, Limits, Modality, Observation, Provenance,
                                ResultStatus, RunFiles, SimClock, TaskSpec, ToolDescriptor, new_id)
from cam_live.diagnostics.world import AllowAllPolicy
from cam_live.runtime.budget import ADAPTIVE_KEY, AdaptiveSettings, Budget, result_fingerprint
from cam_live.runtime.logs import RunReader
from cam_live.runtime.loop import EXHAUSTED, RUNNING, LiveRuntime, RuntimeConfig
from cam_live.runtime.tasks import (learner_view, load_task, load_task_text, parse_task,
                                    validate_task)
from rt_lab_agent import LabAgent

TASKS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "tasks"))
ADAPTIVE = {"enabled": True, "review_every_decisions": 6, "extend_fraction": 0.5, "min_new_share": 0.25,
            "max_repeat_share": 0.5, "probation_reviews": 1, "external_actions_per_hour": 20,
            "stop_before_window_end_s": 600}


class PageEnv:
    """Deterministic environment: ``doc.read`` of page p returns 'page p' (60 s per read)."""

    def __init__(self, clock):
        self.clock = clock

    def observe(self):
        return []

    def discover_tools(self):
        return [ToolDescriptor("doc.read", Modality.API, "Read a page.",
                               {"type": "object", "properties": {"page": {"type": "integer"}}, "required": ["page"]},
                               Level.INTERVENTION, "doc.read", "external_read", Cost(seconds=60.0))]

    def validate_action(self, action):
        return []

    def execute(self, action, authorization):
        now = self.clock.now()
        self.clock.advance(60.0)
        p = action.arguments["page"]
        obs = Observation(obs_id=new_id("obs"), ts=self.clock.now(), kind="tool_result", text=f"page {p}: text of {p}",
                          provenance=Provenance(source="pages"), parent_action_id=action.action_id)
        return ActionResult(action_id=action.action_id, status=ResultStatus.OK, started=now, ended=self.clock.now(),
                            observations=[obs], cost=Cost(seconds=60.0), verified=True)

    def poll_events(self, cursor):
        return [], cursor

    def get_capabilities(self):
        return {"live": False, "provenance": "diagnostic"}

    def get_resource_state(self):
        return {}

    def get_pending_outcomes(self):
        return []

    def get_observable_metrics(self):
        return []

    def measure(self, queries):
        return []


class PageAgent(LabAgent):
    """Proposes exactly one action: the page ``script(i)`` for its i-th proposal."""

    def __init__(self, clock, script):
        super().__init__(clock)
        self.script, self.i, self.seen_text = script, 0, []

    def propose(self, tools, k):
        self._count("propose")
        p = self.script(self.i)
        self.i += 1
        return [ActionSpec(action_id=new_id("act"), operation="doc.read", modality=Modality.API,
                           level=Level.INTERVENTION, arguments={"page": p}, est_cost=Cost(seconds=60.0))]

    def ingest(self, observations):
        super().ingest(observations)
        self.seen_text += [o.text for o in observations]


class NoVerifier:
    def verify(self, task):
        raise AssertionError("not called: the task has no success criteria")


class WindowPolicy(AllowAllPolicy):
    """AllowAll plus the authorization window the real service reports in limits_state()."""

    def __init__(self, oid, end):
        super().__init__()
        self.oid, self.end = oid, end

    def limits_state(self):
        return {"tasks": {self.oid: {"window": [0.0, self.end]}}}


def page_task(adaptive=None, max_decisions=12, duration_s=30 * 86400.0):
    res = {ADAPTIVE_KEY: dict(adaptive)} if adaptive else {}
    return TaskSpec(objective_id="obj_pages", objective="Read pages.", resources=res, interfaces=[Modality.API],
                    limits=Limits(duration_s=duration_s, max_decisions=max_decisions), mode="diagnostic",
                    stop_conditions=["decisions_exhausted", "duration_exhausted"])


def make(tmp_path, script, *, adaptive=None, policy=None, clock=None, **task_kw):
    clock = clock or SimClock()
    task = page_task(adaptive, **task_kw)
    agent = PageAgent(clock, script)
    rt = LiveRuntime(agent, PageEnv(clock), policy or AllowAllPolicy(), NoVerifier(), task, str(tmp_path / "run"),
                     clock, RuntimeConfig(fsync=False, settle_after_finish_s=0.0))
    return rt, agent, clock


def events(rt, *types):
    return RunReader(rt.run_dir).records(RunFiles.EVENTS, types=list(types))


def test_budgets_extend_while_results_are_new(tmp_path):
    rt, agent, _ = make(tmp_path, lambda i: i, adaptive=ADAPTIVE)          # every page is new
    rt.run(max_iterations=60)
    assert rt.status == RUNNING and rt.counters["decisions"] > 12          # past the initial decision budget
    ext = events(rt, "budget_extended")
    assert ext
    first = ext[0]["data"]
    assert first["trigger"] == "limit:max_decisions"
    assert first["extensions"][0]["limit"] == "max_decisions" and first["extensions"][0]["to"] == 18.0
    assert first["evidence"]["progress"] and first["evidence"]["new_results"] == 6
    assert not events(rt, "budget_review_stalled")
    st = RunReader(rt.run_dir).state()
    assert st["limits"]["max_decisions"]["soft"] and st["limits"]["max_decisions"]["initial"] == 12.0
    assert st["adaptive_budget"]["n_extensions"] == len(ext)


def test_a_persistent_stall_stops_at_a_checkpoint_after_one_probation(tmp_path):
    rt, agent, _ = make(tmp_path, lambda i: i if i < 3 else 0, adaptive=ADAPTIVE)    # then the same page forever
    status = rt.run(max_iterations=200)
    assert status == EXHAUSTED and rt.status_reason.startswith("stalled: ")
    stalled = [e["data"] for e in events(rt, "budget_review_stalled")]
    assert [s["action"] for s in stalled] == ["probation", "stop"]
    assert stalled[0]["extensions"] and stalled[0]["extensions"][0]["limit"] == "max_decisions"   # once, on probation
    assert stalled[1]["evidence"]["repeats"] == 6 and stalled[1]["evidence"]["new_results"] == 0
    assert rt.counters["decisions"] == 18                                   # 12 initial + one probation block of 6
    fin = events(rt, "objective_finished")[-1]["data"]
    assert fin["status"] == EXHAUSTED and fin["reason"].startswith("stalled: ") and fin["checkpoint"]
    ckpt = RunReader(rt.run_dir).state()["committed"]["ckpt"]
    assert ckpt and os.path.exists(os.path.join(ckpt["path"], "agent.json"))
    # the learner received the facts of its resource use (no advice), with exact quantities
    texts = [t for t in agent.seen_text if t.startswith("resource review")]
    assert len(texts) == 2 and "6 repeated an earlier action" in texts[-1]
    obs = [e for e in events(rt, "observation") if e["data"]["via"] == "budget_review"]
    q = {x["name"]: x["value"] for x in obs[-1]["data"]["observation"]["quantities"]}
    assert q["runtime.review.repeats"] == 6.0 and q["runtime.review.new_results"] == 0.0


def test_progress_after_probation_resets_the_stall_count(tmp_path):
    # pages: 0..5 new, then 6 x page 0 (stall, probation), then new pages again (progress)
    rt, _, _ = make(tmp_path, lambda i: i if i < 6 or i >= 12 else 0, adaptive=ADAPTIVE, max_decisions=1000)
    rt.run(max_iterations=80)
    assert rt.status == RUNNING
    kinds = [e["type"] for e in events(rt, "budget_review", "budget_review_stalled", "budget_extended")]
    assert kinds[:3] == ["budget_review", "budget_review_stalled", "budget_review"]
    assert rt._budget.s["stalled"] == 0


def test_the_objective_stops_at_a_checkpoint_before_the_authorization_window_ends(tmp_path):
    end = SimClock().now() + 3600.0                                          # 60 reads of 60 s fit in the window
    rt, _, clock = make(tmp_path, lambda i: i, adaptive=ADAPTIVE, max_decisions=100000,
                        policy=WindowPolicy("obj_pages", end))
    status = rt.run(max_iterations=400)
    assert status == EXHAUSTED and "authorization window" in rt.status_reason
    assert clock.now() <= end - 600.0 + 60.0                                 # at most one read past the stop time
    fin = events(rt, "objective_finished")[-1]["data"]
    assert fin["checkpoint"] and events(rt, "budget_window_end")


def test_a_task_with_fixed_limits_behaves_as_before(tmp_path):
    rt, agent, _ = make(tmp_path, lambda i: i)                              # no adaptive block
    status = rt.run(max_iterations=200)
    assert status == EXHAUSTED and rt.status_reason == "limit max_decisions exhausted"
    assert rt.counters["decisions"] == 12
    assert not events(rt, "budget_extended", "budget_review", "budget_review_stalled", "budget_window_end")
    st = RunReader(rt.run_dir).state()
    assert st["adaptive_budget"] is None and "soft" not in st["limits"]["max_decisions"]
    assert not [t for t in agent.seen_text if t.startswith("resource review")]


def test_the_learner_cannot_extend_a_hard_bound_or_see_the_adaptive_rules(tmp_path):
    t = page_task(ADAPTIVE)
    t.limits.money = 1.0
    view = learner_view(t)
    assert ADAPTIVE_KEY not in view.resources                               # the rules are not the learner's
    b = Budget(t, AdaptiveSettings.from_task(t))
    assert "money" not in b.s["limits"]                                     # money is never a soft budget
    b.extend("max_decisions", 12.0, "progress", 12, 0.0)
    rt, _, _ = make(tmp_path, lambda i: i, adaptive=ADAPTIVE)
    rt.task.limits.money = 1.0
    rt.start()
    rt._budget.extend("max_decisions", 12.0, "progress", 12, 0.0)
    lim = rt._limit_state()
    assert lim["money"]["limit"] == 1.0 and "soft" not in lim["money"]
    rt.counters["money"] = 1.0
    assert rt._exhausted() == "money" and rt._adaptive_review("money") == "money"   # hard: no review extends it


def test_result_fingerprint_ignores_volatile_parts():
    def res(text):
        return ActionResult(action_id="a", status=ResultStatus.OK, observations=[Observation(
            obs_id="o", ts=0.0, kind="tool_result", text=text)])
    assert result_fingerprint(res("listed 3 files at 2026-11-29T20:01:02Z id 9f8e7d6c5b4a")) == \
        result_fingerprint(res("listed 3 files at 2026-11-30T01:00:00Z id 0a1b2c3d4e5f"))
    assert result_fingerprint(res("listed 3 files")) != result_fingerprint(res("listed 4 files"))


# ---- task schema ------------------------------------------------------------------------------------------------
def _raw(**adaptive):
    with open(os.path.join(TASKS, "discord_100_planning.yaml")) as f:
        raw = load_task_text(f.read())
    raw["limits"]["adaptive"] = adaptive
    return raw


def test_the_planning_task_is_adaptive_with_its_initial_budgets():
    t = load_task(os.path.join(TASKS, "discord_100_planning.yaml"))
    s = AdaptiveSettings.from_task(t)
    assert s is not None and s.external_actions_per_hour == 20.0
    assert (t.limits.compute_s, t.limits.max_decisions, t.limits.max_external_actions, t.limits.duration_s,
            t.limits.money) == (7200.0, 120, 60, 21600.0, 1.0)


def test_adaptive_limits_need_the_hourly_rate_and_a_closed_schema():
    assert any("external_actions_per_hour" in p for p in validate_task(_raw(enabled=True)))
    assert any("unknown key" in p for p in validate_task(_raw(enabled=True, external_actions_per_hour=20,
                                                              unlimited=True)))
    assert not validate_task(_raw(enabled=True, external_actions_per_hour=20))
    assert not validate_task(_raw(enabled=False))                          # disabled: fixed limits, as before
    t = parse_task(_raw(enabled=False))
    assert AdaptiveSettings.from_task(t) is None
    assert validate_task(_raw(enabled=True, external_actions_per_hour=0))      # a zero rate is no rate


def test_the_budget_state_survives_a_restart(tmp_path):
    rt, _, _ = make(tmp_path, lambda i: i if i < 3 else 0, adaptive=ADAPTIVE)
    rt.run(max_iterations=14)                                               # past the first (probation) review
    assert [e["data"]["action"] for e in events(rt, "budget_review_stalled")] == ["probation"]
    assert rt._budget.limit("max_decisions") == 18.0
    rt.close()
    rt2, _, _ = make(tmp_path, lambda i: 0, adaptive=ADAPTIVE, clock=rt.clock)   # a new process, same run directory
    status = rt2.run(max_iterations=200)
    assert status == EXHAUSTED and rt2.status_reason.startswith("stalled: ")
    assert [e["data"]["action"] for e in events(rt2, "budget_review_stalled")] == ["probation", "stop"]
    assert rt2.counters["decisions"] == 18
