"""RF (directive 2026-12-03 §19): scheduled browser observation through the real runtime (run with ``-m browser``).

A scripted agent asks once to follow a page (``internal.watch``) and afterwards only waits. The runtime observes the
page on the hub's schedule in the isolated read-only session - open a tab, navigate, close - each primitive through
the policy; the counts the page shows reach the consequence ledger as changes and one factual line reaches the
agent's context, with no decision taken for any of it."""
import os
import sys

import pytest

from cam_live.contracts import (ActionSpec, Cost, Level, Limits, Modality, OutcomeObservation, RunFiles, SimClock,
                                TaskSpec, new_id)
from cam_live.diagnostics.world import AllowAllPolicy
from cam_live.feedback.hub import FeedbackHub
from cam_live.feedback.ledger import Origin
from cam_live.feedback.obligations import ObligationConfig
from cam_live.harness.browser import BrowserExecutor
from cam_live.harness.env import ComputerEnvironment
from cam_live.harness.internal import InternalExecutor
from cam_live.harness.staging.feedback_sites import FeedbackSites
from cam_live.harness.staging.server import SiteServer
from cam_live.runtime.logs import RunReader
from cam_live.runtime.loop import LiveRuntime, RuntimeConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "runtime"))
from rt_lab_agent import LabAgent  # noqa: E402

pytestmark = pytest.mark.browser


class WatchAgent(LabAgent):
    """Follows one page, then waits; its feedback hub answers the runtime's scheduled observations."""

    def __init__(self, clock, url):
        super().__init__(clock)
        self.url, self.asked = url, False
        self.hub = FeedbackHub(obligation_cfg=ObligationConfig(enabled=True, min_interval_s=600.0,
                                                               max_interval_s=3600.0))
        self.seen = []

    def ingest(self, observations):
        super().ingest(observations)
        self.seen += [o.text for o in observations]

    def propose(self, tools, k):
        self._count("propose")
        if not self.asked:
            self.asked = True
            return [ActionSpec(action_id=new_id("act"), operation="internal.watch", modality=Modality.INTERNAL,
                               level=Level.PRIMITIVE, arguments={"url": self.url, "kind": "artifact"})]
        return [ActionSpec(action_id=new_id("act"), operation="wait", modality=Modality.INTERNAL,
                           level=Level.PRIMITIVE, arguments={"seconds": 1800.0}, est_cost=Cost(seconds=1800.0))]

    def record_result(self, decision, result):
        super().record_result(decision, result)
        if decision.chosen.operation == "internal.watch" and result.status == "ok":
            self.hub.watch_page(self.url, origin=Origin(decision_id=decision.decision_id, exp_id="exp_watch",
                                                        action_id=decision.chosen.action_id, objective_id="obj_rf_w",
                                                        ts=self.clock.now()), now=self.clock.now())

    def feedback_due(self):
        return [q.to_dict() for q in self.hub.due(self.clock.now())]

    def feedback_watch(self, query_id):
        return self.hub.watch_target(query_id)

    def feedback_page(self, query_id, observation):
        s = self.hub.on_page(query_id, observation, self.clock.now())
        return {"summary": s, "text": self.hub.page_text(s)}


def test_the_runtime_observes_a_followed_page_on_schedule_and_its_changes_reach_the_learner(tmp_path):
    site = FeedbackSites(seed=5)
    srv = SiteServer(site).start()
    url = srv.url + site.url("blog")
    clock = SimClock()
    run_dir = str(tmp_path / "run")
    policy = AllowAllPolicy()
    env = ComputerEnvironment(run_dir, policy, clock=clock)
    env.register(InternalExecutor(run_dir, clock=clock, watch_tool=True))
    env.register(BrowserExecutor(run_dir, clock=clock))
    task = TaskSpec(objective_id="obj_rf_w", objective="Follow a page.", interfaces=[Modality.INTERNAL,
                                                                                 Modality.STRUCTURED_BROWSER],
                    limits=Limits(duration_s=30 * 86400.0, max_decisions=12), mode="staging")
    agent = WatchAgent(clock, url)
    rt = LiveRuntime(agent, env, policy, None, task, run_dir, clock,
                     RuntimeConfig(fsync=False, settle_after_finish_s=0.0))
    try:
        for i in range(12):
            rt.step()
            site.tick(2)
            if rt.status != "running":
                break
    finally:
        rt.close()
        env.close()
        srv.stop()
    hub = agent.hub
    events = RunReader(rt.run_dir).records(RunFiles.EVENTS, types=["watch_observation", "outcome"])
    reads = [e["data"] for e in events if e["type"] == "watch_observation" and e["data"].get("read")]
    assert len(reads) >= 2 and all(r["http_status"] == 200 for r in reads)
    assert any(r["changes"] for r in reads)                       # the counts changed and were read as changes
    keys = {ev.metric for ev in hub.ledger.events}
    assert {"web.127_0_0_1.view", "web.127_0_0_1.like"} <= keys
    changes = [ev for ev in hub.ledger.events if ev.kind == "change" and ev.metric == "web.127_0_0_1.view"]
    assert changes and all(ev.delta >= 0 and ev.origin["exp_id"] == "exp_watch" for ev in changes)
    outs = [e["data"] for e in events if e["type"] == "outcome" and e["data"].get("query_origin") == "obligation"]
    assert outs and all(not o["observation"]["verified"] for o in outs)
    assert any("scheduled observation of" in t for t in agent.seen)
    # no decision was ever taken to observe the page: the only executed actions are the one watch and waits
    assert all(e["operation"] in ("internal.watch", "wait") for e in agent.experience)
