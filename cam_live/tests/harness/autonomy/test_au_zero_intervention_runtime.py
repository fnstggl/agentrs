"""AU round 5, end to end: the persistent runtime (``runtime.loop.LiveRuntime``) with the integrated agent (debug
core, CPU) in the composed computer environment behind the real authorization service runs N decisions with no
operator present and never blocks: no result waits for approval, nothing is queued, the run is never awaiting the
operator; refusals come back as ordinary results. A second run uses a policy engine that still answers "needs
approval" for every external action (a stand-in for an old engine): the runtime reads that as unavailable too."""
import os
import sys
import time

import pytest

from cam_live import contracts as C
from cam_live.contracts import Limits, ResultStatus, TaskSpec, WallClock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "integration")))

N = 14


class _NoVerifier:
    """Confirms nothing (no outcome is signed): the test is about the loop, not the objective."""

    def verify(self, task):
        return None

    def check_signature(self, outcome):
        return False

    def measure(self, queries):
        return []


class _AlwaysAsks:
    """Wraps the real service; every external action it would allow is answered 'needs approval' instead."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def authorize(self, action, task, context=None):
        d = self.inner.authorize(action, task, context or {})
        if d.verdict == C.AuthVerdict.ALLOW and action.modality != C.Modality.INTERNAL:
            return C.AuthorizationDecision(C.AuthVerdict.NEEDS_APPROVAL, d.action_hash, ["needs the operator"],
                                           ["P-WRITE-APPROVAL"], approval_id="apr_stub")
        return d


@pytest.mark.parametrize("engine", ["service", "legacy-asking-engine"])
def test_runtime_runs_n_decisions_with_no_operator_and_never_blocks(tmp_path, engine):
    from cam_live.agent import CamLiveAgent
    from cam_live.harness.auth import PolicyService
    from cam_live.harness.env import ComputerEnvironment
    from cam_live.harness.factories import all_executors
    from cam_live.harness.staging import StagingSites
    from cam_live.runtime.loop import LiveRuntime, RuntimeConfig
    from int_helpers import agent_config
    sites = StagingSites().start()
    host = sites.urls["structured"].replace("http://", "")
    # the site is readable, not owned: every write / input there is outside the authorization
    task = TaskSpec(objective_id=f"obj_zi_{engine.replace('-', '_')}", objective="Work with the records application.",
                    success={"verifier": "metric_threshold", "metric": "staging.items.count", "target": 99},
                    resources={"owned": [], "read": [host]}, interfaces=["api", "internal"], mode="staging",
                    limits=Limits(duration_s=3600.0, money=1.0, max_external_actions=50, max_decisions=N),
                    data_permissions={"aggregate_metrics": True})
    clock = WallClock()
    svc = PolicyService(str(tmp_path / "auth"), clock=clock)
    svc.register_task(task, "operator")
    policy = svc if engine == "service" else _AlwaysAsks(svc)
    env = ComputerEnvironment(str(tmp_path / "exec"), policy, clock=clock, secrets=svc.secrets_handle(),
                              provenance="staging")
    for ex in all_executors(str(tmp_path / "exec"), clock, env=env, policy=policy, task=task, browser_enabled=False,
                            exclude=("visual", "code", "skill")):
        env.register(ex)
    agent = CamLiveAgent(agent_config(use_backbone=False, planner=False), str(tmp_path / "agent"), clock=clock)
    try:
        rt = LiveRuntime(agent, env, policy, _NoVerifier(), task, str(tmp_path / "rt"), clock,
                         RuntimeConfig(fsync=False, candidates_k=8, keep_checkpoints=1))
        rt.start()
        t0, steps, awaiting = time.time(), 0, []
        while rt.status == "running" and steps < 3 * N:
            rt.step()
            steps += 1
            awaiting.append(rt.approvals.copy())
        wall = time.time() - t0
        rt.close()
        recs = [r for r in agent.store.all() if r.result is not None]
        assert len(recs) >= N // 2, (len(recs), rt.status, rt.status_reason, rt._errors[-3:])
        statuses = [r.result.status for r in recs]
        assert ResultStatus.NEEDS_APPROVAL not in statuses, statuses
        assert all(not a for a in awaiting)                        # nothing ever queued at the runtime
        assert svc.approvals() == []                               # nor at the authorization service
        assert wall < 900, wall                                    # never waited for anyone
        if engine != "service":
            # every non-internal action the asking engine answered "needs approval" came back unavailable at once
            external = [r for r in recs if r.decision.chosen.modality != C.Modality.INTERNAL]
            assert all(r.result.status == ResultStatus.DENIED and "unavailable" in r.result.failure_detail
                       for r in external), [(r.decision.chosen.operation, r.result.status) for r in external]
    finally:
        agent.close()
        env.close()
        svc.close()
        sites.stop()


def test_a_failed_decision_cycle_is_retried_and_an_error_streak_never_pauses(tmp_path):
    """Found by the AU5 staging demonstration: after one learner error (CUDA out of memory in propose) the runtime
    found no candidate, slept until the next poll and then for ever (no event, no outcome on a blank server). A
    failed decision cycle is now retried after a bounded back-off, and an error streak backs off instead of
    pausing the run for an operator's resume."""
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "runtime")))
    from rt_helpers import make_lab
    from cam_live.diagnostics.world import LabConfig
    from cam_live.runtime.loop import RuntimeConfig
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=10000),
                   rt_cfg=RuntimeConfig(fsync=False, evidence_poll_s=900.0, retry_failed_decision_s=60.0))
    real = lab.agent.propose
    fails = {"n": 7}                                        # more than max_consecutive_errors in a row

    def flaky(tools, k):
        if fails["n"] > 0:
            fails["n"] -= 1
            raise RuntimeError("CUDA out of memory (simulated)")
        return real(tools, k)
    lab.agent.propose = flaky
    statuses = []
    for _ in range(80):
        lab.rt.step()
        statuses.append(lab.rt.status)
        if lab.rt.counters["decisions"] >= 3:
            break
    assert "paused" not in statuses and lab.rt.status == "running", statuses[-5:]
    assert lab.rt.counters["decisions"] >= 3                # it went on deciding without any event or operator
    assert fails["n"] == 0
