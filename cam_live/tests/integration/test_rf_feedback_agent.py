"""RF (directive 2026-12-03): the integrated agent with ``feedback.enabled`` through the real runtime in FeedbackLab.

Checks the wiring end to end on the debug model: the environment's consequence questions become obligations, the
runtime schedules their re-measurements (origin ``obligation``) and measures them through the environment adapter
(never the verifier: they are platform readings), the agent turns answers into ledger readings, attaches answered
re-measurements to their records at the horizon they were measured, logs labelled consequence records, and a
checkpoint round trip restores the hub. ``use_value`` is off: no policy update reads the value."""
import os

from cam_live.agent import CamLiveAgent
from cam_live.contracts import RunFiles, SimClock
from cam_live.diagnostics.world import LabConfig, LabVerifier
from cam_live.eval.feedbacklab import FeedbackConfig, FeedbackWorld, feedback_task
from cam_live.harness.auth.service import PolicyService
from cam_live.runtime.logs import iter_jsonl
from cam_live.runtime.loop import LiveRuntime, RuntimeConfig
from int_helpers import agent_config

DAY = 86400.0


def test_the_agent_follows_consequences_through_the_runtime_and_keeps_them_across_a_checkpoint(tmp_path):
    clock = SimClock()
    cfg = agent_config(seed=3, policy_update_every=6)
    cfg.sections["feedback"] = {"enabled": True, "use_value": False, "note_after_s": 3600.0}
    agent = CamLiveAgent(cfg, str(tmp_path / "agent"), clock=clock)
    world = FeedbackWorld(FeedbackConfig(lab=LabConfig(seed=3, n_channels=4, target=10 ** 6, budget=10 ** 5,
                                                       horizon_s=30 * DAY, at_most_once=True),
                                         measure_horizon_s=1800.0, attribution_s=6 * 3600.0), clock)
    task = feedback_task(world, "obj_rf_int")
    task.limits.max_decisions = 24
    verifier = LabVerifier(world)
    agent.attach_verifier(verifier)
    run_dir = str(tmp_path / "run")
    policy = PolicyService(os.path.join(run_dir, "auth_state"), clock=clock)
    policy.register_task(task, "operator")
    rt = LiveRuntime(agent, world, policy, verifier, task, run_dir, clock,
                     RuntimeConfig(fsync=False, candidates_k=8, keep_checkpoints=2, drain_after_exhaustion=True))
    for _ in range(60):
        rt.step()
        if rt.status != "running":
            break
    st = agent.feedback.status()
    events = list(iter_jsonl(os.path.join(run_dir, RunFiles.EVENTS)))
    types = [e["type"] for e in events]
    acts = [r for r in agent.store.iter_records() if r.decision.chosen.operation == "lab.act"]
    assert acts, "the debug agent never intervened (no consequence to follow)"
    assert st["obligations"]["created"] >= 4 * len(acts) - 4
    assert st["ledger"]["events"] > 0 and st["counters"]["readings"] > 0
    assert "feedback_scheduled" in types and "feedback_step" in types
    # re-measurements are platform readings: measured by the environment, never verified
    obl = [e["data"] for e in events if e["type"] == "outcome" and e["data"].get("query_origin") == "obligation"]
    assert obl and all(not (d.get("observation") or {}).get("verified") for d in obl)
    assert st["attached_remeasurements"] > 0
    rec = next(r for r in agent.store.iter_records() if any(q.metric.startswith("feed.") and q.horizon_s > 1800.0
                                                            for q in r.queries))
    assert rec.decision.chosen.operation == "lab.act"
    assert any(t == "consequence_value" for t in types)
    rows = [e["data"] for e in events if e["type"] == "consequence_value"]
    assert all(r["label"] == "estimate" for r in rows)
    # no policy update used the value (use_value off)
    assert agent.feedback.hub.counters["credit_given"] == 0
    path = str(tmp_path / "ckpt")
    agent.save(path)
    head, n_ob = agent.feedback.hub.ledger.head, len(agent.feedback.hub.obligations.items)
    rt.close()
    agent.close()
    b = CamLiveAgent(cfg, str(tmp_path / "agent"), clock=clock)     # the same lifetime, restarted
    b.load(path)
    assert b.restore_report.get("feedback_restored") is True
    assert b.feedback.hub.ledger.head == head and len(b.feedback.hub.obligations.items) == n_ob
    b.close()
