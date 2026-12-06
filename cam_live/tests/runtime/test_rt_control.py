"""Operator control, approvals, objective assignment and verified-outcome integrity."""
import os

import pytest
import yaml

from cam_live.contracts import GoalStatus, RunFiles
from cam_live.diagnostics.world import DAY, AllowAllPolicy, LabConfig, LabVerifier, LabWorld
from cam_live.runtime.control import OperatorControl
from cam_live.runtime.logs import RunReader
from cam_live.runtime.loop import COMPLETED, PAUSED, RUNNING, STOPPED, LiveRuntime, RuntimeConfig
from cam_live.runtime.tasks import TaskValidationError
from rt_helpers import ApprovalPolicy, make_lab
from rt_lab_agent import LabAgent


def _one_unavailable(tmp_path):
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=10000),
                   agent_kw={"only_ops": ["lab.unlock", "lab.probe"]}, policy=ApprovalPolicy(("lab.unlock",)))
    for _ in range(200):
        lab.rt.step()
        if any(st == "denied" for _, st in lab.agent.results):
            break
    action_id = next(a for a, st in lab.agent.results if st == "denied")
    return lab, action_id


def test_an_action_that_needed_approval_is_unavailable_at_once_and_the_run_continues(tmp_path):
    """Zero human intervention (operator directive 2026-11-29): a policy engine's 'needs approval' is read as
    unavailable -- an ordinary refusal at once, nothing queued, nothing waiting, the loop goes on."""
    lab, action_id = _one_unavailable(tmp_path)
    r = RunReader(lab.run_dir)
    assert lab.agent.results.count((action_id, "denied")) == 1 and lab.world._unlocked_at is None
    res = [e for e in r.records(RunFiles.EVENTS, types=["action_result"]) if e["data"]["action_id"] == action_id][-1]
    assert res["data"]["failure_detail"].startswith("unavailable")
    st = r.state()
    assert not st.get("approvals") and st.get("awaiting_operator") is False and not lab.rt.approvals
    probes_before = sum(1 for e in lab.agent.experience if e["operation"] == "lab.probe")
    for _ in range(25):
        lab.rt.step()
    assert sum(1 for e in lab.agent.experience if e["operation"] == "lab.probe") > probes_before
    assert lab.rt.status == RUNNING and not lab.rt.approvals and lab.world._unlocked_at is None


def test_an_operator_approval_has_nothing_to_act_on(tmp_path):
    lab, _ = _one_unavailable(tmp_path)
    ctl = OperatorControl(lab.run_dir)
    cid = ctl.approve("apr_1", note="ok")
    lab.rt.step()
    res = ctl.result(cid)
    assert res is not None and res.get("ok") is False and "no pending approval" in str(res), res
    assert lab.world._unlocked_at is None


def test_pause_resume_stop(tmp_path):
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=10000))
    op = OperatorControl(lab.run_dir)
    for _ in range(5):
        lab.rt.step()
    cid = op.pause("inspection")
    assert lab.rt.run(max_iterations=50) == PAUSED
    st = RunReader(lab.run_dir).state()
    assert st["status"] == PAUSED and st["control_results"][cid]["ok"]
    assert os.path.exists(os.path.join(st["committed"]["ckpt"]["path"], "agent.json"))
    assert st["committed"]["ckpt"]["id"] == lab.agent.checkpoint_id
    calls, n_exec, t = dict(lab.agent.calls), lab.world._n_exec, lab.clock.now()
    lab.rt.run(max_iterations=20)                                   # paused: nothing happens
    assert lab.agent.calls == calls and lab.world._n_exec == n_exec and lab.clock.now() == t
    op.resume()
    for _ in range(10):
        lab.rt.step()
    assert lab.rt.status == RUNNING and lab.agent.calls["select"] > calls["select"]
    op.stop("done for today")
    assert lab.rt.run(max_iterations=50) == STOPPED
    st = RunReader(lab.run_dir).state()
    assert st["status"] == STOPPED and st["status_reason"] == "done for today"
    cmds = [e["data"]["cmd"] for e in RunReader(lab.run_dir).records(RunFiles.EVENTS, types=["operator_command"])]
    assert cmds == ["pause", "resume", "stop"]
    # a stopped run stays stopped when the process is started again on the same directory
    rt2 = LiveRuntime(LabAgent(lab.clock), lab.world, lab.policy, lab.verifier, lab.task, lab.run_dir, lab.clock,
                      RuntimeConfig(fsync=False))
    n_exec = lab.world._n_exec
    assert rt2.run(max_iterations=5) == STOPPED and lab.world._n_exec == n_exec


def test_operator_message_reaches_the_learner_as_an_operator_trust_event(tmp_path):
    """Command Center (operator -> CAM): a signed operator message is delivered into the learner's observation
    stream as an OPERATOR-trust event (the ``operator`` digest block); it carries no authorization. An unsigned
    message on the control channel is refused, because it would be OPERATOR-trust content from anyone who can
    write the file (``message`` is privileged)."""
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=10000))
    op = OperatorControl(lab.run_dir)
    for _ in range(3):
        lab.rt.step()
    text = "Focus on the #resources channel and publish the toolkit page."
    cid = op.message(text)
    for _ in range(3):
        lab.rt.step()
    res = op.result(cid)
    assert res is not None and res["ok"] is True and res["authenticated"] is True, res
    obs = [e for e in RunReader(lab.run_dir).records(RunFiles.EVENTS, types=["observation"])
           if e["data"]["observation"].get("text") == text]
    assert obs and obs[-1]["trust"] == "operator", obs
    cid2 = op.channel.send("message", text="unsigned attempt")          # no signer -> unsigned
    lab.rt.step()
    res2 = op.result(cid2)
    assert res2 is not None and res2["ok"] is False and "signed with the operator's key" in res2["detail"], res2


def test_emergency_stop_through_the_policy_engine(tmp_path):
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=10000))
    for _ in range(5):
        lab.rt.step()
    OperatorControl(lab.run_dir, policy=lab.policy).stop("halt", emergency=True)
    assert lab.policy.stopped()
    n_exec = lab.world._n_exec
    assert lab.rt.run(max_iterations=20) == STOPPED
    assert lab.world._n_exec == n_exec
    assert os.path.exists(os.path.join(RunReader(lab.run_dir).state()["committed"]["ckpt"]["path"], "agent.json"))


def _lab_yaml(path, objective_id, target, extra=None):
    raw = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "..", "tasks", "lab_staging.yaml")))
    raw["objective_id"] = objective_id
    raw["success"]["target"] = target
    raw["objective"] = f"Reach {target} adopters in the lab world before time runs out."
    raw.update(extra or {})
    with open(path, "w") as f:
        yaml.safe_dump(raw, f)
    return str(path)


def test_assign_subsequent_objective(tmp_path):
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=3, budget=1000.0))
    assert lab.rt.run(max_iterations=2000) == COMPLETED
    op = OperatorControl(lab.run_dir)
    # a task file carrying a way of achieving the objective is refused before it reaches the runtime ...
    bad = _lab_yaml(tmp_path / "bad.yaml", "lab-second", 6, {"strategy": "anything"})
    with pytest.raises(TaskValidationError):
        op.assign_objective(bad)
    # ... and by the runtime itself if it is put on the control channel directly
    cid = op.channel.send("assign_objective", signer=op.key.sign, path=bad)   # signed, so only the content is judged
    lab.rt.step()
    res = RunReader(lab.run_dir).state()["control_results"][cid]
    assert res["ok"] is False and "strategy" in res["detail"]
    assert lab.rt.status == COMPLETED and lab.rt.task.objective_id == "obj_lab"
    # a clean task file starts the next objective; the learner object (and its weights) carries over
    good = _lab_yaml(tmp_path / "good.yaml", "lab-second", lab.world.total() + 400)
    before = dict(lab.rt.lifetime)
    version = lab.agent.version
    op.assign_objective(good)
    lab.rt.step()
    assert lab.rt.status == RUNNING and lab.rt.task.objective_id == "lab-second"
    assert lab.agent.objectives == ["obj_lab", "lab-second"] and lab.agent.version == version
    assert lab.rt.counters["decisions"] <= 1 and lab.rt.lifetime["decisions"] >= before["decisions"]
    assert [o["objective_id"] for o in lab.rt.lifetime["objectives"]] == ["obj_lab"]
    ev = RunReader(lab.run_dir).records(RunFiles.EVENTS, types=["objective_assigned"])
    assert ev and ev[-1]["trust"] == "operator" and ev[-1]["data"]["task"]["objective_id"] == "lab-second"


class _Tampering:
    """A channel that alters outcomes after the verifier signed them (or strips the signature)."""

    def __init__(self, inner, mode):
        self.inner, self.mode = inner, mode

    def verify(self, task):
        o = self.inner.verify(task)
        if self.mode == "tamper":
            o.status, o.value = GoalStatus.ACHIEVED, o.target        # signature no longer matches
        elif self.mode == "unsigned":
            o.status, o.value, o.signature = GoalStatus.ACHIEVED, o.target, ""
        elif self.mode == "forged":
            o.status, o.value, o.signature = GoalStatus.ACHIEVED, o.target, "0" * 64
        return o

    def check_signature(self, outcome):
        return self.inner.check_signature(outcome)

    def measure(self, queries):
        return self.inner.measure(queries)


@pytest.mark.parametrize("mode", ["tamper", "unsigned", "forged"])
def test_unsigned_or_tampered_verified_outcomes_are_refused(tmp_path, mode):
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=10000, horizon_s=2 * DAY),
                   verifier=None)
    lab.rt.verifier = _Tampering(LabVerifier(lab.world), mode)
    status = lab.rt.run(max_iterations=300)
    r = RunReader(lab.run_dir)
    refused = r.records(RunFiles.EVENTS, types=["verified_outcome_refused"])
    assert refused and not r.records(RunFiles.EVENTS, types=["verified_outcome"])
    assert lab.agent.verified_seen == []                       # nothing unverified reached the learner as verified
    assert status != COMPLETED and r.state()["refused_verified"] == len(refused)
    assert r.state()["last_verified"] == {}


def test_environment_measurements_are_never_marked_verified(tmp_path):
    class Claiming(LabWorld):
        def measure(self, queries, *, _verified=False):
            return super().measure(queries, _verified=True)    # the environment claims verification

    class NoMeasure(LabVerifier):
        def measure(self, queries):
            return []                                          # the verifier cannot answer these queries

    from cam_live.contracts import SimClock
    from cam_live.diagnostics.world import lab_task
    clock = SimClock()
    world = Claiming(LabConfig(seed=5, target=10000, horizon_s=5 * DAY), clock)
    agent = LabAgent(clock, only_ops=["lab.act", "wait"], wait_seconds=DAY)
    rt = LiveRuntime(agent, world, AllowAllPolicy(), NoMeasure(world), lab_task(world, "obj"),
                     str(tmp_path / "run"), clock, RuntimeConfig(fsync=False))
    rt.run(max_iterations=300)
    outs = RunReader(str(tmp_path / "run")).records(RunFiles.EVENTS, types=["outcome"])
    assert outs and all(o["data"]["observation"]["verified"] is False for o in outs)
    assert all(o["trust"] == "untrusted" for o in outs)


def test_operator_message_to_an_agent_without_reply_capability_is_reported_not_faked(tmp_path):
    """CC: the runtime never fabricates CAM's reply: an agent without ``operator_reply`` yields an explicit
    ``operator_reply_unavailable`` (the message is still delivered and incorporated by the next decision)."""
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=10000))
    op = OperatorControl(lab.run_dir)
    for _ in range(2):
        lab.rt.step()
    cid = op.message("status?")
    for _ in range(3):
        lab.rt.step()
    r = RunReader(lab.run_dir)
    un = [e["data"] for e in r.records(RunFiles.EVENTS, types=["operator_reply_unavailable"])]
    assert un and un[-1]["cmd_id"] == cid
    assert not r.records(RunFiles.EVENTS, types=["operator_reply"])
    inc = [e["data"] for e in r.records(RunFiles.EVENTS, types=["operator_message_incorporated"])]
    assert inc and inc[-1]["cmd_id"] == cid and inc[-1]["decision_id"]
