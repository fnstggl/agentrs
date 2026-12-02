"""The agent's feasibility deadline is the runtime's own (live run 9, 2026-12-02).

After a 15.6 h storage pause the agent's wall-clock deadline (objective start + initial duration_s) had passed while
5.7 h of the 12 h budget were used: every candidate with a positive time estimate was filtered as exceeding the time
left, only internal actions were offered and the stall review stopped the run. The runtime now gives the agent its
pause-aware deadline before every proposal."""
from types import SimpleNamespace

from cam_live.agent import _head_tail
from cam_live.contracts import SimClock
from cam_live.diagnostics.world import LabConfig
from cam_live.runtime.control import OperatorControl
from cam_live.runtime.loop import PAUSED, RUNNING
from rt_helpers import make_lab


def test_the_runtime_gives_the_agent_a_deadline_that_excludes_paused_time(tmp_path):
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=10000))
    got = []
    lab.agent.set_deadline = got.append
    op = OperatorControl(lab.run_dir)
    for _ in range(4):
        lab.rt.step()
    assert got and got[-1] is not None
    before = got[-1]
    assert abs(before - (lab.rt.started_at + lab.task.limits.duration_s)) < 1e-6
    op.pause("storage")
    assert lab.rt.run(max_iterations=20) == PAUSED
    lab.clock.advance(50_000.0)                    # longer than the whole duration budget
    op.resume()
    n = len(got)
    for _ in range(6):
        lab.rt.step()
    assert lab.rt.status == RUNNING and len(got) > n
    after = got[-1]
    assert abs(after - before - 50_000.0) < 5.0, (before, after)
    assert after > lab.clock.now()                 # time is left: environment actions stay feasible


def test_an_agent_without_set_deadline_is_not_called(tmp_path):
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=10000))
    for _ in range(4):
        lab.rt.step()
    assert lab.rt.status == RUNNING and not lab.rt._errors


def _deadline_of(agent_cls_deadline, task, started, runtime_deadline=None):
    a = SimpleNamespace(task=task, objective_started_at=started)
    if runtime_deadline is not None:
        a._runtime_deadline = runtime_deadline
    return agent_cls_deadline(a)


def test_the_agent_prefers_the_runtime_deadline_and_falls_back_to_its_own():
    from cam_live.agent import CamLiveAgent
    task = SimpleNamespace(measurement={}, limits=SimpleNamespace(duration_s=43200.0))
    own = _deadline_of(CamLiveAgent._deadline, task, 1000.0)
    assert own == 1000.0 + 43200.0
    assert _deadline_of(CamLiveAgent._deadline, task, 1000.0, runtime_deadline=99_000.0) == 99_000.0
    a = SimpleNamespace(task=task, objective_started_at=1000.0)
    CamLiveAgent.set_deadline(a, 77_000.0)
    assert CamLiveAgent._deadline(a) == 77_000.0
    CamLiveAgent.set_deadline(a, None)
    assert CamLiveAgent._deadline(a) == own
    task_m = SimpleNamespace(measurement={"deadline_ts": 5.0e9}, limits=task.limits)   # an explicit task deadline
    assert _deadline_of(CamLiveAgent._deadline, task_m, 1000.0, runtime_deadline=99_000.0) == 5.0e9


def test_stored_reasoning_keeps_its_end():
    short = "x" * 100
    assert _head_tail(short, 6000) == short
    long = "BEGIN " + "y" * 20_000 + " CONCLUSION: send the message"
    kept = _head_tail(long, 6000)
    assert kept.startswith("BEGIN ") and kept.endswith("CONCLUSION: send the message") and " [...] " in kept
    assert len(kept) <= 6000 + len(" [...] ")
    assert _head_tail(long, 0) == ""
    assert SimClock is not None
