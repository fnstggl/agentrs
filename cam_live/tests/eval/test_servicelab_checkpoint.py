"""ServiceLab's per-objective checkpoint is the latest one (found by the multiscale workstream, 2026-12-02).

Agent checkpoints are immutable: saving again at the same path raises. ``cmd_run`` saved every objective to
``agent_checkpoint`` inside ``contextlib.suppress(Exception)``, so every save after the first failed silently and
held-out runs started from the weights after the FIRST learning objective."""
import os

import pytest

from cam_live.eval.servicelab import save_latest


class _ImmutableAgent:
    def __init__(self):
        self.version = 0

    def save(self, path):
        if os.path.exists(path):
            raise FileExistsError(path)          # as the real checkpoint writer
        os.makedirs(path)
        with open(os.path.join(path, "version"), "w") as f:
            f.write(str(self.version))


def _version(ck):
    with open(os.path.join(ck, "version")) as f:
        return int(f.read())


def test_the_checkpoint_after_each_objective_is_the_latest(tmp_path):
    run = str(tmp_path)
    ck = os.path.join(run, "agent_checkpoint")
    agent = _ImmutableAgent()
    for i in range(3):
        agent.version = i + 1
        save_latest(agent, run, ck, i)
        assert os.path.isdir(ck) and _version(ck) == i + 1
    assert sorted(x for x in os.listdir(run) if x.startswith("agent_checkpoint_obj")) == ["agent_checkpoint_obj02"]


def test_a_directory_left_by_the_old_code_is_replaced(tmp_path):
    run = str(tmp_path)
    ck = os.path.join(run, "agent_checkpoint")
    agent = _ImmutableAgent()
    agent.save(ck)                               # pre-fix layout: a plain directory holding the first objective
    agent.version = 7
    save_latest(agent, run, ck, 4)
    assert os.path.islink(ck) and _version(ck) == 7


def test_the_old_pattern_loses_every_save_after_the_first(tmp_path):
    ck = os.path.join(str(tmp_path), "agent_checkpoint")
    agent = _ImmutableAgent()
    agent.save(ck)
    agent.version = 2
    with pytest.raises(FileExistsError):
        agent.save(ck)
    assert _version(ck) == 0
