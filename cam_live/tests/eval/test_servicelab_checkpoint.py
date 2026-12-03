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


def test_kept_checkpoints_survive_for_the_learning_curve(tmp_path):
    from cam_live.eval.servicelab import save_latest
    run = str(tmp_path)
    ck = os.path.join(run, "agent_checkpoint")
    agent = _ImmutableAgent()
    for i in range(8):
        agent.version = i + 1
        save_latest(agent, run, ck, i, keep=(0, 3, 7), provenance={"objectives_completed": i + 1})
    left = sorted(x for x in os.listdir(run) if x.startswith("agent_checkpoint_obj") and not x.endswith(".json"))
    assert left == ["agent_checkpoint_obj00", "agent_checkpoint_obj03", "agent_checkpoint_obj07"]
    assert _version(os.path.join(run, "agent_checkpoint_obj03")) == 4 and _version(ck) == 8
    sidecars = sorted(x for x in os.listdir(run) if x.endswith(".provenance.json"))
    assert sidecars == [f"{x}.provenance.json" for x in left]


def _fake_checkpoint(path, decisions, experiential="abc123", objectives=None):
    import json
    os.makedirs(path)
    with open(os.path.join(path, "MANIFEST.json"), "w") as f:
        json.dump({"checkpoint_id": os.path.basename(path), "notes": f"agent decisions={decisions}",
                   "group_hashes": {"experiential": experiential + "0" * 58}, "model_version": "m1.0"}, f)
    if objectives is not None:
        with open(path + ".provenance.json", "w") as f:
            json.dump({"objectives_completed": objectives}, f)


def test_the_start_checkpoint_is_checked_against_what_was_intended(tmp_path):
    from cam_live.eval.servicelab import check_expectations, checkpoint_provenance
    p = os.path.join(str(tmp_path), "agent_checkpoint_obj07")
    _fake_checkpoint(p, 107, objectives=8)
    link = os.path.join(str(tmp_path), "agent_checkpoint")
    os.symlink(os.path.basename(p), link)
    prov = checkpoint_provenance(link)
    assert prov["path"] == os.path.realpath(p) and prov["decisions"] == 107
    assert check_expectations(prov, ["objectives=8", "decisions=107", "experiential=abc123"]) == []
    # the defective checkpoint (weights after the first of 8 objectives) is refused
    q = os.path.join(str(tmp_path), "first")
    _fake_checkpoint(q, 13, objectives=1)
    assert len(check_expectations(checkpoint_provenance(q), ["objectives=8"])) == 1
    assert len(check_expectations(checkpoint_provenance(q), ["decisions=107"])) == 1
    assert "error" in checkpoint_provenance(str(tmp_path))       # a run directory is not a checkpoint


def test_cmd_run_refuses_an_unintended_start_before_building_anything(tmp_path, monkeypatch):
    from cam_live.eval.servicelab import main
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    p = os.path.join(str(tmp_path), "ck")
    _fake_checkpoint(p, 13, objectives=1)
    base = ["run", "--name", "x", "--root", str(tmp_path / "runs"), "--cpu"]
    with pytest.raises(SystemExit, match="not a checkpoint directory"):
        main(base + ["--init-from", str(tmp_path), "--init-explicit"])
    import cam_live.credit.checkpoint as C
    monkeypatch.setattr(C, "resolve_warm_source", lambda path, **_: type("S", (), {"path": path})())
    with pytest.raises(SystemExit, match="not the intended one"):
        main(base + ["--init-from", p, "--init-explicit", "--init-expect", "objectives=8"])
    assert not os.path.exists(tmp_path / "runs")
