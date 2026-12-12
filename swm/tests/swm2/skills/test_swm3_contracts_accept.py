"""SWM3: the acceptance check that replaces the ``kinds_blocked: ["skill"]`` exemption
(experiments/swm3/accept_skills.py; exit 0 PASS / 1 FAIL / 77 BLOCKED). MECHANICS ONLY (fake model, toy)."""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from swm2.skills.plugin import SkillsPlugin

from swm3_flow_toy import UNITS, Ctx, FlowEnv, World, answer

SCRIPT = Path(__file__).resolve().parents[3] / "experiments" / "swm3" / "accept_skills.py"
SRC = Path(__file__).resolve().parents[3] / "src"
PUB = {"record_id": "rec_p7", "channel": "press"}


def run(root: Path, *extra: str, env: dict | None = None) -> tuple[int, dict]:
    e = {**os.environ, "PYTHONPATH": str(SRC), **(env or {})}
    e.pop("SWM2_SKILL_BACKEND", None) if env is None else None
    p = subprocess.run([sys.executable, str(SCRIPT), "--root", str(root), "--repo", str(root / "lib"), "--data",
                        str(root), "--allow-fake", *extra], capture_output=True, text=True, env=e, timeout=300)
    try:
        return p.returncode, json.loads(p.stdout)
    except ValueError:
        raise AssertionError(p.stdout[-800:] + p.stderr[-1500:]) from None


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """A system with one skill admitted through the ladder, its traces on disk, and one verified execute use."""
    root = tmp_path_factory.mktemp("swm3_accept_base")
    w = World(root, "interp")
    w.traces.save(root / "traces.jsonl")
    w.learn_all(("publish_record",))
    return root


def use_once(root: Path) -> None:
    w = World(root, "interp")
    pl = SkillsPlugin(w.lib, w.ad, run_id="accept", backend="interp")
    assert pl.invoke(Ctx(FlowEnv("flow.p")), "publish_record", PUB).ok
    assert pl.settle(episode_ok=True)[0].uses_ok == 1


def test_the_p2_exemption_is_still_there_and_this_check_does_not_have_it():
    frozen = (SCRIPT.parents[1] / "p2" / "acceptance.py").read_text()
    assert '"kinds_blocked": ["skill"]' in frozen                  # the frozen file is untouched
    assert "kinds_blocked" not in SCRIPT.read_text().split('"""', 2)[2]      # no exemption in this check's code


def test_passes_on_a_system_with_an_admitted_contracted_used_skill(base, tmp_path):
    shutil.copytree(base, tmp_path / "s")
    use_once(tmp_path / "s")
    code, rep = run(tmp_path / "s", "--backend", "interp")
    assert code == 0 and rep["verdict"] == "PASS", rep
    assert rep["passing"] == ["s-publish-record-v1"] and rep["mechanics_only"] is True
    s = rep["skills"]["s-publish-record-v1"]
    assert s["admitted_through_library_api"]["ok"] and s["contract_with_pre_and_post"]["pre"] > 0
    assert s["contract_with_pre_and_post"]["post"] > 0 and s["execute_use_with_postconditions_true"]["n"] == 1
    assert s["resolvable_real_instance_evidence"]["instances"] == ["flow.t2", "flow.t3"]
    assert rep["reload"] == {"ok": True, "same_admitted_set": True, "survived": ["s-publish-record-v1"]}
    # production mode (no --allow-fake) refuses the fake-model provenance: this toy system does not pass there
    e = {**os.environ, "PYTHONPATH": str(SRC)}
    p = subprocess.run([sys.executable, str(SCRIPT), "--root", str(tmp_path / "s"), "--repo",
                        str(tmp_path / "s" / "lib"), "--data", str(tmp_path / "s"), "--backend", "interp"],
                       capture_output=True, text=True, env=e, timeout=300)
    assert p.returncode == 1 and "fake-model call" in p.stdout


def test_fails_without_a_recorded_execute_use(base, tmp_path):
    shutil.copytree(base, tmp_path / "s")
    code, rep = run(tmp_path / "s", "--backend", "interp")
    s = rep["skills"]["s-publish-record-v1"]
    assert code == 1 and rep["verdict"] == "FAIL" and not s["execute_use_with_postconditions_true"]["ok"]
    assert s["admitted_through_library_api"]["ok"] and s["resolvable_real_instance_evidence"]["ok"]


def test_fails_when_the_evidence_does_not_resolve(base, tmp_path):
    shutil.copytree(base, tmp_path / "s")
    use_once(tmp_path / "s")
    (tmp_path / "s" / "traces.jsonl").unlink()                     # the source traces are gone
    code, rep = run(tmp_path / "s", "--backend", "interp")
    assert code == 1 and not rep["skills"]["s-publish-record-v1"]["resolvable_real_instance_evidence"]["ok"]


def test_fails_on_a_system_with_only_candidates(tmp_path):
    w = World(tmp_path / "s", "interp")
    w.traces.save(tmp_path / "s" / "traces.jsonl")
    src, step, replay = UNITS["publish_record"]
    assert w.kit([answer("publish_record", src, replay)]).synthesize(f"flowrun/flow.t1#{step}")["ok"]
    code, rep = run(tmp_path / "s", "--backend", "interp")
    assert code == 1 and rep["verdict"] == "FAIL" and rep["by_stored_status"] == {"candidate": 1}
    assert "no admitted skill" in rep["reason"]


def test_fails_on_a_system_whose_status_field_was_hand_edited(tmp_path):
    w = World(tmp_path / "s", "interp")
    w.traces.save(tmp_path / "s" / "traces.jsonl")
    src, step, replay = UNITS["publish_record"]
    assert w.kit([answer("publish_record", src, replay)]).synthesize(f"flowrun/flow.t1#{step}")["ok"]
    good = World(tmp_path / "good", "interp")                      # a genuinely admitted twin, to copy from
    good.learn_all(("publish_record",))
    donor = good.lib.current("publish_record")
    forged = copy.deepcopy(w.lib.current("publish_record"))
    forged.status, forged.route_default, forged.contract = "admitted_L2", "execute", donor.contract
    with w.lib.repo.transaction("hand edit", author="someone") as tx:
        tx.put(w.lib._entry(forged))                               # NOT through set_status
    code, rep = run(tmp_path / "s", "--backend", "interp")
    assert code == 1 and rep["verdict"] == "FAIL" and rep["by_stored_status"] == {"admitted_L2": 1}
    s = rep["skills"]["s-publish-record-v1"]
    assert not s["admitted_through_library_api"]["ok"]
    assert any("outside the library API" in x for x in s["admitted_through_library_api"]["why"])
    assert s["contract_with_pre_and_post"]["ok"]                   # the copied contract alone does not help


def test_blocked_when_no_backend_is_available(base, tmp_path):
    shutil.copytree(base, tmp_path / "s")
    from swm2.skills.sandbox_exec import backend_status
    if backend_status("nsbox")[0]:
        pytest.skip("nsbox can run here: there is no unavailable backend to ask for")
    code, rep = run(tmp_path / "s", "--backend", "nsbox")
    assert code == 77 and rep["verdict"] == "BLOCKED" and "no skill backend available" in rep["reason"]
    code, rep = run(tmp_path / "s", "--backend", "does-not-exist")
    assert code == 77 and rep["verdict"] == "BLOCKED"
