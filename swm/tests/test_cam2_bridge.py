"""CAM2 bridge on CAM2's own TEST FIXTURE (plumbing check only; not a reported experiment)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
pytest.importorskip("agentrs.cam2.envs.fixture")

from agentrs.cam2.envs.base import TaskRef  # noqa: E402
from agentrs.cam2.envs.fixture import LookupFixtureAdapter  # noqa: E402

from swm.adapters.cam2 import CAM2Adapter  # noqa: E402


def test_cam2_bridge_press_task():
    ad = CAM2Adapter(LookupFixtureAdapter)
    ref = TaskRef("fixture", "press:3", seed=1)
    env, task = ad.make(ref)
    assert "Click the" in task.instruction and "[10]" in task.instruction
    names = {s["function"]["name"] for s in env.tool_schemas()}
    assert "click" in names
    target = task.instruction.split('"')[1]
    eid = next(e.eid for e in env.first_obs.elements if f"'{target}'" in e.text)
    ok, obs = env.execute("click", {"target": eid})
    assert ok and "ended" in obs
    assert ad.evaluate(ref, env, None).success


def test_cam2_bridge_invalid_call():
    ad = CAM2Adapter(LookupFixtureAdapter)
    env, _ = ad.make(TaskRef("fixture", "press:3", seed=2))
    ok, obs = env.execute("click", {"target": "999"})
    assert not ok and "invalid" in obs
    ok, obs = env.execute("no_such_tool", {})
    assert not ok
