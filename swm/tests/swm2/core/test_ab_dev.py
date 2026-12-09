"""AutomationBench development tasks through SWMv2 (AB venv only; skipped elsewhere). Scripted fakes, no spend.

Run: cd /home/user/agentrs && PYTHONPATH=swm/src /home/user/swm_ext/venvs/automationbench/bin/python -m pytest -q \
     swm/tests/swm2/core/test_ab_dev.py
"""
import json

import pytest

pytest.importorskip("automationbench")

from swm2.core import SWMConfig, SWMv2  # noqa: E402
from swm2.core.fakes import ScriptedABExecutor, ScriptedL1, ScriptedL2  # noqa: E402
from swm2.envs.ab import ABDev, dev_rows, dev_task_names, reservation  # noqa: E402


def test_dev_rows_only_dev_names():
    reserved, dev = reservation()
    rows = dev_rows("support")
    assert rows and set(rows) <= dev and not (set(rows) & reserved)


def test_ab_task_through_system(tmp_path):
    ref = sorted(n for n in dev_task_names() if n.startswith("support."))[0]
    dev = ABDev([ref])
    swm = SWMv2(tmp_path, SWMConfig(engine="E4", l3_every=1), executor_llm=ScriptedABExecutor(),
                learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    rec = swm.step(dev, ref)
    tr = json.loads((tmp_path / "episodes" / f"{rec['episode']}.json").read_text())
    keys = [s["key"] for s in tr["wm"]["steps"]]
    assert keys[0] == "search_api" and keys[1] == "get_gmail/gmail/v1/users/{id}/messages"
    assert tr["scope"] == "ab/support" and set(tr["feedback"]) >= {"success", "score", "text"}
    assert tr["wm"]["l1"], "the repeated error should trigger L1"
    assert rec["l2"]["commits"] and "l3" in rec
    # the learner material holds only agent-visible data: no rubric, no assertions
    mat = tr["l2"]["material"]
    assert "assertion" not in mat.lower() and "rubric" not in mat.lower()
