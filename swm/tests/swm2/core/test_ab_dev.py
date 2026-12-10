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
    # R2.5 (2026-12-10): the repeated gmail error here is a 401 whose text states its cause ("No gmail account is
    # connected to this workspace (no credentials configured for this service)"). The live A/E diagnosis found such
    # chains only restate the error (12 of 25), so L1 is not called; the gate counts what it suppressed. Before R2.5
    # this test asserted that the repeated 401 triggers L1 (it did, up to f50b442). L1 on an unexplained repeated
    # error is covered by test_ab_l1_fires_on_an_unexplained_repeated_error below.
    assert not tr["wm"]["l1"] and swm.l1.gated["error_states_cause"] >= 2
    assert rec["l2"]["commits"] and "l3" in rec
    # the learner material holds only agent-visible data: no rubric, no assertions
    mat = tr["l2"]["material"]
    assert "assertion" not in mat.lower() and "rubric" not in mat.lower()


class _OpaqueErrors:
    """Wraps an AB env: an error observation loses its explanation (a bare 500), as an unexplained failure would."""

    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def execute(self, name, args):
        ok, obs = self.env.execute(name, args)
        return (ok, obs) if ok else (False, json.dumps({"error": {"code": 500, "message": "Internal error"}}))


class _OpaqueDev(ABDev):
    def make(self, ref, t=0):
        env, task = super().make(ref, t)
        return _OpaqueErrors(env), task


def test_ab_l1_fires_on_an_unexplained_repeated_error(tmp_path):
    ref = sorted(n for n in dev_task_names() if n.startswith("support."))[0]
    dev = _OpaqueDev([ref])
    swm = SWMv2(tmp_path, SWMConfig(engine="E4", l3_every=0), executor_llm=ScriptedABExecutor(),
                learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    rec = swm.step(dev, ref)
    tr = json.loads((tmp_path / "episodes" / f"{rec['episode']}.json").read_text())
    assert tr["wm"]["l1"], "an unexplained repeated error should trigger L1"
    assert tr["wm"]["l1"][0]["surprise"]["why"] == "repeated_error"
    assert not swm.l1.gated.get("error_states_cause")
    assert "outcome" in tr["wm"]["l1"][0] and tr["wm"]["l1"][0]["outcome"]["episode_score"] is not None
