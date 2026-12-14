"""Escalation triggers of ``swm2.carc.ensemble`` with scripted proposers (no model), the real sandbox and the
benchmark's own action / feedback types. Linux + Continual-ARC venv only (experiments/swm3/carc/vm.sh):

    experiments/swm3/carc/vm.sh python tests/swm2/carc/test_escalation.py
"""
from __future__ import annotations

import sys
from types import SimpleNamespace as NS

try:
    import pytest
    pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs the namespace sandbox")
except ImportError:                                    # the Continual-ARC venv has no pytest: run as a script
    pass

IDENT = "def transform(grid):\n    return [row[:] for row in grid]"
ROT = "def transform(grid):\n    return [row[1:] + row[:1] for row in grid]"
REV = "def transform(grid):\n    return [row[::-1] for row in grid]"          # the hidden rule
DEMOS = [[[k, k, k]] for k in range(1, 9)]                                    # constant rows: all three fit them
TEST_INPUT = [[1, 2, 3]]


class Script:
    """A proposer that answers call n with ``pick(n)``."""
    provider, model, effort = "fake", "fake", None

    def __init__(self, pick):
        self.pick, self.n = pick, 0

    def chat(self, messages, **kw):
        prog = self.pick(self.n)
        self.n += 1
        return NS(text=f"RULE: scripted\n```python\n{prog}\n```", raw={"choices": [{"finish_reason": "stop"}]},
                  usage=NS(prompt_tokens=1, completion_tokens=1, reasoning_tokens=0, cost_usd=0.0))


def play(learner, max_actions=60):
    """One instance against a scripted environment -> (work record of the learner, charge, solved)."""
    from continual_arc.env import DemosFeedback, RequestDemos, Submit, SubmitFeedback
    from continual_arc.tasks import Pair
    want = [row[::-1] for row in TEST_INPUT]
    demos = wrong = 0
    events = []
    learner._log = events.append
    for _ in range(max_actions):
        obs = NS(step=0, task_id="t", input=TEST_INPUT, demo_requests_used=demos, demo_cap=8)
        act = learner.act(obs)
        if isinstance(act, RequestDemos):
            g = DEMOS[demos]
            demos += 1
            learner.observe(obs, act, DemosFeedback(pairs=[Pair(g, g)], refused=False, demo_requests_used=demos))
        elif isinstance(act, Submit):
            ok = act.grid == want
            wrong += 0 if ok else 1
            learner.observe(obs, act, SubmitFeedback(correct=ok, valid=True, attempts_used=wrong, failed=wrong >= 8))
            if ok or wrong >= 8:
                learner.end_round()
                return events[-1], demos + wrong, ok
        else:
            learner.end_round()
            return events[-1], 16, False
    raise AssertionError("the instance did not end")


def make(weak, strong, **kw):
    from swm2.carc.ensemble import EnsembleCarcLearner
    return EnsembleCarcLearner(Script(weak), strong_llm=Script(strong) if strong else None, parallel=1,
                               learn_knowledge=False, **kw)


def test_wrong_consistent_trigger():
    # the weak ensemble is unanimous twice, on two different wrong readings: the task then goes to the strong one
    L = make(lambda n: IDENT if n < 5 else ROT, lambda n: REV)
    ev, charge, ok = play(L)
    assert ok and ev["esc_trigger"] == "wrong_consistent" and ev["esc_used"] == 1
    assert [s["kind"] for s in ev["submits"]] == ["unanimous", "unanimous", "escalated"]
    assert ev["wrong"] == 2 and L.c["strong_calls"] == 1 and L.c["esc_wrong_consistent"] == 1
    ens = L.stores.ensemble("t")
    assert ens and ens[0]["origin"] == "escalated" and ens[0]["program"] == REV      # only the verified program
    assert all(m["program"] == REV for m in ens)
    assert L.stores.negs("t") == []                      # solved: the wrong answers are implied by the confirmed pair


def test_split_cap_trigger():
    # the weak members split 3 : 2 and two bought examples do not close it: escalate instead of buying a third
    L = make(lambda n: IDENT if n % 2 == 0 else ROT, lambda n: REV)
    ev, charge, ok = play(L)
    assert ok and ev["esc_trigger"] == "split" and ev["splits"] == 2
    assert ev["bought"] == 4 and ev["wrong"] == 0 and charge == 4          # 2 to start + 2 for the split, no third
    assert [s["kind"] for s in ev["submits"]] == ["escalated"]


def test_without_strong_proposer_nothing_changes():
    # no strong proposer (the reset reference): the split is bought out to the purchase limit as before
    L = make(lambda n: IDENT if n % 2 == 0 else ROT, None)
    ev, charge, ok = play(L)
    assert ev["esc_trigger"] is None and ev["esc_used"] == 0 and ev["bought"] == 5 and not ok


def test_no_program_trigger_still_fires():
    BAD = "def transform(grid):\n    return [[0]]"
    L = make(lambda n: BAD, lambda n: REV)
    ev, charge, ok = play(L)
    assert ok and ev["esc_trigger"] == "no_program" and ev["calls"] == 10 and ev["submits"][0]["kind"] == "escalated"


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
