"""The session's single hard cap and its group sub-caps (swm2.carc.budget): refusals before any call, reservations
released, and the model-identity check."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest


def make(tmp_path, cap=1.0):
    from swm2.carc.budget import SessionBudget
    (tmp_path / "cap.json").write_text(json.dumps({"cap_usd": cap}))
    return SessionBudget(tmp_path)


def test_total_and_group_caps(tmp_path):
    from swm.llm import BudgetExceeded
    b = make(tmp_path)
    with b.ledger.open("a") as f:
        f.write(json.dumps({"run_id": "g_a", "cost_usd": 0.5}) + "\n" + json.dumps({"run_id": "h", "cost_usd": 0.2}) + "\n")
    with b.reserve(0.1, "g_b:x", "g_", 0.7):
        with pytest.raises(BudgetExceeded):
            with b.reserve(0.15, "g_c:x", "g_", 0.7):
                pass
        with pytest.raises(BudgetExceeded):
            with b.reserve(0.25, "z:x"):
                pass
        with b.reserve(0.15, "z:x"):
            assert b.status()["open"] == 2
    assert b.status() == {"cap": 1.0, "spent": 0.7, "reserved": 0, "open": 0}


class Inner:
    model, run_id = "claude-haiku-5-5", "r"

    def __init__(self, served):
        self.served = served

    def chat(self, messages, **kw):
        return NS(text="x", raw={"model": self.served, "choices": [{"finish_reason": "end_turn"}]},
                  usage=NS(prompt_tokens=1, completion_tokens=1, cost_usd=0.0))


def test_model_substitution_is_refused(tmp_path):
    from swm2.carc.budget import GuardedChat, ModelMismatch
    b = make(tmp_path)
    assert GuardedChat(Inner("claude-haiku-5-5"), b).chat([], max_tokens=10).text == "x"
    with pytest.raises(ModelMismatch):
        GuardedChat(Inner("claude-opus-5-5"), b).chat([], max_tokens=10)
