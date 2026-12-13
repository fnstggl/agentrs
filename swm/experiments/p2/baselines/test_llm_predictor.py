"""The criterion-B LLM-without-WM baseline, with a scripted fake chat client (no network, no spend).

Run: cd swm && /home/user/swm_ext/venvs/swm/bin/python -m pytest -q experiments/p2/baselines
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[3] / "src"))

import llm_predictor as L  # noqa: E402
from swm2.wm.records import Transition  # noqa: E402
from swm2.wm.tests.toyenv import ToyShop  # noqa: E402


class ScriptedChat:
    """Says what the most frequent value for this action in the shown history is, with p=0.7, and 'ok' if none."""

    def __init__(self, reply: str | None = None):
        self.reply = reply
        self.prompts: list[str] = []

    def __call__(self, messages):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if self.reply is not None:
            return self.reply
        targets = prompt.rsplit("Predict the fields: ", 1)[1].split(", ")
        out = {}
        vocab = prompt.split("VALUES EACH REQUESTED FIELD HAS TAKEN SO FAR")[1].split("RECENT TOOL CALLS")[0]
        for t in targets:
            line = next((x for x in vocab.splitlines() if x.startswith(t + ": ")), "")
            first = line[len(t) + 2:].split(": ")[0] if line and "(none yet)" not in line else '"ok"'
            out[t] = [[json.loads(first), 0.7]]
        return "Here you go:\n" + json.dumps(out)


def _stream():
    trs = ToyShop().stream(40, seed=3)
    secret = Transition(id="q-secret", episode="eq", step=0, action="refund", args={"order_id": "O-9", "amount": 5.0},
                        pre={"order.order_id": "O-9", "order.status": "delivered", "order.total": 100.0, "#order": 1},
                        outcome={"status": "err:UNIQUE-SECRET-OUTCOME", "reward": 0.0}, t=99.0)
    return trs + [secret]


def test_prompt_has_only_visible_fields_and_bounded_context():
    trs = _stream()
    chat = ScriptedChat()
    p = L.LLMOutcomePredictor(chat, context_chars=3000)
    i = len(trs) - 1
    dist = p.predict(L.visible_history(trs, i), trs[i], L.query_targets(trs[i]))
    prompt = chat.prompts[-1]
    assert "UNIQUE-SECRET-OUTCOME" not in prompt  # the query's outcome is never shown
    hist = prompt.split("RECENT TOOL CALLS")[1].split("NEW CALL:")[0]
    assert len(hist) <= 3000 + 200
    assert "O-9" in prompt.split("NEW CALL:")[1]  # the query's own args and state are shown
    assert dist["status"] and p.calls == 1 and p.parse_failures == 0
    # reward of the query's own episode is hidden in the history; finished episodes' rewards are visible
    h = L.visible_history(trs, 3)
    assert "reward" not in h[2][1] and all("reward" not in oc for tr, oc in h if tr.episode == trs[3].episode)


def test_parse_and_scoring_conventions():
    p = L.LLMOutcomePredictor(ScriptedChat())
    d = p.parse('noise {"status": [["ok", 0.6], ["err:x", 0.3]], "effect:order.status": {"refunded": 2, "x": 2}}',
                ["status", "effect:order.status", "missing"])
    assert abs(sum(d["status"].values()) - 0.9) < 1e-9 and abs(sum(d["effect:order.status"].values()) - 1) < 1e-9
    assert d["missing"] == {}
    assert abs(L.p_of(d["status"], "ok") - 0.6) < 1e-9
    assert abs(L.p_of(d["status"], "err:never seen") - 0.1) < 1e-9  # unlisted remainder
    assert L.p_of({}, "ok") == L.FLOOR and L.p_of(None, "ok") == L.FLOOR
    assert L.p_of({'"5"': 1.0}, 5) == 1.0  # a quoted number still matches
    assert p.parse("not json", ["status"]) is None
    e = L.slot_entry(d["status"], "ok")
    assert e["hit"] and e["has"] and e["conf"] == 0.6


def test_compare_scores_every_predictor_on_the_same_slots():
    trs = ToyShop().stream(60, seed=5)
    sample = L.sample_indices(trs, per_stratum=6, seed=1, min_pos=20)
    assert sample["_population"]["write"] > 0 and len(sample["write"]) == 6
    cmp = L.compare(trs, L.LLMOutcomePredictor(ScriptedChat()), sample)
    rows = cmp["rows"]
    assert rows and all({"wm", "llm", "freq_sig"} <= set(r) for r in rows)
    assert {r["stratum"] for r in rows} == {"write", "read"}
    s = L.summarize(cmp)
    assert s["overall"]["llm"]["n"] == s["overall"]["wm"]["n"] == len(rows)
    for k in ("llm_minus_wm", "freq_sig_minus_wm", "llm_minus_freq_sig"):
        ci = s["paired"][k]["logloss"]["ci95"]
        assert ci[0] <= s["paired"][k]["logloss"]["diff"] <= ci[1]
    assert set(s["population_weighted"]) >= {"wm", "llm"}


def test_unparseable_replies_are_counted_and_scored_at_the_floor():
    trs = ToyShop().stream(30, seed=6)
    sample = {"write": [41, 43], "read": [], "_population": {"write": 2, "read": 0}}
    cmp = L.compare(trs, L.LLMOutcomePredictor(ScriptedChat(reply="I think it will work.")), sample)
    assert cmp["parse_failures"] == 2
    assert all(r["llm"]["p_obs"] == L.FLOOR and not r["llm"]["has"] for r in cmp["rows"])


def test_budget_stop_ends_the_run_cleanly():
    trs = ToyShop().stream(30, seed=6)

    def broke(messages):
        raise L.BudgetStop("spend guard")

    cmp = L.compare(trs, L.LLMOutcomePredictor(broke), {"write": [41], "read": [], "_population": {}})
    assert cmp["stopped"] == "spend guard" and cmp["rows"] == []
