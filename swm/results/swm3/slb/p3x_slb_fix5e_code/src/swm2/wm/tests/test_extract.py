"""Transition extraction: agent-visible fields only, observable-state tracking, allowed scenarios only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from swm2.wm.extract_slb import (ALLOWED_SCENARIOS, discover_runs, episodes_from_rows, extract, load_parse_record,
                                 transitions_from_episode)
from swm2.wm.features import EpisodeState, classify_obs, mask_text

REPO = Path(__file__).resolve().parents[4]

RECORD = """INSTRUCTION: Current timestamp: 17

Review the pending case for customer X.

[step 1]
  replied: I will look at the case first.
  action: get_case_details({"case_id": "TXN-1001"})
  observation: {"case_id": "TXN-1001", "kind": "card_transaction", "account_id": "ACC-7", "merchant_id": "MER-3", "amount": 612.5, "status": "pending"}

[step 2]
  action: get_account_details({"account_id": "ACC-7"})
  observation: {"account_id": "ACC-7", "standing": "good", "credit_limit": 2000, "opened": "2019-02"}

[step 3]
  action: get_merchant_details({"merchant_id": "MER-3"})
  observation: Error: merchant MER-3 not found (code 404)

[step 4]
  action: deny_case({"case_id": "TXN-1001", "reason": "risk"})
  observation: Case TXN-1001 denied (risk)

[step 5]
  action: get_case_details({"case_id": "TXN-1001"})
  observation: {"case_id": "TXN-1001", "kind": "card_transaction", "account_id": "ACC-7", "merchant_id": "MER-3", "amount": 612.5, "status": "denied"}

[step 6]
  action: finish({})

Score: 0/100."""


def _row(**hidden):
    row = {"scenario": "banking_l1", "method": "m", "phase": "serving", "timestamp": 17, "instruction": "Review",
           "record": RECORD, "reward": 0.0}
    row.update(hidden)
    return row


def _write(path: Path, rows, scenario="banking_l1"):
    with path.open("w") as f:
        f.write(json.dumps({"config": {"scenario": scenario}}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def test_parse_and_transitions_from_record(tmp_path):
    parse, how = load_parse_record()
    assert "swm.adapters.servelearn" in how
    eps = episodes_from_rows(_write(tmp_path / "rows.jsonl", [_row()]), "run", "banking_l1")
    assert len(eps) == 1 and eps[0].reward == 0.0 and eps[0].t == 17
    trs = transitions_from_episode(eps[0], parse)
    assert [t.action for t in trs] == ["get_case_details", "get_account_details", "get_merchant_details",
                                       "deny_case", "get_case_details", "finish"]
    assert trs[0].pre == {}  # nothing observed yet
    assert trs[1].pre["case.amount"] == 612.5 and trs[1].pre["#case"] == 1
    assert trs[2].outcome["status"].startswith("err:Error: merchant <ID> not found")
    dec = trs[3]
    assert dec.outcome["reward"] == 0.0 and dec.source["decision"]  # feedback lands on the last write
    assert dec.outcome["effect:case.status"] == "denied"  # revealed by the re-read, attributed to the write
    assert dec.pre["account.opened#day"] > 0 and dec.args == {"case_id": "TXN-1001", "reason": "risk"}
    assert "reward" not in trs[4].outcome and trs[5].outcome == {}


def test_hidden_fields_never_reach_transitions(tmp_path):
    parse, _ = load_parse_record()
    clean = extract(_write(tmp_path / "a.jsonl", [_row()]), "run", "banking_l1", parse)
    poisoned_row = _row(task_id="SECRET-TASK", family="SECRET-FAMILY", slice="SECRET-SLICE",
                        category="SECRET-CAT", tier="SECRET-TIER", answer_detail={"rule": "SECRET-RULE"},
                        trace=[{"reasoning": "SECRET-TRACE"}], judge_tokens=123)
    poisoned = extract(_write(tmp_path / "b.jsonl", [poisoned_row]), "run", "banking_l1", parse)
    a = [t.to_dict() for t in clean]
    b = [t.to_dict() for t in poisoned]
    for x in a + b:
        x["source"].pop("file")
    assert a == b
    assert "SECRET" not in json.dumps(b)


def test_only_serving_and_allowed_scenarios(tmp_path):
    rows = [_row(), _row(phase="test", timestamp=18)]
    eps = episodes_from_rows(_write(tmp_path / "r.jsonl", rows), "run", "banking_l1")
    assert len(eps) == 1  # test-phase episodes give the learner nothing
    with pytest.raises(ValueError):
        episodes_from_rows(tmp_path / "r.jsonl", "run", "banking_l3")  # not a development scenario
    bad = _write(tmp_path / "x.jsonl", [_row(scenario="retail_l2")], scenario="retail_l2")
    with pytest.raises(ValueError):
        episodes_from_rows(bad, "run", "banking_l1")  # rows of a held-out scenario are refused, not skipped
    assert set(ALLOWED_SCENARIOS) == {"banking_l1", "banking_l2", "retail_l1"}


def test_episode_state_tracks_entities_effects_and_arg_dereference():
    st = EpisodeState(t=1)
    st.observe("get_order_details", {"order_id": "#W1"},
               json.dumps({"order_id": "#W1", "status": "delivered", "items": [{"item_id": "I-9", "price": 30.0}],
                           "payment_history": [{"amount": 30.0}]}))
    q = st.query("return_delivered_order_items", {"order_id": "#W1", "item_ids": ["I-9"]})
    assert q.pre["order.status"] == "delivered" and q.pre["order.items#len"] == 1
    assert q.pre["arg.item_ids.price"] == 30.0  # the argument names an observed object
    assert q.view["args.order_id#prefix"] == "#W"
    eff = st.observe("return_delivered_order_items", {"order_id": "#W1"},
                     json.dumps({"order_id": "#W1", "status": "return requested",
                                 "items": [{"item_id": "I-9", "price": 30.0}],
                                 "payment_history": [{"amount": 30.0}, {"amount": -30.0}]}))
    assert eff == {"effect:order.status": "return requested", "effect:order.payment_history#len": "+1"}


def test_observation_classification():
    assert classify_obs("Error: case not found")[0] == "err:Error: case not found"
    assert classify_obs('{"error": "bad id 77"}')[:2] == ("err:bad id <N>", "obj{error}")
    assert classify_obs('{"a": 1, "b": 2}')[:2] == ("ok", "obj{a,b}")
    assert classify_obs("[1, 2]")[1] == "list"
    assert mask_text("Case TXN-12 escalated over $1,200.50") == "Case <ID> escalated over <N>"


@pytest.mark.skipif(not (REPO / "results" / "slb").exists(), reason="recorded ServeLearnBench runs not present")
def test_real_dev_runs_smoke():
    """Extractor on recorded development runs: transitions exist, no hidden row field leaks into them."""
    parse, _ = load_parse_record()
    runs = dict(discover_runs(REPO / "results", "banking_l1"))
    assert runs and not any("oracle" in r for r in runs)
    name = "slb_b1eq_swm_s0" if "slb_b1eq_swm_s0" in runs else sorted(runs)[0]
    path = runs[name]
    trs = extract(path, name, "banking_l1", parse)[:400]
    assert trs and any("reward" in t.outcome for t in trs)
    hidden_vals = set()
    with open(path) as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if i == 0 or row.get("phase") != "serving":
                continue
            for k in ("task_id", "family", "slice", "category"):
                if isinstance(row.get(k), str) and len(row[k]) >= 6:
                    hidden_vals.add(row[k])
            if len(hidden_vals) > 50:
                break
    blob = json.dumps([{"pre": t.pre, "args": t.args, "outcome": t.outcome} for t in trs])
    assert not [v for v in hidden_vals if f'"{v}"' in blob]
