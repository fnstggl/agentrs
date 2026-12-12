"""Consolidation v2 on controlled synthetic experience streams. Every test names the mechanism it depends on in
``MUTATIONS`` (test_mutations.py re-runs it with that mechanism switched off and requires it to fail)."""
from __future__ import annotations

import hashlib
import json

import pytest

from cs_helpers import conflicting_live_pairs, experience, layers, live_ids, ops, served_ids
from swm2.consolidation import (ABS_PAYLOAD, ConsolidationConfig, EvidenceStore, active_set, as_of, layer_of,
                                quarantined, restore_entry, rollback)
from swm2.consolidation.synth import Stream
from swm2.knowledge.schema import Scope

# test name -> the mechanism without which it must fail
MUTATIONS = {
    "test_duplicates_become_one_active_representation_with_evidence_retained": "dedup",
    "test_two_procedures_with_common_sub_pattern_get_a_parameterized_parent_and_stay": "experience_parent",
    "test_similar_wording_but_different_behaviour_is_not_merged": "behaviour_veto",
    "test_exception_to_a_general_rule_keeps_the_rule_with_an_explicit_condition": "condition_feature",
    "test_temporally_changing_fact_is_versioned_and_the_past_stays_answerable": "drift",
    "test_contradiction_confined_to_scopes_gives_scoped_entries": "condition_scope",
    "test_single_outlier_lowers_confidence_only": "outlier",
    "test_uncertain_evidence_is_never_promoted": "promotion_guard",
    "test_quarantine_keeps_the_entry_on_disk_and_out_of_serving": "quarantine",
    "test_quarantined_entry_is_restored_when_evidence_recovers": "restore",
    "test_regression_gate_blocks_a_harmful_merge": "retention_gate",
    "test_rollback_restores_the_exact_prior_active_set": "rollback",
    "test_rollback_after_later_commits_reverts_only_the_run": "rollback",
    "test_provenance_every_abstraction_resolves_to_real_episodes": "provenance",
    "test_briefing_separates_settled_from_provisional_and_hides_quarantine": "briefing_layers",
    "test_generalization_is_validated_on_held_out_episodes": "generalize",
    "test_contradictory_entries_without_deciding_evidence_are_not_both_active": "pair_conflicts",
}


# ------------------------------------------------------------------------------------------------ duplicates
def test_duplicates_become_one_active_representation_with_evidence_retained(tmp_path):
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/orders", "ok")], instruction="list the open orders") for _ in range(3)]
    for n, ev in enumerate(evs):
        s.entry(f"f-orders-{n}", "Listing open orders returns the order ids and totals for the shop", evidence=[f"{ev}:0"])
    s.entry("f-other", "Refunds above the limit need a manager approval", evidence=[f"{evs[0]}:0"])
    rep = s.run()
    live = [i for i in live_ids(s) if i.startswith("f-orders")]
    assert len(live) == 1 and ops(rep, "deduplicate")
    keep = s.get(live[0])
    assert set(keep.evidence_for) == {f"{ev}:0" for ev in evs}  # evidence of all three retained
    assert sorted(keep.link("merged_from")) == sorted(f"f-orders-{n}" for n in range(3) if f"f-orders-{n}" != keep.id)
    for n in range(3):
        e = s.get(f"f-orders-{n}")
        if e.id != keep.id:  # still on disk, pointing at the representative, with its own evidence
            assert e.status == "retired" and e.superseded_by == keep.id and e.evidence_for == [f"{evs[n]}:0"]
    assert keep.status == "confirmed" and keep.confidence == pytest.approx(0.8)  # 3 distinct episodes: (3+1)/(3+2)
    assert "f-other" in live_ids(s)


def test_similar_wording_but_different_behaviour_is_not_merged(tmp_path):
    s = Stream(tmp_path)
    a = [s.episode([("post_orders/cancel", "ok")]) for _ in range(2)]
    b = [s.episode([("post_billing/void", "ok")]) for _ in range(2)]
    text = "Closing a customer order needs the order id and a reason code and returns the closed order"
    s.entry("f-close-a", text, evidence=[f"{x}:0" for x in a])
    s.entry("f-close-b", text + " record", evidence=[f"{x}:0" for x in b])
    # two procedures made of the same actions in a different order: no common sub-pattern, no parent
    p = experience(s, "ship", ["get_shop/order", "post_shop/label", "post_shop/ship"], a)
    q = experience(s, "return", ["post_shop/ship", "post_shop/label", "get_shop/order"], b)
    rep = s.run()
    assert {"f-close-a", "f-close-b"} <= set(live_ids(s))
    veto = ops(rep, "merge_vetoed")
    assert veto and veto[0]["reason"] == "behaviour_differs" and not ops(rep, "deduplicate")
    assert not s.get(p.id).link("parent") and not s.get(q.id).link("parent")
    assert [x for x in rep["abstractions"]["proposals"] if x["outcome"] == "rejected"
            and x["reason"] == "no_common_sub_pattern"]


# ------------------------------------------------------------------------------------------------ procedures
def test_two_procedures_with_common_sub_pattern_get_a_parameterized_parent_and_stay(tmp_path):
    s = Stream(tmp_path)
    common = [("get_crm/lead", "ok"), ("post_mail/send", "ok"), ("patch_crm/lead", "ok")]
    e1 = [s.episode(common + [("post_chat/notify", "ok")]) for _ in range(2)]
    e2 = [s.episode([("get_sheet/policy", "ok")] + common) for _ in range(2)]
    held_out = [s.episode(common) for _ in range(3)]  # not a source of either procedure: validation episodes
    p1 = experience(s, "outreach", [k for k, _ in common] + ["post_chat/notify"], e1,
                    args=[{"id": "<id_1>"}, {"template": "intro"}, {"status": "Contacted"}, {}])
    p2 = experience(s, "follow-up", ["get_sheet/policy"] + [k for k, _ in common], e2,
                    args=[{}, {"id": "<id_1>"}, {"template": "reminder"}, {"status": "Contacted"}])
    rep = s.run()
    parents = [s.get(i) for i in s.repo.view.ids(("example",)) if s.get(i).payload_type == ABS_PAYLOAD]
    assert len(parents) == 1
    par = parents[0]
    assert [st["key"] for st in par.payload["pattern"]] == [k for k, _ in common]
    assert par.payload["level_name"] == "workflow" and par.meta["swm3"]["level"] == {"index": 2, "name": "workflow"}
    # the variable element became a slot; the constant stayed a constant
    assert par.payload["pattern"][1]["args"]["template"] == "<var_1>"
    assert par.payload["pattern"][2]["args"]["status"] == "Contacted"
    assert sorted(json.loads(v) for v in par.payload["variables"][0]["values"]) == ["intro", "reminder"]
    # children kept, one level below, linked both ways
    for c in (p1, p2):
        kid = s.get(c.id)
        assert kid.status != "retired" and kid.link("parent") == [par.id]
        assert kid.meta["swm3"]["level"]["name"] == "parameterized_procedure"
    assert sorted(par.link("children")) == sorted([p1.id, p2.id])
    assert set(e1 + e2) <= set(par.evidence_for) and par.payload["support"] == 7
    assert par.status == "confirmed" and par.meta["swm3"]["abstraction"]["validation"]["held_out_hold"] == len(held_out)
    assert rep["abstractions"]["promoted"] == 1


# ------------------------------------------------------------------------------------------------ exceptions
def test_exception_to_a_general_rule_keeps_the_rule_with_an_explicit_condition(tmp_path):
    s = Stream(tmp_path)
    evs = []
    for n in range(12):
        cur = "jpy" if n % 4 == 3 else ("usd" if n % 2 else "eur")
        evs.append(s.episode([("post_pay/charge", "err:unsupported" if cur == "jpy" else "ok", {"currency": cur})],
                             instruction="charge the card"))
    s.entry("r-charge", "Charging a card through the payment endpoint succeeds", kind="rule", status="confirmed",
            evidence=[f"{evs[0]}:0", f"{evs[1]}:0"], claim=("post_pay/charge", "ok"))
    rep = s.run()
    rule = s.get("r-charge")
    assert rule.status == "confirmed" and rule.scope.where_not == {"arg.currency": ["jpy"]}  # kept, with a condition
    sp = ops(rep, "specialize")[0]
    assert sp["decision"] == "missing_condition" and sp["feature"] == "arg.currency" and sp["values"] == ["jpy"]
    exc = s.get(rule.link("exceptions")[0])
    assert exc.scope.where == {"arg.currency": ["jpy"]} and exc.link("parent") == ["r-charge"]
    assert exc.meta["swm3"]["claim"] == {"key": "post_pay/charge", "outcome": "err:unsupported"}
    assert exc.status == "confirmed" and len(exc.evidence_for) == 3  # 3 distinct jpy episodes
    assert rule.evidence_against == [] and rule.meta["swm3"]["stats"]["contradicting_episodes"] == 0
    assert rule.confidence > 0.85 and not conflicting_live_pairs(s)
    assert rep["contradictions"]["by_resolution"] == {"scoped": 1}


def test_contradiction_confined_to_scopes_gives_scoped_entries(tmp_path):
    s = Stream(tmp_path)
    off, on = [], []
    for n in range(8):  # interleaved in time: two workspaces, opposite behaviour
        if n % 2:
            on.append(s.episode([("post_slack/chat", "ok")], scope="ab/sales/ws2"))
        else:
            off.append(s.episode([("post_slack/chat", "err:401")], scope="ab/sales/ws1"))
    s.entry("f-slack-off", "Slack is unconnected: posting a message fails with 401", scope="ab/sales",
            evidence=[f"{off[0]}:0"], claim=("post_slack/chat", "err:401"))
    s.entry("f-slack-on", "Slack is connected: posting a message works", scope="ab/sales",
            evidence=[f"{on[0]}:0"], claim=("post_slack/chat", "ok"))
    s.flush()
    assert conflicting_live_pairs(s) == [("f-slack-off", "f-slack-on")]  # two environment-wide contradictory actives
    rep = s.run()
    assert s.get("f-slack-off").scope.paths == ["ab/sales/ws1"] and s.get("f-slack-on").scope.paths == ["ab/sales/ws2"]
    assert not conflicting_live_pairs(s)
    assert {o["decision"] for o in ops(rep, "specialize")} == {"overgeneralized"}
    assert s.get("f-slack-off").status == "confirmed" and s.get("f-slack-on").status == "confirmed"
    # served per workspace: only the entry that holds there
    assert "f-slack-on" not in served_ids(s, "slack posting message", scope="ab/sales/ws1")
    assert "f-slack-off" not in served_ids(s, "slack posting message", scope="ab/sales/ws2")


# ------------------------------------------------------------------------------------------------ time
def test_temporally_changing_fact_is_versioned_and_the_past_stays_answerable(tmp_path):
    s = Stream(tmp_path)
    old = [s.episode([("get_policy/refund_limit", "value:500"), ("post_shop/refund", "ok")],
                     instruction="what is the refund limit") for _ in range(5)]
    s.entry("f-limit", "The refund limit is 500", status="confirmed", evidence=[f"{old[0]}:0", f"{old[1]}:0"],
            claim=("get_policy/refund_limit", "value:500"), t=1)
    s.entry("f-dependent", "Refunds below the limit can be approved without a manager", evidence=[f"{old[2]}:1"],
            links={"related": ["f-limit"]})
    new = [s.episode([("get_policy/refund_limit", "value:1000")], instruction="what is the refund limit") for _ in range(4)]
    rep = s.run()
    was = s.get("f-limit")
    assert was.status == "retired" and layer_of(was) == "history" and was.valid_to_t == 5 and was.valid_from_t == 0
    now = s.get(was.superseded_by)
    assert now.status == "confirmed" and now.valid_from_t == 5 and now.link("supersedes") == ["f-limit"]
    assert now.meta["swm3"]["claim"] == {"key": "get_policy/refund_limit", "outcome": "value:1000"}
    assert now.drift[0].t == 5 and now.drift[0].before == "f-limit"
    # only the current version is active / served
    assert "f-limit" not in live_ids(s) and now.id in served_ids(s, "refund limit")
    assert "f-limit" not in served_ids(s, "refund limit")
    # a question about a past time is answered from history
    v = s.repo.view
    assert [e.id for e in as_of(v, 2, key="get_policy/refund_limit")] == ["f-limit"]
    assert [e.id for e in as_of(v, 7, key="get_policy/refund_limit")] == [now.id]
    assert [e.id for e in as_of(v, 2, query="refund limit") if e.id in ("f-limit", now.id)] == ["f-limit"]
    assert [h["id"] for h in v.history(now.id) if h["rel"] == "supersedes"] == ["f-limit"]
    assert rep["contradictions"]["by_resolution"] == {"versioned": 1}
    # the dependent of the changed entry is flagged for revalidation
    assert s.get("f-dependent").meta["swm3"]["revalidate"]["because"] == ["f-limit"]
    assert [x for x in rep["learning_targets"] if x["type"] == "revalidate" and "f-dependent" in x["entries"]]


# ------------------------------------------------------------------------------------------------ noise
def _stable_stream(tmp_path, outlier: bool):
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/stock", "err:timeout" if (outlier and n == 4) else "ok")]) for n in range(9)]
    s.entry("f-stock", "The stock lookup returns the available quantity", status="confirmed",
            evidence=[f"{evs[0]}:0", f"{evs[1]}:0"], claim=("get_shop/stock", "ok"))
    return s, s.run()


def test_single_outlier_lowers_confidence_only(tmp_path):
    clean, _ = _stable_stream(tmp_path / "clean", outlier=False)
    s, rep = _stable_stream(tmp_path / "noisy", outlier=True)
    e, ref = s.get("f-stock"), clean.get("f-stock")
    assert e.status == "confirmed" and layer_of(e) == "A"  # not demoted, not quarantined
    assert e.scope == ref.scope == Scope(paths=["shop"]) and e.valid_to_t is None and e.superseded_by is None
    assert e.confidence < ref.confidence and e.confidence == pytest.approx(9 / 11, abs=1e-3)  # (8+1)/(8+1+2)
    assert ref.confidence == pytest.approx(10 / 11, abs=1e-3)
    assert len(e.evidence_against) == 1 and ops(rep, "evidence_conflict")[0]["decision"] == "unreliable_observation"
    assert rep["contradictions"]["by_resolution"] == {"confidence_only": 1}
    assert not quarantined(s.repo.view) and live_ids(s) == ["f-stock"]


def test_uncertain_evidence_is_never_promoted(tmp_path):
    s = Stream(tmp_path)
    one = s.episode([("get_a/x", "ok")] * 5)  # one episode, five mentions
    two = [s.episode([("get_b/x", "ok")]) for _ in range(2)]
    bad = s.episode([("get_b/y", "ok")])
    s.entry("f-one-episode", "Alpha lookups return the record", evidence=[f"{one}:{i}" for i in range(5)])
    s.entry("f-contested", "Beta lookups return the record", evidence=[f"{x}:0" for x in two], against=[f"{bad}:0"])
    s.entry("f-unresolved", "Gamma lookups return the record", evidence=["syn:ep9001:0", "syn:ep9002:0"])
    s.entry("f-none", "Delta lookups return the record")
    s.entry("f-two-episodes", "Epsilon lookups return the list", evidence=[f"{x}:0" for x in two])
    rep = s.run()
    assert rep["status"] == "committed"
    for i in ("f-one-episode", "f-contested", "f-unresolved", "f-none"):
        assert s.get(i).status == "hypothesis", i
    assert s.get("f-one-episode").meta["swm3"]["stats"]["support_episodes"] == 1  # episodes, not mentions
    assert s.get("f-one-episode").confidence == pytest.approx(0.5)  # (1+1)/(1+2) * 0.75
    assert s.get("f-unresolved").meta["swm3"]["stats"] | {"support": []} == \
        s.get("f-unresolved").meta["swm3"]["stats"] | {"support": []}
    assert s.get("f-unresolved").meta["swm3"]["stats"]["support_episodes"] == 0
    assert s.get("f-unresolved").meta["swm3"]["stats"]["unresolved_evidence"] == 2
    assert s.get("f-two-episodes").status == "confirmed"  # the control: two distinct real episodes, nothing against
    assert [o["id"] for o in ops(rep, "promote")] == ["f-two-episodes"]
    kinds = {x["entries"][0] for x in rep["learning_targets"] if x["type"] == "confirm"}
    assert "f-one-episode" in kinds


# ------------------------------------------------------------------------------------------------ quarantine
def _contested(tmp_path, score=0.5):
    s = Stream(tmp_path)
    # (score < 1: no past SUCCESS needed the entry, so no retention probe protects it -- see
    #  test_an_entry_a_past_success_needed_is_not_quarantined for the protected case)
    a = s.episode([("get_shop/tax", "value:7")], instruction="what tax rate applies", score=score)
    b = s.episode([("get_shop/tax", "value:9")], instruction="what tax rate applies", score=score)
    s.entry("f-tax", "The tax rate lookup gives 7 percent", evidence=[f"{a}:0"], claim=("get_shop/tax", "value:7"))
    return s, s.run()


def test_quarantine_keeps_the_entry_on_disk_and_out_of_serving(tmp_path):
    s, rep = _contested(tmp_path)
    e = s.get("f-tax")
    assert layer_of(e) == "Q" and quarantined(s.repo.view) == ["f-tax"]
    q = e.meta["swm3"]["quarantine"]
    assert q["reason"] == "low_confidence" and q["prior_status"] == "hypothesis" and e.confidence == pytest.approx(0.375)
    assert (s.repo.root / "entries" / "fact" / "f-tax.md").is_file()  # kept on disk
    assert "f-tax" not in served_ids(s, "tax rate") and "f-tax" not in s.repo.package(task="tax rate", scope="shop").text
    assert [x for x in rep["learning_targets"] if x["type"] == "retest" and x["key"] == "get_shop/tax"
            and "re-test operation get_shop/tax under scope shop" in x["ask"]]
    restored = restore_entry(s.repo, "f-tax", reason="operator")  # restorable by hand
    assert restored.status == "hypothesis" and layer_of(restored) == "H" and "f-tax" in served_ids(s, "tax rate")
    assert restored.meta["swm3"]["restored"]["from"]["reason"] == "low_confidence"


def test_quarantined_entry_is_restored_when_evidence_recovers(tmp_path):
    s, _ = _contested(tmp_path)
    assert layer_of(s.get("f-tax")) == "Q"
    for _ in range(4):
        s.episode([("get_shop/tax", "value:7")], instruction="what tax rate applies")
    rep = s.run()
    e = s.get("f-tax")
    assert layer_of(e) == "H" and e.status == "hypothesis" and ops(rep, "restore")[0]["id"] == "f-tax"
    assert e.confidence == pytest.approx(6 / 8) and "quarantine" not in e.meta["swm3"]
    rep = s.run()  # and it re-earns A through the ordinary check only when nothing contradicts it: it does not
    assert s.get("f-tax").status == "hypothesis"


def test_contradictory_entries_without_deciding_evidence_are_not_both_active(tmp_path):
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/home", "ok")]) for _ in range(4)]
    s.entry("f-fee-a", "The delivery fee for a standard parcel is 5 euros", evidence=[f"{evs[0]}:0", f"{evs[1]}:0"],
            claim=("get_shop/fee", "value:5"))
    s.entry("f-fee-b", "The delivery fee for a standard parcel is 8 euros", evidence=[f"{evs[2]}:0", f"{evs[3]}:0"],
            claim=("get_shop/fee", "value:8"))
    rep = s.run()
    assert sorted(quarantined(s.repo.view)) == ["f-fee-a", "f-fee-b"] and not conflicting_live_pairs(s)
    assert s.get("f-fee-a").meta["swm3"]["quarantine"]["conflict_with"] == ["f-fee-b"]
    assert rep["contradictions"]["by_resolution"] == {"quarantined": 1}
    assert rep["learning_targets"][0]["type"] == "retest" and rep["learning_targets"][0]["rank"] == 1
    rep2 = s.run()  # stays put: nothing new was observed
    assert rep2["status"] == "no_change"


# ------------------------------------------------------------------------------------------------ regression gate
def _merge_stream(tmp_path, task):
    s = Stream(tmp_path)
    evs = [s.episode([("get_bank/disputes", "ok"), ("get_bank/home", "ok")]) for _ in range(3)]
    s.entry("f-dispute-a", "Card disputes are listed with their amount and status by the bank endpoint",
            evidence=[f"{evs[0]}:0", f"{evs[1]}:0"])
    s.entry("f-dispute-b", "Card disputes are listed with their amounts and status by the bank endpoints",
            evidence=[f"{evs[2]}:0"],
            body="Chargeback evidence deadline: answer a chargeback within seven days or the dispute is lost.")
    for n, text in enumerate(("Chargeback letters are stored in the document archive",
                              "A deadline reminder is mailed to the merchant every Monday",
                              "Evidence photos must be smaller than five megabytes")):
        s.entry(f"f-distractor-{n}", text, evidence=[f"{evs[n]}:1"])
    s.flush()
    served = served_ids(s, task, k=3)
    assert "f-dispute-b" in served
    # a past successful episode that was served f-dispute-b and did what it says
    s.episode([("get_bank/disputes", "ok")], instruction=task, served=["f-dispute-b"], score=1.0)
    return s, task


def test_regression_gate_blocks_a_harmful_merge(tmp_path):
    s, task = _merge_stream(tmp_path, "answer the chargeback before the evidence deadline")
    assert "f-dispute-a" not in served_ids(s, task, k=3)  # only the duplicate's body speaks of chargebacks
    rep = s.run(ConsolidationConfig(retention_k=3))
    blocked = ops(rep, "merge_blocked")
    assert blocked and blocked[0]["reason"] == "retention_regression" and blocked[0]["lost"][0]["need"] == "f-dispute-b"
    assert {"f-dispute-a", "f-dispute-b"} <= set(live_ids(s))  # the previous version is kept
    assert "f-dispute-b" in served_ids(s, task, k=3)
    assert rep["retention"]["probes"] >= 1 and rep["retention"]["lost"] == [] and rep["retention"]["retention"] == 1.0


def test_harmless_merge_passes_the_gate(tmp_path):
    s, task = _merge_stream(tmp_path, "list the card disputes with their status")  # both duplicates answer this
    rep = s.run(ConsolidationConfig(retention_k=3))
    assert ops(rep, "deduplicate") and not ops(rep, "merge_blocked")
    assert s.get("f-dispute-b").superseded_by == "f-dispute-a" and rep["retention"]["probes"] >= 1
    assert rep["retention"]["lost"] == [] and "f-dispute-a" in served_ids(s, task, k=3)


# ------------------------------------------------------------------------------------------------ rollback
def _busy(tmp_path):
    s = Stream(tmp_path)
    old = [s.episode([("get_policy/limit", "value:1"), ("get_shop/catalogue", "ok")], instruction="limit") for _ in range(4)]
    new = [s.episode([("get_policy/limit", "value:2"), ("get_shop/catalogue", "ok")], instruction="limit") for _ in range(4)]
    s.entry("f-limit", "The limit is one", status="confirmed", evidence=[f"{old[0]}:0", f"{old[1]}:0"],
            claim=("get_policy/limit", "value:1"), t=0)
    for n in range(3):
        s.entry(f"f-dup-{n}", "The catalogue lookup returns the product name and the price", evidence=[f"{new[n]}:1"])
    s.entry("f-thin", "Something seen once", evidence=[f"{old[3]}:1"], against=[f"{new[0]}:1", f"{new[1]}:1"])
    s.flush()
    with s.repo.transaction("briefing", author="fixture:stream") as tx:
        tx.set_briefing("shop", "old briefing text")
    return s


def test_rollback_restores_the_exact_prior_active_set(tmp_path):
    s = _busy(tmp_path)
    before, digest, brief = active_set(s.repo.view), s.repo.content_digest(), s.repo.view.briefing("shop")
    rep = s.run()
    assert rep["status"] == "committed" and len(rep["operations"]) >= 4
    assert active_set(s.repo.view) != before and s.repo.view.briefing("shop") != brief
    out = rollback(s.repo, rep["run_id"], report_dir=tmp_path / "consolidation")
    assert out["mode"] == "restore"
    assert active_set(s.repo.view) == before  # the exact prior active set: same ids, same bytes
    assert s.repo.content_digest() == digest and s.repo.view.briefing("shop") == brief
    assert s.repo.view_at(rep["commit"]).get("f-limit").status == "retired"  # the run stays in history


def test_rollback_after_later_commits_reverts_only_the_run(tmp_path):
    s = _busy(tmp_path)
    before = active_set(s.repo.view)
    rep = s.run()
    s.entry("f-later", "Written after the consolidation run", evidence=[])
    s.flush()
    out = rollback(s.repo, rep["run_id"], report_dir=tmp_path / "consolidation")
    assert out["mode"] == "revert" and out["conflicts"] == [] and out["retired"]
    after = active_set(s.repo.view)
    assert {i: h for i, h in after.items() if i != "f-later"} == before and "f-later" in after
    for i in out["retired"]:  # what the run created is retired, never deleted
        assert s.get(i).status == "retired" and s.get(i).meta["swm3"]["rolled_back"]["run"] == rep["run_id"]


# ------------------------------------------------------------------------------------------------ provenance
def test_provenance_every_abstraction_resolves_to_real_episodes(tmp_path):
    s = Stream(tmp_path)
    for n in range(12):  # an exception by argument, a version change, a latent variation, a generalization
        s.episode([("post_pay/charge", "err:unsupported" if n % 4 == 3 else "ok", {"currency": "jpy" if n % 4 == 3 else "eur"}),
                   ("get_policy/limit", "value:1" if n < 6 else "value:2"),
                   ("get_mail/inbox", "ok" if n % 2 else "err:401"),
                   ("get_shop/stock", "ok")], scope=f"shop/{'abc'[n % 3]}")
    ev = "syn:ep0001"
    s.entry("r-charge", "Charging works", kind="rule", evidence=[f"{ev}:0"], claim=("post_pay/charge", "ok"))
    s.entry("f-limit", "The limit is one", evidence=[f"{ev}:1"], claim=("get_policy/limit", "value:1"))
    s.entry("f-mail", "The inbox cannot be read", evidence=[f"{ev}:2"], claim=("get_mail/inbox", "err:401"))
    for sc in "ab":
        s.entry(f"f-stock-{sc}", f"Stock lookups work in {sc}", scope=f"shop/{sc}", evidence=[f"{ev}:3"],
                claim=("get_shop/stock", "ok"))
    kids = [experience(s, "p1", ["get_shop/stock", "post_pay/charge", "get_policy/limit"], ["syn:ep0001", "syn:ep0002"]),
            experience(s, "p2", ["get_shop/stock", "post_pay/charge", "get_mail/inbox"], ["syn:ep0002", "syn:ep0005"])]
    rep = s.run()
    E, v = s.evidence(), s.repo.view
    abstractions = [v.get(i) for i in v.ids() if (v.get(i).meta.get("swm3") or {}).get("abstraction")]
    types = {e.meta["swm3"]["abstraction"]["type"] for e in abstractions}
    assert types == {"exception", "version", "varies", "generalization", "procedure_parent"}
    for e in abstractions:
        assert e.evidence_for, e.id
        for x in e.evidence_for:  # every pointer resolves to a real episode of E ...
            ep = E.episode_of(x)
            assert ep is not None and v.peek(f"e-{ep.split(':')[1]}").kind == "episode", (e.id, x)
            if ":" in x.split(":", 2)[-1] or x.count(":") == 2:  # ... and step pointers to a real observation
                assert E.observation(x) is not None, (e.id, x)
        members = e.meta["swm3"]["built_from"]  # ... and the member entries it was built from are still on disk
        assert members and all(m in v for m in members), e.id
    gen = next(e for e in abstractions if e.meta["swm3"]["abstraction"]["type"] == "generalization")
    assert sorted(gen.meta["swm3"]["built_from"]) == ["f-stock-a", "f-stock-b"]
    assert v.get("f-stock-a").superseded_by == gen.id and v.get("f-stock-a").evidence_for == [f"{ev}:3"]
    assert len({E.episode_of(x) for x in gen.evidence_for}) >= 2
    assert rep["status"] == "committed"


def test_evidence_layer_is_never_written(tmp_path):
    s = _busy(tmp_path)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "episodes").glob("*.json")}
    episodes = {i: s.get(i).to_dict() for i in s.repo.view.ids(("episode",))}
    digest = s.evidence().source_digest
    rep = s.run()
    assert rep["status"] == "committed" and rep["evidence"]["source_digest"] == digest == s.evidence().source_digest
    assert files == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "episodes").glob("*.json")}
    assert episodes == {i: s.get(i).to_dict() for i in s.repo.view.ids(("episode",))}
    assert not [m for m in dir(EvidenceStore) if m.startswith(("add", "put", "write", "append", "delete", "remove"))]


# ------------------------------------------------------------------------------------------------ abstraction
def _siblings(tmp_path, n_per_scope: int, bad_scope: str | None = None, bad_from: int = 0):
    s = Stream(tmp_path)
    first = {}
    for n in range(n_per_scope):
        for sc in ("eu", "us", "uk"):
            out = "err:closed" if (sc == bad_scope and n >= bad_from) else "ok"
            ev = s.episode([("get_shop/orders", out)], scope=f"shop/{sc}", instruction=f"list the orders of the {sc} shop")
            first.setdefault(sc, ev)
    for sc in ("eu", "us"):
        s.entry(f"f-orders-{sc}", f"Order listing works in the {sc} shop", scope=f"shop/{sc}",
                evidence=[f"{first[sc]}:0"], claim=("get_shop/orders", "ok"))
    return s


def test_generalization_is_validated_on_held_out_episodes(tmp_path):
    s = _siblings(tmp_path / "ok", 4)
    rep = s.run()
    props = [a for a in rep["abstractions"]["proposals"] if a["type"] == "generalization"]
    assert len(props) == 1
    prop = props[0]
    assert prop["outcome"] == "validated" and prop["validation_episodes"] == 4 and prop["fit_episodes"] == 8
    g = s.get(prop["id"])
    assert g.status == "confirmed" and g.scope.paths == ["shop"] and g.kind == "rule"
    assert g.meta["swm3"]["claim"] == {"key": "get_shop/orders", "outcome": "ok"}
    assert s.get("f-orders-eu").superseded_by == g.id and s.get("f-orders-us").superseded_by == g.id
    assert g.id in served_ids(s, "list the orders", scope="shop/uk")  # it now reaches the scope no member covered
    # too little evidence to hold anything out: stays a hypothesis, members stay active
    s2 = _siblings(tmp_path / "thin", 1)
    rep2 = s2.run()
    p2 = [a for a in rep2["abstractions"]["proposals"] if a["type"] == "generalization"][0]
    assert p2["outcome"] == "held" and p2["reason"] == "insufficient_validation"
    assert s2.get(p2["id"]).status == "hypothesis" and {"f-orders-eu", "f-orders-us"} <= set(live_ids(s2))
    assert [x for x in rep2["learning_targets"] if x["type"] == "validate_abstraction"]
    # the general rule fails on held-out episodes of the wider scope (and nothing observable explains it): rejected
    s3 = Stream(tmp_path / "bad")
    for n in range(12):
        s3.episode([("get_shop/orders", "ok" if n in (0, 1) or n % 2 else "err:closed")], scope=f"shop/{'eu' if n == 0 else 'us' if n == 1 else 'uk'}")
    s3.entry("f-orders-eu", "Order listing works in the eu shop", scope="shop/eu", evidence=["syn:ep0001:0"], claim=("get_shop/orders", "ok"))
    s3.entry("f-orders-us", "Order listing works in the us shop", scope="shop/us", evidence=["syn:ep0002:0"], claim=("get_shop/orders", "ok"))
    rep3 = s3.run()
    p3 = [a for a in rep3["abstractions"]["proposals"] if a["type"] == "generalization"][0]
    assert p3["outcome"] == "rejected" and p3["reason"] in ("fit_violations_unexplained", "validation_failed")
    assert p3["id"] not in s3.repo.view and {"f-orders-eu", "f-orders-us"} <= set(live_ids(s3))
    assert rep3["abstractions"]["rejected_reasons"] == {p3["reason"]: 1}


def test_generalization_specializes_where_the_rule_fails(tmp_path):
    s = _siblings(tmp_path, 6, bad_scope="uk")
    rep = s.run()
    prop = [a for a in rep["abstractions"]["proposals"] if a["type"] == "generalization"][0]
    g = s.get(prop["id"])
    assert prop["outcome"] == "validated" and g.scope.excludes == ["shop/uk"] and g.status == "confirmed"
    exc = s.get(g.link("exceptions")[0])
    assert exc.scope.paths == ["shop/uk"] and exc.meta["swm3"]["claim"]["outcome"] == "err:closed"
    assert exc.status == "confirmed" and not conflicting_live_pairs(s)
    assert g.id not in served_ids(s, "list the orders", scope="shop/uk") and exc.id in served_ids(s, "orders", scope="shop/uk")


# ------------------------------------------------------------------------------------------------ briefings, policy
def test_briefing_separates_settled_from_provisional_and_hides_quarantine(tmp_path):
    s = Stream(tmp_path)
    a = [s.episode([("get_shop/stock", "ok")]) for _ in range(3)]
    b = s.episode([("get_shop/tax", "value:7")])
    c = s.episode([("get_shop/tax", "value:9")])
    s.entry("f-settled", "The stock lookup returns the quantity", evidence=[f"{x}:0" for x in a], claim=("get_shop/stock", "ok"))
    s.entry("f-provisional", "Gift wrapping costs extra", evidence=[f"{a[0]}:0"])
    s.entry("f-quarantined", "The tax rate is 7 percent", evidence=[f"{b}:0"], claim=("get_shop/tax", "value:7"))
    s.run()
    text = s.repo.view.briefing("shop")
    settled, _, provisional = text.partition("Provisional")
    assert "[f-settled]" in settled and "[f-provisional]" not in settled and "[f-provisional]" in provisional
    assert "f-quarantined" not in text and layer_of(s.get("f-quarantined")) == "Q"
    assert "1 settled, 1 provisional" in text and c


def test_run_passes_an_enforced_write_policy_and_reports_machine_readably(tmp_path):
    s = Stream(tmp_path, repo_config={"write_policy": "enforce"})
    evs = [s.episode([("get_policy/limit", "value:1" if n < 4 else "value:2"), ("get_shop/stock", "ok")],
                     instruction="look up the limit and the stock", score=1.0) for n in range(8)]
    s.entry("f-limit", "The limit is one", status="confirmed", evidence=[f"{evs[0]}:0", f"{evs[1]}:0"],
            claim=("get_policy/limit", "value:1"))
    s.entry("f-stock", "Stock lookups work", evidence=[f"{evs[0]}:1"], claim=("get_shop/stock", "ok"))
    rep = s.run()
    assert rep["status"] == "committed" and "errors" not in rep
    on_disk = json.loads((tmp_path / "consolidation" / f"run_{rep['run_id']}.json").read_text())
    for key in ("run_id", "head_before", "commit", "operations", "counts", "contradictions", "abstractions",
                "confidence", "retention", "learning_targets", "revalidate"):
        assert key in on_disk, key
    assert all("op" in o and ("reason" in o or o["op"] == "promote_deferred") for o in on_disk["operations"])
    assert on_disk["counts"]["before"]["fact"] == {"A": 1, "H": 1}
    assert on_disk["counts"]["after"]["fact"] == {"A": 2, "history": 1}
    assert s.get("f-stock").status == "confirmed" and s.repo.journal()[-1]["author"] == "learner/L3v2"
    assert on_disk["confidence"]["n"] == 2 and sum(on_disk["confidence"]["histogram"].values()) == 2


def test_wording_proposer_only_words_and_never_decides(tmp_path):
    seen = []

    def proposer(draft):
        seen.append(draft["kind"])
        return {"brief": "Orders can be listed in every shop", "status": "confirmed", "outcome": "validated"}
    s = _siblings(tmp_path / "thin", 1)
    rep = s.run(proposer=proposer)
    prop = [a for a in rep["abstractions"]["proposals"] if a["type"] == "generalization"][0]
    g = s.get(prop["id"])
    assert seen == ["generalization"] and g.brief == "Orders can be listed in every shop"
    assert prop["outcome"] == "held" and g.status == "hypothesis"  # the proposer's "confirmed" changed nothing


# ------------------------------------------------------------------------------------------------ unobserved conditions
def test_unobserved_per_episode_condition_conditions_the_entries_on_a_probe(tmp_path):
    """Free-text entries (no explicit claim), contradictory across workspaces that nothing observable tells apart:
    the saved real system's "Slack is unconnected" / "Slack is connected" pair."""
    s = Stream(tmp_path)
    off, on = [], []
    for n in range(8):
        (on if n % 2 else off).append(
            s.episode([("get_slack/api/conversations.list", "ok" if n % 2 else "err:401"), ("get_gmail/messages", "ok")],
                      scope="ab/sales", instruction="post the summary to the channel"))
    s.entry("f-slack-off", "Slack is unconnected here: listing conversations fails with 401", scope="ab/sales",
            evidence=[f"{off[0]}:0"])
    s.entry("f-slack-on", "Slack is connected: listing conversations returns the channels", scope="ab/sales",
            evidence=[f"{on[0]}:0"])
    s.entry("f-both", "A workspace can have Gmail connected while Slack answers 401", scope="ab/sales",
            evidence=[f"{off[1]}:0", f"{off[1]}:1"])  # two clauses, from one episode
    rep = s.run()
    feature = "outcome:get_slack/api/conversations.list"
    assert s.get("f-slack-off").scope.where == {feature: ["err:401"]}  # single claim: machine-checkable condition
    assert s.get("f-slack-on").scope.where == {feature: ["ok"]}
    both = s.get("f-both")
    assert both.scope.where == {} and both.meta["swm3"]["conditional"] == [
        {"key": "get_slack/api/conversations.list", "feature": feature, "value": "err:401"}]
    varies = s.get("f-varies-get-slack-api-conversations-list")
    assert varies.meta["swm3"]["claim"] == {"key": "get_slack/api/conversations.list", "outcome": "err:401", "alts": ["ok"]}
    assert sorted(varies.link("children")) == ["f-both", "f-slack-off", "f-slack-on"] and varies.status == "confirmed"
    assert s.get("f-slack-off").status == "hypothesis"  # one cited episode each: conditioned, still provisional
    assert not conflicting_live_pairs(s)
    assert rep["contradictions"]["by_resolution"] == {"marked_conditional": 1, "scoped": 2}
    top = rep["learning_targets"][0]
    assert top["type"] == "find_condition" and top["key"] == "get_slack/api/conversations.list"
    # an agent that has probed the action gets only the entry that applies
    v = s.repo.view
    hits = [h.id for h in v.search("slack conversations", scope="ab/sales", context={feature: "ok"})]
    assert "f-slack-on" in hits and "f-slack-off" not in hits
    assert s.run()["status"] == "no_change"


def test_a_once_seen_claim_against_many_is_quarantined_until_it_recurs(tmp_path):
    s = Stream(tmp_path)
    evs = [s.episode([("get_crm/query", "err:401" if n == 12 else "ok")]) for n in range(14)]
    s.entry("f-crm-down", "The CRM query fails with 401 when the CRM is not connected", evidence=[f"{evs[12]}:0"])
    rep = s.run()
    e = s.get("f-crm-down")
    assert layer_of(e) == "Q" and ops(rep, "evidence_conflict")[0]["decision"] == "refuted"  # 1 of 14: an outlier
    assert e.meta["swm3"]["quarantine"]["reason"] == "low_confidence"
    for n in range(39):  # it recurs, interleaved, often enough to be a mode of the operation: back, conditioned
        s.episode([("get_crm/query", "ok" if n % 3 == 2 else "err:401")])
    s.run()
    s.run()
    e = s.get("f-crm-down")
    assert layer_of(e) == "H" and "quarantine" not in e.meta["swm3"]
    assert e.scope.where == {"outcome:get_crm/query": ["err:401"]} and e.status == "hypothesis"
    assert e.confidence == pytest.approx((27 + 1) / (53 + 2), abs=1e-3)  # the share of episodes in which it applies
    s.run()  # (the new "varies" entry's cited-evidence count settles one run after its creation)
    assert s.run()["status"] == "no_change"


def test_a_rare_mode_is_quarantined_and_the_common_one_stays_provisional(tmp_path):
    s = Stream(tmp_path)
    evs = [s.episode([("get_mail/inbox", "err:401" if n % 6 == 5 else "ok")]) for n in range(18)]  # 3 of 18 fail
    s.entry("f-mail-down", "The mailbox is not connected in this workspace", evidence=[f"{evs[5]}:0", f"{evs[11]}:0"])
    s.entry("f-mail-up", "The inbox listing returns the message ids", evidence=[f"{evs[0]}:0", f"{evs[1]}:0"])
    rep = s.run()
    down, up = s.get("f-mail-down"), s.get("f-mail-up")
    assert layer_of(down) == "Q" and down.meta["swm3"]["quarantine"]["reason"] == "rare_mode"
    assert down.confidence == pytest.approx(4 / 20) and up.confidence == pytest.approx(16 / 20)
    assert up.status == "hypothesis" and up.scope.where == {"outcome:get_mail/inbox": ["ok"]}  # never "settled"
    assert s.get("f-varies-get-mail-inbox").status == "confirmed"  # what is settled: the outcome varies
    assert [o for o in ops(rep, "promote")] == [o for o in ops(rep, "promote") if o["id"].startswith("f-varies")]


# ------------------------------------------------------------------------------------------------ noise robustness
def test_noise_does_not_hide_a_change_or_a_scope_exception(tmp_path):
    s = Stream(tmp_path)
    for n in range(10):
        s.episode([("get_policy/cap", "value:1")])
    s.entry("f-cap", "The discount cap is one", status="confirmed", evidence=["syn:ep0001:0", "syn:ep0002:0"],
            claim=("get_policy/cap", "value:1"))
    for out in ("value:2", "err:timeout", "value:2"):  # the change begins, with a noisy observation in it
        s.episode([("get_policy/cap", out)])
    rep = s.run()
    cap = s.get("f-cap")  # too early to call it a change: confidence only, nothing structural
    assert cap.status == "confirmed" and cap.scope.where == {} and cap.superseded_by is None
    assert ops(rep, "evidence_conflict")[0]["decision"] == "possible_change" and cap.confidence < 0.8
    for out in ("value:2", "value:2"):
        s.episode([("get_policy/cap", out)])
    rep = s.run()
    cap = s.get("f-cap")
    assert cap.status == "retired" and cap.valid_to_t == 10 and ops(rep, "new_version")[0]["t_change"] == 10
    assert s.get(cap.superseded_by).meta["swm3"]["claim"]["outcome"] == "value:2"
    # a scope exception with a stray failure elsewhere is still found
    s2 = Stream(tmp_path / "scope")
    for n in range(18):
        sc = ("eu", "us", "uk")[n % 3]
        s2.episode([("get_shop/quota", "err:timeout" if n == 9 else "value:9" if sc == "us" else "value:5")], scope=f"shop/{sc}")
    s2.entry("f-quota", "The upload quota is five", status="confirmed", evidence=["syn:ep0001:0", "syn:ep0003:0"],
             claim=("get_shop/quota", "value:5"))
    rep2 = s2.run()
    q = s2.get("f-quota")
    assert q.scope.excludes == ["shop/us"] and ops(rep2, "specialize")[0]["decision"] == "overgeneralized"
    assert s2.get(q.link("exceptions")[0]).meta["swm3"]["claim"]["outcome"] == "value:9" and q.status == "confirmed"


def test_a_variation_that_turns_out_to_be_a_change_is_re_decided(tmp_path):
    s = Stream(tmp_path)
    outs = ["value:1"] * 6 + ["value:2", "value:1", "value:2", "value:1", "value:2"]  # looks like a per-episode variation
    for o in outs:
        s.episode([("get_policy/window", o)])
    s.entry("f-window", "The return window is one week", evidence=["syn:ep0001:0", "syn:ep0002:0"],
            claim=("get_policy/window", "value:1"))
    s.run()
    assert s.get("f-window").scope.where == {"outcome:get_policy/window": ["value:1"]}
    assert s.get("f-varies-get-policy-window").status != "retired"
    for _ in range(40):  # ... but from here on it is always the new value
        s.episode([("get_policy/window", "value:2")])
    rep = s.run()
    w = s.get("f-window")
    assert ops(rep, "lift_condition") and w.status == "retired" and w.scope.where == {}
    new = s.get(w.superseded_by)
    assert new.meta["swm3"]["claim"]["outcome"] == "value:2" and new.valid_from_t == 6 and new.confidence > 0.9
    # two episodes after the change point still showed the old value: contradicting evidence, so it is not confirmed
    assert new.status == "hypothesis" and new.meta["swm3"]["stats"]["contradicting_episodes"] == 2
    assert s.get("f-varies-get-policy-window").status == "retired" and layer_of(s.get("f-varies-get-policy-window")) == "history"
