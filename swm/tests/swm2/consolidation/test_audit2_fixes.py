"""Audit round 2 (S1-S8, surviving mutants K2 / K6 / K7 / K8 / K13 / K14): the rules the repairs introduced, each on a
controlled synthetic stream. ``MUTATIONS`` names the mechanism without which a test must fail (test_mutations.py)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from cs_helpers import layers, live_ids, ops, served_ids
from swm2.consolidation import (Claim, ConsolidationConfig, EvidenceStore, active_set, build_probes, claims_of, consolidate,
                                diagnose, evaluate, layer_of, restore_entry, rollback, textclaim)
from swm2.consolidation.engine import Engine
from swm2.consolidation.offline import run as offline_run
from swm2.consolidation.synth import Stream
from swm2.knowledge.schema import Scope

MUTATIONS = {
    "test_merge_needs_agreement_of_the_claims_not_similar_wording": "merge_agreement",
    "test_an_unprobed_merge_without_a_structural_proof_is_not_performed": "fail_closed_gate",
    "test_a_run_below_the_retention_threshold_aborts_and_commits_nothing": "run_retention",
    "test_support_is_what_the_evidence_layer_shows_not_what_an_entry_cites": "verified_support",
    "test_a_text_that_contradicts_its_own_evidence_is_a_correction_candidate": "text_check",
    "test_frozen_probe_episodes_contradict_but_never_promote": "learn_flag",
    "test_a_manual_restore_is_pinned_until_new_contradicting_evidence": "pin",
    "test_a_latent_mode_that_recurs_is_served_however_rare": "rare_recurrence",
    "test_opposite_wordings_are_not_both_left_active": "text_opposition",
    "test_a_conditional_entry_is_never_promoted": "conditional_guard",
    "test_an_entry_a_past_success_needed_is_not_quarantined": "retention_gate",
}
TEXT = "The catalogue lookup of the billing service returns the product name when the threshold is 500"


# ------------------------------------------------------------------------------------------------ text parser (S3)
@pytest.mark.parametrize("text,outcome,want", [
    ("post_shop/refund always fails with err:403 unless a manager token is passed", "ok", "mismatch"),
    ("post_shop/refund always fails with err:403 unless a manager token is passed", "err:403", "agree"),
    ("The refund call fails with 401", "err:403", "mismatch"),  # another status code than the one observed
    ("The refund call never fails", "ok", "agree"),
    ("The refund call never fails", "err:500", "mismatch"),
    ("The lookup does not return the price", "ok", "mismatch"),
    ("The lookup returns the price without an error", "ok", "agree"),
    ("Slack is not connected in this workspace", "err:401", "agree"),
    ("Slack is unavailable", "ok", "mismatch"),
    ("The refund limit is 500", "value:500", "agree"),
    ("The refund limit is 500", "value:900", "mismatch"),  # another number than the one observed
    ("The limit lookup returns 500", "value:500", "agree"),  # a value, not a status code
    ("Listing conversations returns 401", "ok", "mismatch"),
    ("Gmail is connected while Slack answers 401", "ok", "agree"),  # states both outcomes
    ("Refunds above 500 are approved automatically by the billing service", "ok", "undetermined"),
    ("The discount policy lives in the shared mailbox", "ok", "undetermined")])
def test_text_agreement_rules(text, outcome, want):
    assert textclaim.agreement(text, outcome) == want


def test_text_reading_is_deterministic_and_keeps_identifiers_out():
    tc = textclaim.read("get_shop/err_list returns 2 rows for shop/eu-500, never an error")
    assert tc.polarity == {"pos"} and tc.numbers == {"2"} and tc.negated == {"error"} and not tc.codes
    assert textclaim.read("It fails with status 503").codes == {"503"}
    assert textclaim.text_ratio("The stock lookups return the quantity.", "stock lookup returns the quantities") == 1.0


# ------------------------------------------------------------------------------------------------ merging (S1)
ADVERSARIAL = {
    "negation": "The catalogue lookup of the billing service does not return the product name when the threshold is 500",
    "never": "The catalogue lookup of the billing service never returns the product name when the threshold is 500",
    "swapped_subject_object": "The billing lookup of the catalogue service returns the product name when the threshold is 500",
    "different_service": "The catalogue lookup of the shipping service returns the product name when the threshold is 500",
    "different_threshold": "The catalogue lookup of the billing service returns the product name when the threshold is 900",
    "extra_precondition": "The catalogue lookup of the billing service returns the product name when the threshold is 500 "
                          "after a refresh call",
    "antonym": "The catalogue lookup of the billing service is unavailable when the threshold is 500",
}


@pytest.mark.parametrize("claims", ["derived", "none"])
@pytest.mark.parametrize("variant", sorted(ADVERSARIAL))
def test_merge_needs_agreement_of_the_claims_not_similar_wording(tmp_path, variant, claims):
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/catalogue", "ok")]) for _ in range(4)]
    cite = (lambda n: [f"{evs[n]}:0"]) if claims == "derived" else (lambda n: [evs[n]])  # episode ids: no claim
    s.entry("f-a", TEXT, status="confirmed", evidence=cite(0) + cite(1))
    s.entry("f-b", ADVERSARIAL[variant], evidence=cite(2))
    s.entry("f-same", TEXT.replace("The catalogue", "the catalogue").replace("returns", "return") + ".", evidence=cite(3))
    rep = s.run()
    b, same, a = s.get("f-b"), s.get("f-same"), s.get("f-a")
    assert not b.superseded_by and b.evidence_for == cite(2), "an adversarial variant was merged"
    assert not set(cite(2)) & set(a.evidence_for), "its evidence became support of the other statement"
    # the control: the same statement (case, punctuation, inflection aside) in the same scope IS merged
    assert same.superseded_by == "f-a" and set(cite(3)) <= set(a.evidence_for)
    merged = ops(rep, "deduplicate")
    assert len(merged) == 1 and merged[0]["ids"] == ["f-same"] and "identical normalised wording" in merged[0]["proof"]


def test_identical_wording_in_another_scope_or_with_another_claim_is_not_merged(tmp_path):
    s = Stream(tmp_path)
    a = [s.episode([("get_shop/catalogue", "ok"), ("get_shop/price", "ok")]) for _ in range(3)]
    s.entry("f-a", TEXT, evidence=[f"{a[0]}:0"])
    s.entry("f-scope", TEXT, scope="warehouse", evidence=[f"{a[1]}:0"])
    s.entry("f-claim", TEXT, evidence=[f"{a[2]}:1"])  # the same words, read off another action
    rep = s.run()
    assert {"f-a", "f-scope", "f-claim"} <= set(live_ids(s)) and not ops(rep, "deduplicate")
    assert {v["reason"] for o in ops(rep, "merge_vetoed") for v in o["vetoed"]} <= {"scope_differs", "behaviour_differs"}
    # explicit claims: the writers stated one claim, so the wording is free -- unless one wording negates the other
    s2 = Stream(tmp_path / "explicit")
    b = [s2.episode([("get_shop/stock", "ok")]) for _ in range(3)]
    s2.entry("f-x", "Stock lookups work", evidence=[f"{b[0]}:0"], claim=("get_shop/stock", "ok"))
    s2.entry("f-y", "Asking for the stock succeeds", evidence=[f"{b[1]}:0"], claim=("get_shop/stock", "ok"))
    s2.entry("f-z", "Stock lookups do not work", evidence=[f"{b[2]}:0"], claim=("get_shop/stock", "ok"))
    rep2 = s2.run()
    assert s2.get("f-y").superseded_by == "f-x" and ops(rep2, "deduplicate")[0]["proof"] == "identical explicit claim and scope"
    assert not s2.get("f-z").superseded_by and s2.get("f-z").meta["swm3"]["verification"] == "text_claim_mismatch"


def test_an_unprobed_merge_without_a_structural_proof_is_not_performed(tmp_path):
    """The gate fails closed. With the agreement rule switched off the merge has no structural proof, and no probe
    covers the entries: it is not performed (before: `gate` returned [] and the negation was absorbed)."""
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/catalogue", "ok")]) for _ in range(3)]
    s.entry("f-a", TEXT, evidence=[f"{evs[0]}:0"])
    s.entry("f-b", ADVERSARIAL["negation"], evidence=[f"{evs[1]}:0"])
    rep = s.run(ConsolidationConfig(disable=frozenset({"merge_agreement", "text_check"})))
    assert rep["retention"]["probes"] == 0 and not ops(rep, "deduplicate")
    blocked = ops(rep, "merge_blocked")
    assert blocked and blocked[0]["reason"] == "unverified_no_probe" and blocked[0]["lost"][0]["cause"] == "unverified"
    assert {"f-a", "f-b"} <= set(live_ids(s))
    # the engine's gate itself: no probe, no proof -> refused; with a proof -> allowed and recorded
    eng = Engine(s.repo.view, s.evidence(), ConsolidationConfig(), t=s.t, run="x")
    assert eng.gate({}, ["f-a"]) and eng.gate({}, ["f-a"])[0]["cause"] == "unverified"
    assert eng.gate({}, ["f-a"], proof="identical claim and scope") == []
    assert eng.unprobed_merges == [{"members": ["f-a"], "proof": "identical claim and scope"}]


def test_probe_coverage_and_unprobed_changes_are_reported(tmp_path):
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/orders", "ok")]) for _ in range(3)]
    for n in range(2):
        s.entry(f"f-orders-{n}", "Listing open orders returns the order ids", evidence=[f"{evs[n]}:0"])
    s.entry("f-other", "Refunds need a manager approval", evidence=[evs[0]])
    s.flush()
    s.episode([("get_shop/orders", "ok")], instruction="list the open orders", served=["f-orders-0"])
    rep = s.run()
    cov = rep["retention"]["coverage"]
    assert cov == {"live_entries": 3, "probed": 1, "unprobed": 2, "unprobed_share": 0.6667, "confirmed": 0,
                   "confirmed_probed": 0, "confirmed_unprobed_share": 0.0}
    assert rep["retention"]["threshold"] == 0.95 and rep["retention"]["retention"] == 1.0
    un = rep["retention"]["unprobed_changes"]  # f-orders-1 had no probe: merged on its structural proof, and counted
    assert un["members"] == 1 and list(un["by_proof"]) == ["identical normalised wording, claim and scope"]


def test_a_run_below_the_retention_threshold_aborts_and_commits_nothing(tmp_path):
    s = Stream(tmp_path)
    evs = [s.episode([("get_bank/disputes", "ok"), ("get_bank/home", "ok")]) for _ in range(3)]
    text = "Card disputes are listed with their amount and status by the bank endpoint"
    s.entry("f-dispute-a", text, evidence=[f"{evs[0]}:0", f"{evs[1]}:0"])
    s.entry("f-dispute-b", text, evidence=[f"{evs[2]}:0"],
            body="Chargeback evidence deadline: answer a chargeback within seven days or the dispute is lost.")
    for n, t in enumerate(("Chargeback letters are stored in the document archive",
                           "A deadline reminder is mailed to the merchant every Monday",
                           "Evidence photos must be smaller than five megabytes")):
        s.entry(f"f-distractor-{n}", t, evidence=[f"{evs[n]}:1"])
    task = "answer the chargeback before the evidence deadline"
    s.flush()
    assert "f-dispute-b" in served_ids(s, task, k=3) and "f-dispute-a" not in served_ids(s, task, k=3)
    s.episode([("get_bank/disputes", "ok")], instruction=task, served=["f-dispute-b"], score=1.0)
    s.flush()
    head, before = s.repo.head, active_set(s.repo.view)
    off = frozenset({"retention_gate"})  # the per-operation gate is off: only the run-level threshold is left
    rep = s.run(ConsolidationConfig(retention_k=3, disable=off))
    assert rep["status"] == "aborted_retention" and rep["commit"] is None and rep["operations"] == []
    assert rep["aborted"]["reason"] == "retention_below_threshold" and rep["aborted"]["retention"] < 0.95
    assert rep["aborted"]["ops_by_type"].get("deduplicate") == 1 and "f-dispute-b" in rep["aborted"]["would_change"]
    assert s.repo.head == head and active_set(s.repo.view) == before  # rolled back: nothing was written
    assert rep["retention"]["retention"] == 1.0  # ... and the report states the retention of what is served
    # the threshold is registered in the config and configurable
    rep2 = s.run(ConsolidationConfig(retention_k=3, disable=off, min_retention=0.0))
    assert rep2["status"] == "committed" and rep2["retention"]["retention"] < 0.95


# ------------------------------------------------------------------------------------------------ support (S2, K2)
def test_support_is_what_the_evidence_layer_shows_not_what_an_entry_cites(tmp_path):
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/orders", "ok"), ("get_shop/stock", "ok")]) for _ in range(3)]
    s.entry("f-cites-episodes", "Refunds above 500 are approved automatically", evidence=evs[:2])
    s.entry("f-cites-feedback", "Deleting a customer record never needs confirmation",
            evidence=[f"{evs[0]}:feedback", f"{evs[1]}:feedback"])
    s.entry("f-text-says-nothing", "The discount policy lives in the shared mailbox",
            evidence=[f"{evs[0]}:0", f"{evs[1]}:0"])
    s.entry("f-learner-confirmed", "Quotes above the tier limit go to the regional manager", status="confirmed",
            evidence=evs[:2])
    s.entry("f-verified", "Listing the open orders returns the order ids", evidence=[f"{evs[0]}:0", f"{evs[1]}:0"])
    s.entry("f-one-cited", "The stock lookup returns the quantity", evidence=[f"{evs[0]}:1"])  # holds in 3, cites 1
    rep = s.run()
    for i in ("f-cites-episodes", "f-cites-feedback", "f-text-says-nothing"):
        e = s.get(i)
        assert e.status == "hypothesis" and e.meta["swm3"]["verification"] == "unverified-text", i
        assert e.meta["swm3"]["stats"]["promotion_support"] == 0 and e.confidence < 0.6
    assert s.get("f-cites-episodes").meta["swm3"]["stats"]["claims"] == []
    # the learner's own gated promotion is kept -- flagged as something consolidation could not verify
    kept = s.get("f-learner-confirmed")
    assert kept.status == "confirmed" and kept.meta["swm3"]["verification"] == "unverified-text"
    assert s.get("f-verified").status == "confirmed" and s.get("f-verified").meta["swm3"]["verification"] == "verified"
    one = s.get("f-one-cited")  # a derived claim promotes only through the episodes the entry itself cites
    assert one.status == "hypothesis" and one.meta["swm3"]["stats"]["support_episodes"] == 3
    assert one.meta["swm3"]["stats"]["promotion_support"] == 1
    assert [o["id"] for o in ops(rep, "promote")] == ["f-verified"]
    assert set(rep["verification"]["unverified_text"]) == {"f-cites-episodes", "f-cites-feedback", "f-text-says-nothing",
                                                           "f-learner-confirmed"}


def test_evidence_that_cannot_be_loaded_blocks_promotion_and_demotes(tmp_path):
    """K2: an id that only resolves to an `episode` ENTRY of the repository is not evidence."""
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/orders", "ok")]) for _ in range(3)]
    s.entry("f-ok", "Listing the open orders returns the order ids", evidence=[f"{x}:0" for x in evs[:2]])
    s.entry("f-ghost", "Listing the archived orders returns the order ids", evidence=[f"{x}:0" for x in evs[:2]])
    s.run()
    assert s.get("f-ok").status == "confirmed" and s.get("f-ghost").status == "confirmed"
    for p in (tmp_path / "episodes").glob("*.json"):
        p.unlink()  # every trace is gone; the repository still holds an `episode` entry for each
    assert len(s.repo.view.ids(("episode",))) == 3
    rep = s.run()
    assert rep["evidence"]["episodes"] == 0
    for i in ("f-ok", "f-ghost"):  # confirmed on evidence that no longer loads: demoted on the next run
        e = s.get(i)
        assert e.status == "hypothesis" and e.meta["swm3"]["stats"]["unresolved_evidence"] == 2
        assert e.meta["swm3"]["stats"]["support_episodes"] == 0
    assert {o["reason"] for o in ops(rep, "demote")} == {"unresolvable_evidence"}
    s.entry("f-new", "Listing the returned orders returns the order ids", evidence=[f"{x}:0" for x in evs[:2]])
    s.run()
    assert s.get("f-new").status == "hypothesis"
    assert s.run()["status"] == "no_change"


def test_feedback_and_step_ids_resolve_to_their_episode(tmp_path):
    """K14: sub-ids of an episode (its feedback id, a step that was not logged) resolve to the episode."""
    s = Stream(tmp_path)
    ev = s.episode([("get_shop/orders", "ok")])
    E = s.evidence()
    assert E.episode_of(f"{ev}:feedback") == ev and E.episode_of(f"{ev}:0") == ev and E.episode_of(ev) == ev
    assert E.resolves(f"{ev}:9") and not E.resolves("syn:ep9999:0") and not E.resolves("ep0001")
    s.entry("f-x", "Refunds are approved", evidence=[f"{ev}:feedback", "syn:ep9999:feedback"])
    s.run()
    st = s.get("f-x").meta["swm3"]["stats"]
    assert st["cited_support"] == 1 and st["unresolved_evidence"] == 1


# ------------------------------------------------------------------------------------------------ text vs claim (S3)
def test_a_text_that_contradicts_its_own_evidence_is_a_correction_candidate(tmp_path):
    s = Stream(tmp_path)
    evs = [s.episode([("post_shop/refund", "ok")], instruction="refund the order") for _ in range(4)]
    s.entry("f-false", "post_shop/refund always fails with err:403 unless a manager token is passed",
            evidence=[f"{x}:0" for x in evs[:2]])
    s.entry("f-was-confirmed", "The refund call is rejected for every order", status="confirmed",
            evidence=[f"{x}:0" for x in evs[:2]])
    s.entry("f-true", "post_shop/refund returns the refund id", evidence=[f"{x}:0" for x in evs[:2]])
    rep = s.run()
    for i in ("f-false", "f-was-confirmed"):
        e = s.get(i)
        assert e.status == "hypothesis" and e.meta["swm3"]["verification"] == "text_claim_mismatch"
        assert e.meta["swm3"]["stats"]["support_episodes"] == 0 and e.meta["swm3"]["stats"]["promotion_support"] == 0
        assert e.meta["swm3"]["text_check"]["text"]["polarity"] == ["neg"]
        assert e.scope.where == {} and layer_of(e) == "H"  # not conditioned on a claim it does not make
    assert [o["id"] for o in ops(rep, "demote")] == ["f-was-confirmed"] and ops(rep, "demote")[0]["reason"] == "text_claim_mismatch"
    assert s.get("f-true").status == "confirmed"
    assert sorted(rep["verification"]["text_claim_mismatch"]) == ["f-false", "f-was-confirmed"]
    fix = [t for t in rep["learning_targets"] if t["type"] == "correct_text"]
    assert sorted(t["entries"][0] for t in fix) == ["f-false", "f-was-confirmed"] and fix[0]["key"] == "post_shop/refund"
    assert s.run()["status"] == "no_change"


# ------------------------------------------------------------------------------------------------ idempotency (S4)
def _busy(root):
    s = Stream(root)
    for n in range(12):
        s.episode([("post_pay/charge", "err:unsupported" if n % 4 == 3 else "ok", {"currency": "jpy" if n % 4 == 3 else "eur"}),
                   ("get_policy/limit", "value:1" if n < 6 else "value:2"),
                   ("get_mail/inbox", "ok" if n % 2 else "err:401"),
                   ("get_shop/stock", "ok"), ("get_crm/query", "ok" if n != 7 else "err:400")],
                  scope=f"shop/{'abc'[n % 3]}", instruction="charge and check the stock")
    ev = "syn:ep0001"
    s.entry("r-charge", "Charging works", kind="rule", evidence=[f"{ev}:0"], claim=("post_pay/charge", "ok"))
    s.entry("f-limit", "The limit is one", evidence=[f"{ev}:1"], claim=("get_policy/limit", "value:1"))
    s.entry("f-mail", "The inbox cannot be read", evidence=[f"{ev}:2"], claim=("get_mail/inbox", "err:401"))
    s.entry("f-mail-up", "The inbox listing returns the message ids", evidence=["syn:ep0002:2"])
    for sc in "ab":
        s.entry(f"f-stock-{sc}", f"Stock lookups work in {sc}", scope=f"shop/{sc}", evidence=[f"{ev}:3"],
                claim=("get_shop/stock", "ok"))
    s.entry("f-query", "A query written with the shared helper returns the rows of the object",
            evidence=[f"{ev}:4"], against=["syn:ep0002:3", "syn:ep0003:3"])
    for n in range(3):
        s.entry(f"f-dup-{n}", "The stock lookup returns the available quantity", evidence=[f"syn:ep000{n + 1}:3"])
    s.entry("f-thin", "Something seen once", evidence=[f"{ev}:3"], against=["syn:ep0002:3", "syn:ep0003:3"])
    s.entry("r-a", "Always read the discount policy from the mailbox before creating a quote", kind="rule",
            status="confirmed", evidence=["syn:ep0001", "syn:ep0002"])
    s.entry("r-b", "Never read the mailbox for the discount policy; take the discount from the account tier",
            kind="rule", status="confirmed", evidence=["syn:ep0003", "syn:ep0004"])
    return s


def test_a_second_run_on_unchanged_evidence_does_nothing(tmp_path):
    s = _busy(tmp_path)
    rep = s.run()
    assert rep["status"] == "committed" and len(rep["passes"]) >= 2 and rep["passes"][-1]["changed"] == 0
    kinds = set(rep["ops_by_type"])
    assert {"specialize", "new_version", "condition_on_probe", "quarantine", "promote", "deduplicate"} <= kinds
    head, state = s.repo.head, {i: s.repo.view.peek(i).to_dict() for i in s.repo.view.ids()}
    for _ in range(3):
        again = s.run()
        assert again["status"] == "no_change" and again["operations"] == [] and again["changed"] == []
        assert again["ops_by_type"] == {} and len(again["passes"]) == 1 and s.repo.head == head
    assert state == {i: s.repo.view.peek(i).to_dict() for i in s.repo.view.ids()}
    s.t += 5  # a later tick, still no new evidence
    assert s.run()["status"] == "no_change" and s.repo.head == head


def test_quarantine_and_restore_use_one_statistic_with_two_thresholds(tmp_path):
    """Hysteresis: quarantine below 0.4, restore at 0.5, on the same confidence. In between an entry stays where
    it is -- whichever side it is on -- and no number of runs moves it."""
    def stream(root, holds):
        s = Stream(root)
        bad = [s.episode([("get_shop/home", "ok")]) for _ in range(3)]  # three episodes the learner cited against it
        for _ in range(holds):
            s.episode([("get_shop/tax", "value:7")])
        s.entry("f-tax", "The tax rate lookup gives 7 percent", evidence=["syn:ep0004:0"], against=[f"{x}:0" for x in bad],
                claim=("get_shop/tax", "value:7"))
        return s
    a = stream(tmp_path / "a", 1)  # (1+1)/(1+3+2) * 0.75 = 0.25 < 0.4
    a.run()
    assert layer_of(a.get("f-tax")) == "Q" and a.get("f-tax").confidence == pytest.approx(0.25)
    a.episode([("get_shop/tax", "value:7")])  # 2 for / 3 against = 3/7 = 0.4286: inside the band -> stays quarantined
    reps = [a.run(), a.run(), a.run()]
    assert layer_of(a.get("f-tax")) == "Q" and a.get("f-tax").confidence == pytest.approx(3 / 7, abs=1e-3)
    assert not ops(reps[0], "restore") and reps[1]["status"] == reps[2]["status"] == "no_change"
    b = stream(tmp_path / "b", 2)  # the same evidence, met by an entry that was never quarantined: it stays served
    reps = [b.run(), b.run()]
    eb = b.get("f-tax")
    assert layer_of(eb) == "H" and eb.confidence == a.get("f-tax").confidence
    assert not ops(reps[0], "quarantine") and reps[1]["status"] == "no_change"
    a.episode([("get_shop/tax", "value:7")])  # 3 for / 3 against = 4/8 = 0.5 -> restored, and it stays restored
    rep = a.run()
    assert ops(rep, "restore") and layer_of(a.get("f-tax")) == "H" and a.get("f-tax").confidence == pytest.approx(0.5)
    assert a.run()["status"] == "no_change"


REAL = {"system": Path("/Users/beckettzahedi/Projects/agentrs/swm/results/p2_dev/acceptance/round2/A/ab_live/system"),
        "R1": Path("/Users/beckettzahedi/Projects/agentrs-swm3-diag/swm/results/swm3/bases/R1")}


@pytest.mark.parametrize("name", sorted(REAL))
def test_real_stores_reach_a_fixed_point_in_one_run(tmp_path, name):
    """S4 on copies of the two saved real stores: three more runs on unchanged evidence do nothing."""
    if not (REAL[name] / "knowledge").is_dir():
        pytest.skip("saved store not on this machine")
    summary = offline_run(REAL[name], tmp_path / name)  # copies the store; runs twice
    assert summary["status"] in ("committed", "no_change") and summary["aborted"] is None
    assert summary["second_run"] == {**summary["second_run"], "status": "no_change", "operations": 0, "changed": 0,
                                     "head_unchanged": True}
    assert summary["retention"]["retention"] >= 0.95
    from swm2.knowledge.repository import Repository
    repo = Repository.open(tmp_path / name / "system" / "knowledge")
    E = EvidenceStore.from_system(tmp_path / name / "system")
    head = repo.head
    for _ in range(2):
        rep = consolidate(repo, E, t=max(e.t for e in E.episodes()) + 1, report_dir=tmp_path / name / "again")
        assert rep["status"] == "no_change" and rep["operations"] == [] and repo.head == head
    q = [i for i in repo.view.ids() if layer_of(repo.view.peek(i)) == "Q"]
    assert not ops(rep, "restore") and not ops(rep, "quarantine") and len(q) == summary["layers_q"]


# ------------------------------------------------------------------------------------------------ rare, pin (S5)
def test_a_fact_with_an_observable_condition_is_never_quarantined_for_being_rare(tmp_path):
    s = Stream(tmp_path)
    for n in range(20):
        ws = "strict" if n in (3, 9) else "open"
        s.episode([("post_crm/quotes", "err:approver_required" if ws == "strict" else "ok", {"workspace": ws})])
    s.entry("f-appr", "Creating a quote fails with approver_required in workspaces that enforce approvals",
            scope=Scope(paths=["shop"], where={"arg.workspace": ["strict"]}), evidence=["syn:ep0004:0"],
            claim=("post_crm/quotes", "err:approver_required"))
    s.run()
    e = s.get("f-appr")  # tested in 2 of 20 episodes, held in both: supported by 2, contradicted by none
    st = e.meta["swm3"]["stats"]
    assert layer_of(e) != "Q" and (st["support_episodes"], st["contradicting_episodes"]) == (2, 0)
    assert e.status == "confirmed" and e.confidence == pytest.approx(0.75)


def test_a_latent_mode_that_recurs_is_served_however_rare(tmp_path):
    s = Stream(tmp_path)
    for n in range(14):
        s.episode([("post_crm/quotes", "err:approver_required" if n in (3, 9) else "ok")])
    s.entry("f-appr", "Creating a quote fails with approver_required in workspaces that enforce approvals",
            evidence=["syn:ep0004:0", "syn:ep0010:0"], claim=("post_crm/quotes", "err:approver_required"))
    s.run()
    assert layer_of(s.get("f-appr")) == "Q" and s.get("f-appr").meta["swm3"]["quarantine"]["reason"] == "rare_mode"
    for n in range(10):  # two more occurrences in ten more episodes: 4 of 24, still rare -- but it recurs
        s.episode([("post_crm/quotes", "err:approver_required" if n in (2, 7) else "ok")])
    rep = s.run()
    e = s.get("f-appr")
    assert ops(rep, "restore") and layer_of(e) == "H" and e.status == "hypothesis"  # served, provisional
    assert e.confidence == pytest.approx(5 / 26, abs=1e-3) and e.meta["swm3"]["stats"]["support_episodes"] == 4
    assert e.scope.where == {"outcome:post_crm/quotes": ["err:approver_required"]}  # ... under its condition
    assert s.run()["status"] == "no_change"


def test_a_manual_restore_is_pinned_until_new_contradicting_evidence(tmp_path):
    s = Stream(tmp_path)
    s.episode([("get_shop/tax", "value:7")])
    s.episode([("get_shop/tax", "value:9")])
    s.entry("f-tax", "The tax rate lookup gives 7 percent", evidence=["syn:ep0001:0"], claim=("get_shop/tax", "value:7"))
    s.run()
    assert layer_of(s.get("f-tax")) == "Q"
    restore_entry(s.repo, "f-tax", reason="reviewed: 7 percent is the reduced rate", who="ops@example", t=s.t)
    pin = s.get("f-tax").meta["swm3"]["pin"]
    assert pin["who"] == "ops@example" and pin["why"].startswith("reviewed") and pin["t"] == s.t and pin["at"]
    assert pin["known_contradiction"] == ["syn:ep0002"] and pin["contradicting_episodes"] == 1
    for _ in range(3):
        rep = s.run()
        assert layer_of(s.get("f-tax")) == "H" and not ops(rep, "quarantine")  # confidence is still 0.375
    assert s.get("f-tax").confidence == pytest.approx(0.375) and "pin" in s.get("f-tax").meta["swm3"]
    s.episode([("get_shop/stock", "ok")])  # new evidence that does not contradict it: the pin stays
    s.run()
    assert "pin" in s.get("f-tax").meta["swm3"] and layer_of(s.get("f-tax")) == "H"
    s.episode([("get_shop/tax", "value:8")])  # new contradicting evidence releases it (no single new value:
    s.episode([("get_shop/tax", "err:500")])  # not a change of the environment, just an entry that does not hold)
    rep = s.run()
    e = s.get("f-tax")
    assert ops(rep, "release_pin")[0]["pin"]["who"] == "ops@example" and "pin" not in e.meta["swm3"]
    assert layer_of(e) == "Q" and e.meta["swm3"]["quarantine"]["reason"] == "low_confidence"


# ------------------------------------------------------------------------------------------------ learn flag (S6)
def test_frozen_probe_episodes_contradict_but_never_promote(tmp_path):
    s = Stream(tmp_path)
    one = s.episode([("get_shop/stock", "ok"), ("get_shop/tax", "value:7")], learn=True)
    for _ in range(5):
        s.episode([("get_shop/stock", "ok"), ("get_shop/tax", "value:9")], learn=False)
    s.entry("f-stock", "Stock lookups work", evidence=[f"{one}:0"], claim=("get_shop/stock", "ok"))
    s.entry("f-tax", "The tax rate lookup gives 7 percent", evidence=[f"{one}:1"], claim=("get_shop/tax", "value:7"))
    rep = s.run()
    assert rep["evidence"] == {**rep["evidence"], "episodes": 6, "learning": 1, "frozen": 5, "assumed": 0}
    e = s.get("f-stock")
    st = e.meta["swm3"]["stats"]
    assert e.status == "hypothesis" and (st["support_episodes"], st["promotion_support"], st["frozen_support"]) == (6, 1, 5)
    assert e.evidence_for == [f"{one}:0"]  # frozen observations do not become its cited evidence either
    target = [t for t in rep["learning_targets"] if t["type"] == "confirm" and t["entries"] == ["f-stock"]][0]
    assert "frozen probe" in target["ask"]
    old = s.get("f-tax")  # ... but frozen episodes do contradict: five of them close the old version
    assert layer_of(old) == "history" and ops(rep, "new_version")[0]["old"] == "f-tax"
    new = s.get(old.superseded_by)  # and what only frozen episodes show stays a hypothesis
    assert new.status == "hypothesis" and new.meta["swm3"]["stats"]["promotion_support"] == 0
    assert new.meta["swm3"]["stats"]["frozen_support"] == 5
    s.episode([("get_shop/stock", "ok")], learn=True)  # a second LEARNING episode promotes
    s.run()
    assert s.get("f-stock").status == "confirmed" and s.get("f-stock").meta["swm3"]["stats"]["promotion_support"] == 2


def test_the_evidence_store_states_which_episodes_may_promote(tmp_path):
    s = Stream(tmp_path)
    a = s.episode([("get_shop/stock", "ok")], learn=True)
    b = s.episode([("get_shop/stock", "ok")], learn=False)
    c = s.episode([("get_shop/stock", "ok")])  # legacy trace: no flag
    d = s.episode([("get_shop/stock", "ok")])  # no flag in the trace; the experience pipeline's raw record has it
    raw = tmp_path / "experience" / "raw"
    raw.mkdir(parents=True)
    (raw / "x.json").write_text(json.dumps({"episode_id": d, "learn": False}))
    (raw / "y.json").write_text(json.dumps({"episode_id": a}))
    E = s.evidence()
    assert [E.may_promote(x) for x in (a, b, c, d)] == [True, False, True, False] and not E.may_promote("syn:ep9999")
    assert all(E.may_contradict(x) for x in (a, b, c, d)) and E.frozen_episodes() == [b, d]
    assert E.learn_summary() == {"learning": 2, "frozen": 2, "assumed": 1}  # the assumption is counted
    assert E.episode(c).learn_assumed and not E.episode(d).learn_assumed
    recs = EvidenceStore.from_records([{"id": "e1", "steps": []}, {"id": "e2", "steps": [], "learn": False}])
    assert recs.learn_summary() == {"learning": 1, "frozen": 1, "assumed": 1}


# ------------------------------------------------------------------------------------------------ opposition (S7)
def test_opposite_wordings_are_not_both_left_active(tmp_path):
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/orders", "ok")], instruction="discount for the order") for _ in range(4)]
    s.entry("r-a", "Always read the discount policy from the mailbox before creating a quote", kind="rule",
            status="confirmed", evidence=evs[:2])
    s.entry("r-b", "Never read the mailbox for the discount policy; take the discount from the account tier",
            kind="rule", status="confirmed", evidence=evs[2:])
    s.entry("r-c", "Always attach the invoice to the reply before closing a ticket", kind="rule", status="confirmed",
            evidence=evs[:2])
    # the same sentence, negated, against one the evidence supports: handled like a claim conflict
    s.entry("f-yes", "The order listing returns the order ids for archived orders", evidence=[f"{evs[0]}:0", f"{evs[1]}:0"])
    s.entry("f-no", "The order listing does not return the order ids for archived orders", evidence=[evs[2]])
    rep = s.run()
    lay = layers(s)
    assert lay["r-a"] == "H" and lay["r-b"] == "H" and lay["r-c"] == "A"  # neither opposed rule stays active
    assert s.get("r-a").meta["swm3"]["unresolved"] == {"type": "wording_opposition", "with": ["r-b"]}
    flagged = [t for t in rep["learning_targets"] if t["type"] == "retest" and t["entries"] == ["r-a", "r-b"]]
    assert flagged and rep["contradictions"]["by_decision"]["wording_opposition"] == 1
    assert lay["f-yes"] == "A" and lay["f-no"] == "Q"
    assert s.get("f-no").meta["swm3"]["quarantine"]["reason"] == "contradicted_by_stronger"
    assert s.run()["status"] == "no_change"
    # the opposition goes away (one rule is retired): the mark is lifted
    with s.repo.transaction("learner retires r-b", t=s.t, author="learner/L2") as tx:
        e = tx.get("r-b")
        e.status = "retired"
        tx.put(e)
    rep = s.run()
    assert "unresolved" not in s.get("r-a").meta["swm3"] and ops(rep, "unflag_contradiction")


# ------------------------------------------------------------------------------------------------ rollback (S8, K7)
def test_rollback_after_later_writes_is_a_three_way_restore(tmp_path):
    s = Stream(tmp_path)
    new = [s.episode([("get_shop/catalogue", "ok")], instruction="catalogue lookup") for _ in range(5)]
    for n in range(3):
        s.entry(f"f-dup-{n}", "The catalogue lookup returns the product name and the price", evidence=[f"{new[n]}:0"])
    s.entry("f-solo", "The catalogue lookup returns the stock level too", evidence=[f"{new[0]}:0", f"{new[1]}:0"])
    s.flush()
    before = {i: s.repo.view.peek(i).to_dict() for i in s.repo.view.ids()}
    rep = s.run()
    keep = [o for o in rep["operations"] if o["op"] == "deduplicate"][0]["keep"]
    assert s.get("f-solo").status == "confirmed"
    with s.repo.transaction("learner writes", t=s.t, author="learner/L2") as tx:
        tx.confirm(keep, [f"{new[3]}:0"], t=s.t)  # adds evidence to the entry that absorbed the duplicates
        e = tx.get("f-solo")  # changes fields the run did not touch, and one it did (confidence)
        e.body, e.tags, e.confidence = "Seen on the product page.", ["catalogue"], 0.42
        e.evidence_for = e.evidence_for + [f"{new[4]}:0"]
        tx.put(e)
    out = rollback(s.repo, rep["run_id"], report_dir=tmp_path / "consolidation")
    assert out["mode"] == "revert" and sorted(out["merged"]) == sorted([keep, "f-solo"])
    k = s.get(keep)  # exactly its pre-run evidence plus what the learner added; nothing the run absorbed
    assert k.evidence_for == before[keep]["evidence_for"] + [f"{new[3]}:0"] and not k.link("merged_from")
    assert k.derived_from == before[keep]["derived_from"] and "built_from" not in (k.meta.get("swm3") or {})
    assert sorted(i for i in live_ids(s) if i.startswith("f-dup")) == ["f-dup-0", "f-dup-1", "f-dup-2"]
    for n in range(3):
        if f"f-dup-{n}" != keep:
            assert s.get(f"f-dup-{n}").to_dict() == before[f"f-dup-{n}"]
    solo = s.get("f-solo")  # the later write is kept (K7), the run's own changes are undone
    assert solo.body == "Seen on the product page." and solo.tags == ["catalogue"]
    assert solo.evidence_for == before["f-solo"]["evidence_for"] + [f"{new[4]}:0"]
    assert solo.status == "hypothesis" and "stats" not in (solo.meta.get("swm3") or {})
    assert solo.confidence == 0.42 and out["conflicts"] == ["f-solo:confidence"]  # both wrote it: the later value stays
    assert set(active_set(s.repo.view)) == {i for i, d in before.items() if d["status"] != "retired"}


# ------------------------------------------------------------------------------------------------ surviving mutants
def test_a_conditional_entry_is_never_promoted(tmp_path):
    """K6. One clause of the entry holds in some episodes only (marked conditional, no machine condition because
    the entry has two clauses); it cites two learning episodes and nothing contradicts it: it stays provisional."""
    s = Stream(tmp_path)
    off = []
    for n in range(8):
        ev = s.episode([("get_slack/list", "ok" if n % 2 else "err:401"), ("get_gmail/messages", "ok")])
        if not n % 2:
            off.append(ev)
    s.entry("f-both", "A workspace can have Gmail connected while Slack answers 401",
            evidence=[f"{off[0]}:0", f"{off[0]}:1", f"{off[1]}:0", f"{off[1]}:1"])
    s.run()
    e = s.get("f-both")
    st = e.meta["swm3"]["stats"]
    assert e.meta["swm3"]["conditional"] and e.scope.where == {}
    assert st["promotion_support"] >= 2 and st["contradicting_episodes"] == 0 and e.confidence >= 0.7
    assert e.status == "hypothesis"


def test_an_entry_inconsistent_with_a_successful_episode_gives_no_probe(tmp_path):
    """K8. Served to a full-score episode that then showed the opposite of what it claims: not a probe."""
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/tax", "value:9"), ("get_shop/stock", "ok")]) for _ in range(2)]
    s.entry("f-tax", "The tax rate lookup gives 7 percent", evidence=[f"{evs[0]}:0"], claim=("get_shop/tax", "value:7"))
    s.entry("f-stock", "The stock lookup works", evidence=[f"{evs[0]}:1"], claim=("get_shop/stock", "ok"))
    s.entry("f-text", "Gift wrapping costs extra", evidence=[evs[0]])
    s.flush()
    s.episode([("get_shop/tax", "value:9"), ("get_shop/stock", "ok")], instruction="tax rate and stock lookup",
              served=["f-tax", "f-stock", "f-text"], score=1.0)
    E = s.evidence()
    probes, stats = build_probes(E, s.repo.view, ConsolidationConfig(), lambda e: claims_of(e, E))
    assert [p.need for p in probes] == ["f-stock"]
    assert (stats["served"], stats["inconsistent"], stats["unjudged"], stats["probes"]) == (3, 1, 1, 1)


def test_two_violations_are_not_an_outlier(tmp_path):
    """K13. One violated episode in twelve is an unreliable observation; two are not."""
    def decide(bad):
        s = Stream(tmp_path / str(len(bad)))
        for n in range(12):
            s.episode([("get_shop/stock", "err:timeout" if n in bad else "ok")])
        E = s.evidence()
        c = Claim("get_shop/stock", "ok", True)
        return diagnose(E, c, Scope(paths=["shop"]), evaluate(E, c, Scope(paths=["shop"])), ConsolidationConfig()).kind
    assert decide({4}) == "unreliable_observation"
    assert decide({4, 8}) == "latent_condition"


def test_an_entry_a_past_success_needed_is_not_quarantined(tmp_path):
    """The gate also covers withdrawals: an entry that a past full-score episode was served and that held there is
    not quarantined on low confidence -- it stays served, marked contested, with a re-test target."""
    s = Stream(tmp_path)
    a = s.episode([("get_shop/tax", "value:7")], instruction="what tax rate applies", score=1.0)
    s.episode([("get_shop/tax", "value:9")], instruction="what tax rate applies", score=0.0)
    s.entry("f-tax", "The tax rate lookup gives 7 percent", evidence=[f"{a}:0"], claim=("get_shop/tax", "value:7"))
    rep = s.run()
    e = s.get("f-tax")
    assert rep["retention"]["probes"] == 1 and rep["retention"]["retention"] == 1.0
    assert layer_of(e) == "H" and e.status == "contradicted" and e.confidence == pytest.approx(0.375)
    blocked = ops(rep, "quarantine_blocked")
    assert blocked and blocked[0]["ids"] == ["f-tax"] and blocked[0]["why"] == ["retention"]
    assert "f-tax" in served_ids(s, "what tax rate applies")
    assert [t for t in rep["learning_targets"] if t["type"] == "retest" and t["entries"] == ["f-tax"]]
    assert s.run()["status"] == "no_change"


def test_a_run_that_loses_probes_is_retried_with_the_entries_held(tmp_path):
    """Run-level backstop. With the per-operation check on quarantine switched off the first attempt quarantines an
    entry a past success needed (retention 0): that attempt is discarded and the run repeated with the entry held."""
    s = Stream(tmp_path)
    a = s.episode([("get_shop/tax", "value:7")], instruction="what tax rate applies", score=1.0)
    s.episode([("get_shop/tax", "value:9")], instruction="what tax rate applies", score=0.0)
    s.entry("f-tax", "The tax rate lookup gives 7 percent", evidence=[f"{a}:0"], claim=("get_shop/tax", "value:7"))
    rep = s.run(ConsolidationConfig(disable=frozenset({"quarantine_gate"})))
    assert rep["status"] == "committed" and rep["retention"]["retention"] == 1.0
    assert rep["retention"]["retries"] == [{"retention": 0.0, "lost": 1, "held": ["f-tax"]}]
    assert layer_of(s.get("f-tax")) == "H" and ops(rep, "quarantine_blocked") and not ops(rep, "quarantine")
    # no retry allowed: the run aborts and nothing is written
    s2 = Stream(tmp_path / "abort")
    a = s2.episode([("get_shop/tax", "value:7")], instruction="what tax rate applies", score=1.0)
    s2.episode([("get_shop/tax", "value:9")], instruction="what tax rate applies", score=0.0)
    s2.entry("f-tax", "The tax rate lookup gives 7 percent", evidence=[f"{a}:0"], claim=("get_shop/tax", "value:7"))
    s2.flush()
    head = s2.repo.head
    rep2 = s2.run(ConsolidationConfig(disable=frozenset({"quarantine_gate"}), retention_retries=0))
    assert rep2["status"] == "aborted_retention" and s2.repo.head == head and layer_of(s2.get("f-tax")) == "H"
    assert rep2["aborted"]["ops_by_type"]["quarantine"] == 1


def test_no_copy_of_a_real_store_is_left_in_the_source(tmp_path):
    src = tmp_path / "src"
    s = Stream(src)
    s.episode([("get_shop/stock", "ok")])
    s.entry("f-stock", "Stock lookups work", evidence=["syn:ep0001:0"], claim=("get_shop/stock", "ok"))
    s.flush()
    files = sorted(str(p.relative_to(src)) for p in src.rglob("*") if p.is_file() and ".git" not in p.parts)
    shutil.copytree(src, tmp_path / "ref")
    out = offline_run(src, tmp_path / "out")
    assert out["second_run"]["status"] == "no_change"
    assert files == sorted(str(p.relative_to(src)) for p in src.rglob("*") if p.is_file() and ".git" not in p.parts)
    assert not (src / "consolidation").exists()
