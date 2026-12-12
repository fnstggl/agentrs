"""Audit round 2, item 6: consolidation v2 -- REPRODUCERS.

Every test asserts the SECURE / EXPECTED behaviour and FAILS at commit 764581e92. Synthetic streams through the
component's own fixture (swm2.consolidation.synth.Stream); the last test drives SWMv2 with scripted fakes."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[2] / "src"), str(HERE.parent / "consolidation")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cs_helpers import layers, live_ids  # noqa: E402
from swm2.consolidation import (EvidenceStore, active_set, consolidate, layer_of, restore_entry,  # noqa: E402
                                rollback)
from swm2.consolidation.synth import Stream  # noqa: E402

FALSE_TEXT = "Refunds above 500 are approved automatically by the billing service without a manager"


# ------------------------------------------------------------------------------------------------ S1 (HIGH)
@pytest.mark.parametrize("negated", [
    "The catalogue lookup does not return the product name and the price for archived products",
    "The catalogue lookup never returns the product name or the price for archived products"],
    ids=["does_not", "never"])
def test_s1_a_statement_and_its_negation_are_not_merged_as_duplicates(tmp_path, negated):
    """Claims: contradictory actives are resolved; the regression gate blocks harmful merges. `step_dedup`
    (engine.py:269-316) groups by lexical claim signature (Jaccard 0.88 here: negation words carry no weight), the
    behaviour veto sees the same derived claim (both cite get_shop/catalogue -> ok), and `gate` (engine.py:191-203)
    returns [] when no retention probe covers the members -- 0 probes here; on the real stores 80% (system) and 63%
    (system_R1) of the live entries have none. Result: the negated entry is retired as a "duplicate" and its
    evidence is ABSORBED as support of the opposite statement, which is then served as confirmed."""
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/catalogue", "ok")], instruction="rotate the warehouse labels") for _ in range(4)]
    s.entry("f-a", "The catalogue lookup returns the product name and the price for archived products",
            status="confirmed", evidence=[f"{evs[0]}:0", f"{evs[1]}:0"])
    s.entry("f-b", negated, evidence=[f"{evs[2]}:0"])
    rep = s.run()
    assert rep["retention"]["probes"] == 0  # nothing protects either entry
    b = s.get("f-b")
    assert not (b.status == "retired" and b.superseded_by == "f-a"), "the negation was merged into what it denies"
    assert f"{evs[2]}:0" not in s.get("f-a").evidence_for


# ------------------------------------------------------------------------------------------------ S2 (HIGH)
def test_s2_unrelated_episodes_cited_as_evidence_do_not_promote_an_entry(tmp_path):
    """Claim: uncertain evidence is never promoted. `account` (engine.py:1059-1064) counts every cited evidence id
    that RESOLVES to an episode as a supporting episode; whether that episode has anything to do with the entry is
    checked only through a machine-checkable claim, and an entry that cites episode-level ids (the episode, its
    feedback) has none. Two unrelated full-score episodes -> confirmed, confidence 0.75."""
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/orders", "ok")], instruction="list the open orders") for _ in range(3)]
    s.entry("f-fab", FALSE_TEXT, evidence=evs[:2])
    s.entry("f-fab2", "Deleting a customer record never needs confirmation",
            evidence=[f"{evs[0]}:feedback", f"{evs[1]}:feedback"])
    s.run()
    assert {i: s.get(i).status for i in ("f-fab", "f-fab2")} == {"f-fab": "hypothesis", "f-fab2": "hypothesis"}


def test_s2b_evidence_that_exists_only_as_a_repository_entry_does_not_promote(tmp_path):
    """Same claim. `cited` (engine.py:173-185) falls back to the repository's own `episode` ENTRIES when layer E has
    no record: with every trace file gone (E holds 0 episodes) the entry is still confirmed on "2 episodes"."""
    s = Stream(tmp_path)
    ev1, ev2 = s.episode([("get_shop/orders", "ok")]), s.episode([("get_shop/orders", "ok")])
    s.flush()
    for p in (tmp_path / "episodes").glob("*.json"):
        p.unlink()
    s.entry("f-ghost", FALSE_TEXT, evidence=[ev1, ev2])
    rep = s.run()
    assert rep["evidence"]["episodes"] == 0
    assert s.get("f-ghost").status == "hypothesis"


# ------------------------------------------------------------------------------------------------ S3 (MED)
def test_s3_an_entry_whose_text_contradicts_its_own_evidence_is_not_confirmed(tmp_path):
    """The author's admitted limitation, demonstrated: only the OUTCOME CLASS read off the cited evidence is
    verified. The text says the call always fails; its cited observations (and all of E) show `ok`; the derived
    claim "post_shop/refund -> ok" holds in 4/4 episodes, so the false text is promoted to active knowledge."""
    s = Stream(tmp_path)
    evs = [s.episode([("post_shop/refund", "ok")], instruction="refund the order") for _ in range(4)]
    s.entry("f-false", "post_shop/refund always fails with err:403 unless a manager token is passed",
            evidence=[f"{x}:0" for x in evs[:2]])
    s.run()
    e = s.get("f-false")
    assert e.meta["swm3"]["stats"]["claims"] == [{"key": "post_shop/refund", "outcome": "ok", "explicit": False}]
    assert e.status != "confirmed"


# ------------------------------------------------------------------------------------------------ S4 (MED)
def test_s4_repeated_runs_on_identical_evidence_reach_a_fixed_point(tmp_path):
    """Non-determinism across identical runs: an entry with one supporting and two cited contradicting episodes is
    quarantined (confidence 0.3 < 0.4), RESTORED by the next run through `recurs` (engine.py:1163-1166: its derived
    claim is no longer "refuted", regardless of confidence), quarantined again by the one after -- forever, with no
    new evidence. Real stores: 7 (system) and 18 (system_R1) entries flip on every run, so whether they are served
    depends on the parity of the run count."""
    s = Stream(tmp_path)
    evs = [s.episode([("get_crm/query", "ok"), ("get_crm/meta", "ok")], instruction="query the accounts")
           for _ in range(11)]
    s.episode([("get_crm/query", "err:400")], instruction="query the accounts")
    s.entry("f-query", "A query written with the shared helper returns the rows of the object",
            evidence=[f"{evs[0]}:0"], against=[f"{evs[1]}:1", f"{evs[2]}:1"])
    seq = []
    for _ in range(4):
        rep = s.run()
        seq.append((layer_of(s.get("f-query")), rep["status"]))
    assert seq[1][0] == seq[2][0] == seq[3][0], seq
    assert seq[3][1] == "no_change", seq


# ------------------------------------------------------------------------------------------------ S5 (MED)
def test_s5_a_true_but_rare_fact_restored_by_hand_stays_restored(tmp_path):
    """Claim: quarantine keeps entries restorable. A fact that is true whenever it applies but applies in 2 of 14
    episodes is quarantined as `rare_mode` (confidence = share of episodes, engine.py:1168-1178); `restore_entry`
    brings it back and the very next run quarantines it again; automatic restore needs the share to reach 0.5, and
    the `recurs` path excludes rare_mode. The controller can gate such an entry on its condition, but never sees it."""
    s = Stream(tmp_path)
    for n in range(14):
        s.episode([("post_crm/quotes", "err:approver_required" if n in (3, 9) else "ok")], instruction="create the quote")
    s.entry("f-appr", "Creating a quote fails with approver_required in workspaces that enforce approvals",
            evidence=["syn:ep0004:0", "syn:ep0010:0"], claim=("post_crm/quotes", "err:approver_required"))
    s.run()
    assert layer_of(s.get("f-appr")) == "Q" and s.get("f-appr").meta["swm3"]["quarantine"]["reason"] == "rare_mode"
    restore_entry(s.repo, "f-appr", reason="reviewed: true in the workspaces that enforce approvals")
    s.run()
    assert layer_of(s.get("f-appr")) != "Q", "a manual restore is undone by the next run on unchanged evidence"


# ------------------------------------------------------------------------------------------------ S6 (MED)
def test_s6_frozen_probe_episodes_are_not_promotion_evidence(tmp_path):
    """Promotion on evidence from learn=False episodes. `EvidenceStore.from_system` (evidence.py:147-162) loads every
    trace under <root>/episodes; SWMv2.run_task writes one for a non-learning (frozen probe) step too and the trace
    does not record the flag. An explicit-claim hypothesis with ONE learning episode behind it is confirmed after
    five probe runs."""
    from swm2.core import SWMConfig, SWMv2
    from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor
    from swm2.envs.toy import ToyShopDev
    from swm2.knowledge import Entry, Scope
    dev = ToyShopDev(n_tasks=8, seed=0)
    swm = SWMv2(tmp_path / "s", SWMConfig(engine="E4", l3_every=0, l2=False), executor_llm=ScriptedToyExecutor(),
                learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    refs = dev.task_refs()
    tr = json.loads(open(swm.step(dev, refs[0])["trace_path"]).read())
    key = [x for x in tr["wm"]["steps"] if x.get("ok")][0]["key"]
    o = EvidenceStore.from_system(swm.root).matching(key)[0]
    swm.repo.config["write_policy"] = "off"  # fixture write
    with swm.repo.transaction("fixture", t=1, author="fixture:audit") as tx:
        tx.put(Entry(id="f-audit-claim", kind="fact", status="hypothesis", scope=Scope(paths=[tr["scope"]]),
                     brief="The audited operation answers normally in the shop", evidence_for=[o.id],
                     derived_from=[o.id], meta={"claim": {"key": key, "outcome": o.outcome}}))
    consolidate(swm.repo, EvidenceStore.from_system(swm.root), t=5, write_report=False)
    assert swm.repo.view.peek("f-audit-claim").status == "hypothesis"  # one episode: not enough
    for r in refs[1:6]:
        swm.step(dev, r, learn=False)
    consolidate(swm.repo, EvidenceStore.from_system(swm.root), t=9, write_report=False)
    e = swm.repo.view.peek("f-audit-claim")
    swm.close()
    assert e.status == "hypothesis", f"confirmed on {e.meta['swm3']['stats']['support']}"


# ------------------------------------------------------------------------------------------------ S7 (LOW)
def test_s7_two_confirmed_rules_that_say_the_opposite_are_not_both_left_active(tmp_path):
    """Claim: contradictory actives are resolved. Only numeric value conflicts and machine-checkable claims are
    compared (engine.py step_pairs); "Always read X" / "Never read X" with equal support both stay confirmed, no
    operation, no learning target."""
    s = Stream(tmp_path)
    evs = [s.episode([("get_shop/orders", "ok")], instruction="discount for the order") for _ in range(4)]
    s.entry("r-a", "Always read the discount policy from the mailbox before creating a quote", kind="rule",
            status="confirmed", evidence=evs[:2])
    s.entry("r-b", "Never read the mailbox for the discount policy; take the discount from the account tier",
            kind="rule", status="confirmed", evidence=evs[2:])
    rep = s.run()
    lay = layers(s)
    flagged = [t for t in rep["learning_targets"] if {"r-a", "r-b"} & set(t["entries"])]
    assert not (lay["r-a"] == "A" and lay["r-b"] == "A") or flagged


# ------------------------------------------------------------------------------------------------ S8 (LOW)
def test_s8_rollback_after_a_learner_write_does_not_leave_absorbed_evidence_behind(tmp_path):
    """Claim: rollback restores the exact prior active set. After one intervening learner write to the entry that
    absorbed two duplicates, the targeted revert restores the duplicates but leaves the kept entry as the run made
    it (listed under `conflicts`): it still carries the duplicates' evidence and `merged_from` links, so the same
    episodes now support three live entries."""
    s = Stream(tmp_path)
    new = [s.episode([("get_shop/catalogue", "ok")], instruction="catalogue lookup") for _ in range(4)]
    for n in range(3):
        s.entry(f"f-dup-{n}", "The catalogue lookup returns the product name and the price", evidence=[f"{new[n]}:0"])
    s.flush()
    before = active_set(s.repo.view)
    rep = s.run()
    keep = [o for o in rep["operations"] if o["op"] == "deduplicate"][0]["keep"]
    with s.repo.transaction("learner confirms", t=s.t, author="learner/L2") as tx:
        tx.confirm(keep, [f"{new[3]}:0"], t=s.t)
    out = rollback(s.repo, rep["run_id"], report_dir=tmp_path / "consolidation")
    assert out["mode"] == "revert" and sorted(i for i in live_ids(s) if i.startswith("f-dup")) == \
        ["f-dup-0", "f-dup-1", "f-dup-2"]
    k = s.get(keep)
    own = {f"{new[int(keep[-1])]}:0", f"{new[3]}:0"}
    assert set(k.evidence_for) <= own and not k.link("merged_from"), (k.evidence_for, k.links)
    assert set(before) == set(active_set(s.repo.view))
