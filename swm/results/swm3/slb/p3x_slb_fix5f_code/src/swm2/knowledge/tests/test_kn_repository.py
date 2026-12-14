from __future__ import annotations

import dataclasses
import json
import os

import pytest
from conftest import rule

from swm2.knowledge import Entry, LockError, Repository, ValidationError
from swm2.knowledge.gitstore import Git, GitError


def state(view):
    return {i: dataclasses.asdict(view.peek(i)) for i in view.ids()}, view.briefings()


def test_init_layout_and_commit(small_repo):
    r = small_repo
    root = r.root
    assert (root / "entries" / "rule" / "r-refund-card.md").is_file()
    assert (root / "entries" / "fact" / "f-overseas.md").is_file()
    assert (root / "KNOWLEDGE.md").is_file() and (root / "repo.json").is_file()
    assert not r.git.is_dirty()
    hist = r.history()
    assert [h.message.split("\n")[0] for h in hist] == ["seed", "init knowledge repository"]
    j = r.journal()
    assert len(j) == 1 and j[0]["t"] == 10 and sorted(j[0]["changed"]) == sorted(r.view.ids())
    assert r.get("r-refund-card").first_seen_t == 10  # defaulted from the transaction's tick
    with pytest.raises(FileExistsError):
        Repository.init(root)
    assert len(Repository.init(root, exist_ok=True)) == 5


def test_validation_failure_writes_nothing(small_repo):
    r = small_repo
    head, before = r.head, state(r.view)
    with pytest.raises(ValidationError) as ei:
        with r.transaction("bad", t=11) as tx:
            tx.add(rule("r-ok", "fine", ["a"]))
            tx.add(rule("r-bad", "x" * 400, ["a"]))
    assert "max 300" in str(ei.value)
    assert r.head == head and state(r.view) == before and not r.git.is_dirty()
    assert not (r.root / "entries" / "rule" / "r-ok.md").exists()
    assert not (r.root / ".knowledge.lock").exists()


def test_exception_in_block_rolls_back(small_repo):
    r = small_repo
    head = r.head
    with pytest.raises(RuntimeError):
        with r.transaction("boom") as tx:
            tx.add(rule("r-new", "new", ["a"]))
            raise RuntimeError("learner crashed")
    assert r.head == head and "r-new" not in r
    with r.transaction("after") as tx:  # the lock was released
        tx.add(rule("r-new", "new", ["a"]))
    assert "r-new" in r


def test_failure_during_git_commit_restores_tree(small_repo, monkeypatch):
    r = small_repo
    head, before = r.head, state(r.view)

    def broken(self, message, allow_empty=False):
        raise GitError("disk full (simulated)")

    monkeypatch.setattr(Git, "commit_all", broken)
    with pytest.raises(GitError):
        with r.transaction("will fail") as tx:
            tx.edit("r-loan-cap", brief="Personal loan limit is 9000 USD")
            tx.add(rule("r-other", "other", ["a"]))
    monkeypatch.undo()
    assert r.head == head and state(r.view) == before
    assert not r.git.is_dirty()
    assert not (r.root / "entries" / "rule" / "r-other.md").exists()
    assert Repository.open(r.root).get("r-loan-cap").brief == "Personal loan limit is 5000 USD"


def test_crash_between_write_and_commit_is_recovered_on_open(small_repo):
    r = small_repo
    p = r.root / "entries" / "rule" / "r-loan-cap.md"
    p.write_text(p.read_text().replace("5000", "9999"))  # a half-done write, never committed
    (r.root / "entries" / "rule" / "r-stray.md").write_text("garbage")
    r2 = Repository.open(r.root)
    assert r2.recovered and not r2.git.is_dirty()
    assert r2.get("r-loan-cap").brief == "Personal loan limit is 5000 USD" and "r-stray" not in r2


def test_snapshot_restore_is_exact_and_keeps_history(small_repo):
    r = small_repo
    a = r.head
    tree_a, state_a = r.tree_id(a), state(r.view)
    with r.transaction("b", t=20) as tx:
        tx.confirm("r-refund-card", "e50", t=20, promote=True)
        tx.add(rule("r-b", "B rule", ["banking"]))
        tx.set_briefing("retail", "Retail: refunds to card unless exchange.")
    b = r.head
    state_b = state(r.view)
    with r.transaction("c", t=30) as tx:
        tx.retire("r-b", reason="wrong")
        tx.add(Entry(id="x-1", kind="example", brief="an example", payload={"raw": [1, 2]}, payload_type="t"))
    c = r.head
    assert r.diff(a, c)["added"] == ["r-b", "x-1"] and r.diff(a, c)["modified"] == ["r-refund-card"]
    new = r.restore(a)
    assert new not in (a, b, c)  # restore is a new commit
    assert r.tree_id() == tree_a and state(r.view) == state_a
    assert state(Repository.open(r.root).view) == state_a
    assert not (r.root / "entries" / "example" / "x-1.payload.json").exists()
    assert not (r.root / "briefings" / "retail.md").exists()
    r.restore(b)  # later snapshots are still reachable
    assert state(r.view) == state_b and r.view.briefing("retail").startswith("Retail")
    assert state(r.view_at(c))[0]["x-1"]["payload"] == {"raw": [1, 2]}
    r.rollback(1)  # back to the restored-a state
    assert state(r.view) == state_a


def test_view_at_matches_past_state(small_repo):
    r = small_repo
    s1, st1 = r.head, state(r.view)
    with r.transaction("edit", t=12) as tx:
        tx.edit("r-exchange", brief="Exchanges need the receipt or order number")
    assert state(r.view_at(s1)) == st1
    assert r.view_at(s1).get("r-exchange").brief == "Exchanges need the receipt"
    with pytest.raises(GitError):
        r.view_at("deadbeef")


def test_supersede_drift_history(small_repo):
    r = small_repo
    with r.transaction("policy changed", t=50) as tx:
        tx.supersede("r-loan-cap", rule("r-loan-cap-2", "Personal loan limit is 3000 USD", ["banking/loans"],
                                        derived_from=["e60"]), evidence=["e12", "e60"], note="cap lowered")
    old, new = r.get("r-loan-cap"), r.get("r-loan-cap-2")
    assert old.status == "retired" and old.superseded_by == "r-loan-cap-2" and old.valid_to_t == 50
    assert new.valid_from_t == 50 and new.link("supersedes") == ["r-loan-cap"]
    assert new.drift[0].before == "r-loan-cap" and new.drift[0].evidence == ["e12", "e60"]
    assert set(new.derived_from) >= {"e60", "e12"}
    assert [h.id for h in r.search("loan limit", scope="banking/loans")] == ["r-loan-cap-2"]
    assert "r-loan-cap" in [h.id for h in r.search("loan limit", scope="banking/loans", statuses=None)]
    assert "SUPERSEDED by [r-loan-cap-2]" in r.read("r-loan-cap")
    hist = r.view.history("r-loan-cap-2")
    assert {h["rel"] for h in hist} == {"supersedes", "drift"}
    assert r.view.history("r-loan-cap")[-1]["id"] == "r-loan-cap-2"
    assert r.view.resolve("r-loan-cap") == "r-loan-cap-2"


def test_evidence_ops(small_repo):
    r = small_repo
    with r.transaction("evidence", t=40) as tx:
        tx.confirm("r-exchange", ["e40", "e41"], promote=True)
        tx.contradict("r-global-id", "e42", demote=True)
        tx.record_drift("r-refund-card", before="card only", after="card or wallet", evidence=["e43"])
        tx.link("r-exchange", "related", "r-refund-card")
        tx.confirm("r-exchange", "e2", t=2)  # older evidence: first_seen_t moves back
    e = r.get("r-exchange")
    assert e.status == "confirmed" and e.evidence_for == ["e40", "e41", "e2"]
    assert e.last_confirmed_t == 40 and e.first_seen_t == 2
    g = r.get("r-global-id")
    assert g.status == "contradicted" and g.evidence_against == ["e42"]
    assert r.get("r-refund-card").drift[0].after == "card or wallet"
    assert "evidence: 3 for (e40, e41, e2), 0 against" in r.read("r-exchange")


def test_referential_integrity_and_kind_change(small_repo):
    r = small_repo
    with pytest.raises(ValidationError, match="does not exist"):
        with r.transaction("dangling") as tx:
            tx.link("r-exchange", "related", "r-missing")
    with pytest.raises(ValidationError, match="kind cannot change"):
        with r.transaction("kind") as tx:
            tx.put(rule("r-exchange", "now a fact", ["a"], kind="fact"))
    with pytest.raises(ValidationError, match="cycle"):
        with r.transaction("cycle") as tx:
            tx.edit("r-exchange", status="retired", superseded_by="r-refund-card")
            tx.edit("r-refund-card", status="retired", superseded_by="r-exchange")
    with pytest.raises(ValidationError, match="already exists"):
        with r.transaction("dup") as tx:
            tx.add(rule("r-exchange", "again", ["a"]))
    assert not r.git.is_dirty()


def test_provenance_policy(tmp_path):
    r = Repository.init(tmp_path / "kr", config={"require_provenance_entries": True})
    with pytest.raises(ValidationError, match="derived_from"):
        with r.transaction("x") as tx:
            tx.add(rule("r-a", "A", ["a"], derived_from=["e1"]))
    with r.transaction("x") as tx:
        tx.add(Entry(id="e1", kind="episode", brief="episode 1", meta={"reward": 1}))
        tx.add(rule("r-a", "A", ["a"], derived_from=["e1"]))
    assert Repository.open(r.root).config["require_provenance_entries"] is True


def test_locking(small_repo):
    r = small_repo
    tx = r.transaction("first")
    with pytest.raises(LockError):
        r.transaction("second")
    other = Repository.open(r.root)
    with pytest.raises(LockError):
        other.transaction("other process-like writer")
    tx.rollback()
    with other.transaction("now free") as tx2:
        tx2.add(rule("r-z", "Z", ["a"]))
    assert r.refresh() and "r-z" in r  # the first handle sees the other's commit
    # a stale lock left by a dead process is cleared
    (r.root / ".knowledge.lock").write_text("999999999")
    with r.transaction("after stale lock") as tx3:
        tx3.add(rule("r-y", "Y", ["a"]))
    assert "r-y" in r


def test_noop_transaction(small_repo):
    r = small_repo
    head = r.head
    with r.transaction("nothing") as tx:
        tx.edit("r-exchange", brief="Exchanges need the receipt")  # same value
    assert tx.result.snapshot_id is None and r.head == head


def test_payload_sidecar_lifecycle(repo):
    with repo.transaction("add") as tx:
        tx.add(Entry(id="e7", kind="episode", brief="episode 7", payload={"trace": ["a", "b"]},
                     payload_type="slb.record/v1"))
    p = repo.root / "entries" / "episode" / "e7.payload.json"
    assert json.loads(p.read_text()) == {"trace": ["a", "b"]}
    with repo.transaction("drop payload") as tx:
        tx.edit("e7", payload=None, payload_type="")
    assert not p.exists() and Repository.open(repo.root).get("e7").payload is None


def test_commit_working_tree_adopts_valid_hand_edits(small_repo):
    r = small_repo
    p = r.root / "entries" / "rule" / "r-exchange.md"
    p.write_text(p.read_text().replace("brief: Exchanges need the receipt", "brief: Exchanges need a receipt"))
    (r.root / "notes.txt").write_text("scratch")  # stray file: dropped
    (r.root / "briefings" / "banking.md").write_text("Banking briefing.\n")
    res = r.commit_working_tree("coding agent session 1", t=60)
    assert res.changed == ["r-exchange"] and res.briefings == ["banking"]
    assert r.get("r-exchange").brief == "Exchanges need a receipt" and r.view.briefing("banking")
    assert not (r.root / "notes.txt").exists() and not r.git.is_dirty()
    head = r.head
    p.write_text(p.read_text().replace("brief: Exchanges need a receipt", "brief: " + "y" * 400))
    with pytest.raises(ValidationError):
        r.commit_working_tree("bad session")
    assert r.head == head and "y" * 400 not in p.read_text() and not r.git.is_dirty()
    os.remove(p)
    with pytest.raises(ValidationError, match="retire entries instead"):
        r.commit_working_tree("deleting session")
    assert p.exists()


def test_docket_cap_enforced(tmp_path):
    from swm2.knowledge import SettleCase, open_question
    r = Repository.init(tmp_path / "kr", config={"docket_max_open": 2})
    with r.transaction("q") as tx:
        for n in range(2):
            open_question(tx, f"question {n}?", scope="a", settle=[SettleCase(description="a case")])
    with pytest.raises(ValidationError, match="docket full"):
        with r.transaction("q3") as tx:
            open_question(tx, "question 3?", scope="a", settle=[SettleCase(description="a case")])


def test_lock_excludes_another_process(small_repo, tmp_path):
    import subprocess
    import sys
    import time
    from pathlib import Path
    src = str(Path(__file__).resolve().parents[3])
    ready, release = tmp_path / "ready", tmp_path / "release"
    code = (f"import time,pathlib;from swm2.knowledge import Repository;r=Repository.open({str(small_repo.root)!r});"
            f"tx=r.transaction('child');pathlib.Path({str(ready)!r}).write_text('1');"
            f"t=time.time()\nwhile not pathlib.Path({str(release)!r}).exists() and time.time()-t<60: time.sleep(0.05)\n"
            "tx.rollback()")
    p = subprocess.Popen([sys.executable, "-c", code], env={"PYTHONPATH": src, "PATH": "/usr/bin:/bin"})
    try:
        t0 = time.time()
        while not ready.exists() and time.time() - t0 < 60:
            time.sleep(0.05)
        assert ready.exists()
        with pytest.raises(LockError, match="locked by process"):
            small_repo.transaction("parent")
        assert Repository.open(small_repo.root).get("r-exchange")  # readers are not blocked
    finally:
        release.write_text("1")
        p.wait(timeout=60)
    with small_repo.transaction("parent again") as tx:
        tx.add(rule("r-after-child", "after", ["a"]))
    assert "r-after-child" in small_repo
