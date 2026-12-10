"""Per-transaction git authorship: every commit names its writer, a hand edit can never pass for a learner write,
and ``authorship_report`` gives the criterion-A check (no human-authored commits / content)."""
from __future__ import annotations

import os
import subprocess

from conftest import rule

from swm2.knowledge import (AUTHOR_EMAIL_DOMAIN, HAND_EDIT_AUTHOR, Repository, authorship_report, git_identity)
from swm2.knowledge.gitstore import IDENTITY


def idents(r: Repository) -> list[tuple[str, str, str, str]]:
    """(author, author email, committer, committer email), newest first."""
    out = subprocess.run(["git", "-C", str(r.root), "log", "--format=%an|%ae|%cn|%ce"], capture_output=True,
                         text=True, check=True).stdout
    return [tuple(x.split("|")) for x in out.splitlines()]


def raw_commit(r: Repository, name: str, email: str, msg: str) -> str:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull, "GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email,
           "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email}
    subprocess.run(["git", "-C", str(r.root), "commit", "-q", "-am", msg], env=env, check=True)
    return subprocess.run(["git", "-C", str(r.root), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def test_identity_mapping():
    assert git_identity("learner/L2") == ("learner:L2", f"learner.l2@{AUTHOR_EMAIL_DOMAIN}")
    assert git_identity("learner:E4") == ("learner:E4", f"learner.e4@{AUTHOR_EMAIL_DOMAIN}")
    assert git_identity("consolidation:L3")[0] == "consolidation:L3"
    assert git_identity("bench") == ("bench", f"bench@{AUTHOR_EMAIL_DOMAIN}")
    assert git_identity("Eve <eve@example.com>")[0] == "eve-eve-example-com"  # no '<' '>' (git forbids them)
    assert git_identity("")[0] == "unknown"


def test_transaction_author_is_git_author_and_committer(repo):
    with repo.transaction("learner write", t=1, author="learner:E4") as tx:
        tx.add(rule("r-a", "A holds", ["a"]))
    with repo.transaction("legacy-style author", t=2, author="learner/L2") as tx:
        tx.add(rule("r-b", "B holds", ["a"]))
    with repo.transaction("review", t=3, author="reviewer:audit-1") as tx:
        tx.confirm("r-a", "e1")
    with repo.transaction("default author", t=4) as tx:
        tx.add(rule("r-c", "C holds", ["a"]))
    dom = AUTHOR_EMAIL_DOMAIN
    assert idents(repo) == [
        ("learner", f"learner@{dom}", "learner", f"learner@{dom}"),
        ("reviewer:audit-1", f"reviewer.audit-1@{dom}", "reviewer:audit-1", f"reviewer.audit-1@{dom}"),
        ("learner:L2", f"learner.l2@{dom}", "learner:L2", f"learner.l2@{dom}"),
        ("learner:E4", f"learner.e4@{dom}", "learner:E4", f"learner.e4@{dom}"),
        ("system:init", f"system.init@{dom}", "system:init", f"system.init@{dom}"),
    ]
    j = repo.journal()
    # the journal keeps the author string as given (backwards compatible) and adds the git author
    assert [(x["author"], x["git_author"]) for x in j] == [
        ("learner:E4", "learner:E4"), ("learner/L2", "learner:L2"), ("reviewer:audit-1", "reviewer:audit-1"),
        ("learner", "learner")]
    log = subprocess.run(["git", "-C", str(repo.root), "log", "--format=%B"], capture_output=True, text=True).stdout
    assert "author: learner/L2" in log  # commit message line unchanged


def test_hand_edit_is_always_human(small_repo):
    r = small_repo
    p = r.root / "entries" / "rule" / "r-exchange.md"
    p.write_text(p.read_text().replace("brief: Exchanges need the receipt", "brief: Exchanges need a receipt"))
    res = r.commit_working_tree("pretends to be the learner", t=60, author="learner/L2")
    assert res.changed == ["r-exchange"]
    name, email, cname, cemail = idents(r)[0]
    assert (name, cname) == (HAND_EDIT_AUTHOR, HAND_EDIT_AUTHOR) and email == cemail == git_identity(HAND_EDIT_AUTHOR)[1]
    j = r.journal()[-1]
    assert j["author"] == HAND_EDIT_AUTHOR and j["git_author"] == HAND_EDIT_AUTHOR and j["claimed_author"] == "learner/L2"
    # the default claim is unchanged too
    p.write_text(p.read_text().replace("brief: Exchanges need a receipt", "brief: Exchanges need the receipt"))
    r.commit_working_tree("coding agent session")
    assert idents(r)[0][0] == HAND_EDIT_AUTHOR and r.journal()[-1]["claimed_author"] == "coding-agent"


def test_authorship_report_classes_and_content(small_repo):
    r = small_repo  # init (system) + seed (learner)
    rep = authorship_report(r)
    assert rep["by_class"] == {"learner": 1, "system": 1} and rep["no_human_commits"] and rep["no_human_content"]
    assert rep["content_by_class"] == {"learner": 5} and rep["content_files"] == 5
    # a hand edit: human commit, human content
    p = r.root / "entries" / "rule" / "r-exchange.md"
    p.write_text(p.read_text().replace("brief: Exchanges need the receipt", "brief: Exchanges need a receipt"))
    hand = r.commit_working_tree("hand edit", t=61).snapshot_id
    rep = authorship_report(r)
    assert rep["human_commits"] == [hand] and rep["shas_by_class"]["human"] == [hand]
    assert rep["human_content"] == ["entries/rule/r-exchange.md"] and not rep["no_human_content"]
    assert rep["content_by_class"] == {"human": 1, "learner": 4}
    # the learner rewrites the entry: the human commit stays in history, the human content is gone
    with r.transaction("learner rewrite", t=62, author="learner:E4") as tx:
        tx.edit("r-exchange", brief="Exchanges need the receipt or the order number")
    rep = authorship_report(r)
    assert not rep["no_human_commits"] and rep["no_human_content"]
    assert rep["by_class"] == {"human": 1, "learner": 2, "system": 1}
    assert rep["by_author"]["learner:E4"] == 1 and rep["by_author"][HAND_EDIT_AUTHOR] == 1
    # restoring the hand-edited snapshot brings the human content back; the restore commit is not its author
    r.restore(hand)
    rep = authorship_report(r)
    assert idents(r)[0][0] == "system:restore" and rep["by_class"]["system"] == 2
    assert rep["human_content"] == ["entries/rule/r-exchange.md"]
    assert rep["committer_mismatch"] == []


def test_authorship_report_flags_commits_made_outside_the_package(small_repo):
    r = small_repo
    p = r.root / "entries" / "rule" / "r-loan-cap.md"
    p.write_text(p.read_text().replace("5000", "7000"))
    ext = raw_commit(r, "Alice Example", "alice@example.com", "manual fix")
    p.write_text(p.read_text().replace("7000", "7500"))
    legacy = raw_commit(r, IDENTITY[0], IDENTITY[1], "old-style commit")
    rep = authorship_report(Repository.open(r.root))
    assert rep["by_class"]["external"] == 1 and rep["unattributed_commits"] == 1
    assert rep["human_commits"] == [ext]  # unattributed (legacy identity) is reported apart, not as human
    assert rep["content_by_class"].get("unattributed") == 1 and rep["no_human_content"]
    assert rep["shas_by_class"]["unattributed"] == [legacy]
