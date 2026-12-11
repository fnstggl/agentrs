"""Crash recovery never moves HEAD; restore(..., mode="reset") resumes from a checkpoint with the checkpoint's own
head sha (no restore commit)."""
from __future__ import annotations

import dataclasses
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import rule

from swm2.knowledge import Repository

SRC = Path(__file__).resolve().parents[3]

CRASH = r"""
import os, signal, sys, time
from swm2.knowledge import Entry, Repository, Scope
from swm2.knowledge.gitstore import Git
root, mode = sys.argv[1], sys.argv[2]
r = Repository.open(root)
if mode == "commit_then_crash":  # a task that committed (like an L0 episode record) before it was killed
    with r.transaction("L0 episode 7", t=7, author="learner/L0") as tx:
        tx.add(Entry(id="e-ep7", kind="episode", brief="episode 7", status="confirmed"))

def killed(self, message, allow_empty=False):
    if mode == "git_killed":  # git itself died inside the commit: index updated, its lock file left behind
        self.run("add", "-A")
        lock = self.root / ".git" / "index.lock"
        lock.write_bytes(b"")
        os.utime(lock, (time.time() - 60, time.time() - 60))
    os.kill(os.getpid(), signal.SIGKILL)  # files and journal line written, commit never made

Git.commit_all = killed
with r.transaction("doomed L2 write", t=8, author="learner/L2") as tx:
    tx.edit("r-exchange", brief="Exchanges need nothing")
    tx.add(Entry(id="r-new", kind="rule", brief="never committed", scope=Scope(paths=["a"])))
    tx.set_briefing("retail", "never committed briefing")
"""


def crash(root: Path, mode: str) -> None:
    env = {"PYTHONPATH": str(SRC), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    p = subprocess.run([sys.executable, "-c", CRASH, str(root), mode], capture_output=True, text=True, env=env,
                       timeout=120)
    assert p.returncode == -signal.SIGKILL, p.stderr[-2000:]


def state(view):
    return {i: dataclasses.asdict(view.peek(i)) for i in view.ids()}, view.briefings()


def assert_journal_consistent(r: Repository) -> None:
    """One journal line per transaction commit, in order; each names its commit's parent and message; the file
    on disk equals the committed one."""
    commits = list(reversed(r.history(limit=10 ** 6)))[1:]  # oldest first, without the init commit
    lines = r.journal()
    assert len(lines) == len(commits)
    for line, c in zip(lines, commits, strict=True):
        assert line["parent"] == r.git.out("rev-parse", c.snapshot_id + "^")
        assert line["message"] == c.message.split("\n")[0]
    assert r.git.run("show", "HEAD:journal.jsonl") == (r.root / "journal.jsonl").read_bytes()


@pytest.mark.parametrize("mode", ["before_commit", "git_killed"])
def test_crash_between_write_and_commit_keeps_head(small_repo, mode):
    r = small_repo
    head, st, digest, tree = r.head, state(r.view), r.content_digest(), r.tree_id()
    journal = (r.root / "journal.jsonl").read_bytes()
    n_commits = len(r.history())
    crash(r.root, mode)
    assert r.git.is_dirty() and (r.root / ".knowledge.lock").exists()  # the dead writer's leftovers
    assert (r.root / "entries" / "rule" / "r-new.md").exists()
    r2 = Repository.open(r.root)
    # head unchanged, no commit added
    assert r2.recovered and r2.head == head and len(r2.history()) == n_commits
    # content identical: entries, briefings, tree, digest, files on disk
    assert state(r2.view) == st and r2.tree_id() == tree and r2.content_digest() == digest
    assert not r2.git.is_dirty() and not (r2.root / "entries" / "rule" / "r-new.md").exists()
    assert not (r2.root / "briefings" / "retail.md").exists()
    # journal consistent: the uncommitted line is gone, the file equals the committed journal
    assert (r2.root / "journal.jsonl").read_bytes() == journal
    assert_journal_consistent(r2)
    rec = r2.recovery
    assert rec["head"] == head and {"journal.jsonl", "entries/rule/r-new.md"} <= set(rec["discarded_paths"])
    assert rec["stale_git_locks"] == ([".git/index.lock"] if mode == "git_killed" else [])
    assert not (r2.root / ".git" / "index.lock").exists() and not (r2.root / ".knowledge.lock").exists()
    # writing continues from the same head
    with r2.transaction("after recovery", t=9) as tx:
        tx.add(rule("r-after", "after the crash", ["a"]))
    assert r2.journal()[-1]["parent"] == head
    assert_journal_consistent(r2)


def test_mid_task_kill_then_resume_from_checkpoint(small_repo):
    """The integrated system's case: a task commits, is killed mid-write, and the system resumes from its last
    checkpoint. Recovery leaves HEAD at the task's commit; restore(mode="reset") then brings back the checkpoint
    with its own head sha -- the same head, tree, content digest and journal as at the checkpoint."""
    r = small_repo
    ckpt, digest, tree = r.head, r.content_digest(), r.tree_id()
    crash(r.root, "commit_then_crash")
    r2 = Repository.open(r.root)
    l0 = r2.head
    assert l0 != ckpt and "e-ep7" in r2 and r2.recovered and r2.recovery["head"] == l0  # recovery kept HEAD
    assert r2.restore(ckpt, mode="reset") == ckpt
    assert r2.head == ckpt and r2.tree_id() == tree and r2.content_digest() == digest and "e-ep7" not in r2
    assert r2.last_restore["new_commit"] is False and r2.discarded_heads() == [l0]
    assert "e-ep7" in r2.view_at(l0)  # the task's commit is kept in git, not on the branch
    assert_journal_consistent(r2)
    assert Repository.open(r2.root).head == ckpt


def test_restore_reset_mode(small_repo):
    r = small_repo
    x, dx, sx = r.head, r.content_digest(), state(r.view)
    with r.transaction("later 1", t=20) as tx:
        tx.add(rule("r-later", "later rule", ["a"]))
    with r.transaction("later 2", t=21) as tx:
        tx.set_briefing("a", "A briefing")
    y = r.head
    # default mode is unchanged: a restore commit, and none when the tree already equals the snapshot
    rc = r.restore(x)
    assert rc not in (x, y) and r.last_restore["new_commit"] and r.content_digest() == dx
    assert r.restore(x) == rc and r.last_restore["new_commit"] is False
    # reset mode: back to x's own sha (rc's tree equals x's; the branch simply moves back)
    assert r.restore(x, mode="reset") == x and r.head == x and state(r.view) == sx
    assert r.discarded_heads() == [rc] and r.last_restore["discarded_ref"] == f"refs/swm2/discarded/{rc}"
    assert "r-later" in r.view_at(y) and r.view_at(y).briefing("a")  # nothing lost from git
    assert_journal_consistent(r)
    assert r.restore(x, mode="reset") == x and r.last_restore["discarded_ref"] is None  # no-op
    # a snapshot that is not an ancestor of HEAD cannot be reached by moving back: restore commit instead
    z = r.restore(y, mode="reset")
    assert z not in (x, y, rc) and r.tree_id() == r.tree_id(y) and r.last_restore["new_commit"]
    assert "fallback" in r.last_restore
    r.rollback(1, mode="reset")
    assert r.head == x
    with pytest.raises(ValueError):
        r.restore(x, mode="hard")
