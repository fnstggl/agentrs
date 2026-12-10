"""I criterion: a fresh process reloads the repository and serves byte-identical briefs, packages and results,
whatever its hash seed."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from swm2.knowledge import (Repository, SettleCase, deduplicate, find_near_duplicates, open_question,
                            record_contradiction)
from swm2.knowledge.synth import generate

SRC = Path(__file__).resolve().parents[3]

PROBE = r"""
import json, sys
from swm2.knowledge import Repository
r = Repository.open(sys.argv[1])
qs = json.loads(sys.argv[2])
out = {
  "head": r.head,
  "catalog": [f"[{i}] {r.view.peek(i).brief}" for i in r.view.ids()],
  "packages": [r.package(task=q["text"], scope=q["scope"], budget_tokens=900).text for q in qs],
  "search": [[(h.id, h.score) for h in r.search(q["text"], scope=q["scope"], k=10)] for q in qs],
  "recall": [[h.id for h in r.recall(q["scope"], k=20)] for q in qs],
  "reads": [r.read(i) for i in r.view.ids()[:50]],
  "docket": [it.line(full=True) for it in r.docket("")],
}
print(json.dumps(out, sort_keys=True))
"""


def probe(root: Path, qs: list[dict], hashseed: str) -> dict:
    env = {"PYTHONPATH": str(SRC), "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": hashseed}
    p = subprocess.run([sys.executable, "-c", PROBE, str(root), json.dumps(qs)], capture_output=True, text=True,
                       env=env, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    syn = generate(11, n_domains=3, n_episodes=60, n_examples=30, n_mechanisms=10, n_skills=10, n_questions=6)
    root = tmp_path_factory.mktemp("persist") / "kr"
    r = Repository.init(root)
    with r.transaction("bulk", t=0) as tx:
        for e in syn.entries:
            tx.put(e)
        tx.set_briefing("", "Global briefing: verify identity first.")
        tx.set_briefing(syn.leaves[0].rsplit("/", 1)[0], "Job briefing line.")
    with r.transaction("consolidate", t=100) as tx:
        groups = find_near_duplicates(tx, threshold=0.6)
        for g in groups[:5]:
            deduplicate(tx, g.ids, keep=g.keep)
        a, b = sorted(e.id for e in tx.entries(kinds=("rule",), statuses=("confirmed",)))[:2]
        record_contradiction(tx, [a, b], evidence={a: ["e0001"], b: ["e0002"]},
                             settle=[SettleCase(description="a case where they disagree")])
        open_question(tx, "Is the cutoff counted in business days?", scope=syn.leaves[1],
                      settle=[SettleCase(description="a request near the cutoff", where={"day": "friday"})])
    qs = [{"text": q.text, "scope": q.scope} for q in syn.queries[:12]]
    return r, qs


def test_fresh_process_serves_identical_briefs(built):
    r, qs = built
    a = probe(r.root, qs, "1")
    b = probe(r.root, qs, "987654")
    assert a == b
    # and the writer process (in-memory state updated incrementally after commits) agrees with both
    here = {
        "head": r.head,
        "catalog": [f"[{i}] {r.view.peek(i).brief}" for i in r.view.ids()],
        "packages": [r.package(task=q["text"], scope=q["scope"], budget_tokens=900).text for q in qs],
        "search": [[[h.id, h.score] for h in r.search(q["text"], scope=q["scope"], k=10)] for q in qs],
        "recall": [[h.id for h in r.recall(q["scope"], k=20)] for q in qs],
        "reads": [r.read(i) for i in r.view.ids()[:50]],
        "docket": [it.line(full=True) for it in r.docket("")],
    }
    assert json.loads(json.dumps(here, sort_keys=True)) == a
    assert len(a["catalog"]) > 500 and any("Global briefing" in p for p in a["packages"])


def test_in_memory_state_equals_reload(built):
    r, _ = built
    fresh = Repository.open(r.root)
    assert fresh.view.ids() == r.view.ids()
    for i in r.view.ids():
        assert dataclasses.asdict(fresh.view.peek(i)) == dataclasses.asdict(r.view.peek(i)), i
    assert fresh.view.briefings() == r.view.briefings()


def test_restore_then_fresh_process(built, tmp_path):
    r, qs = built
    first = r.history()[-2].snapshot_id  # the bulk commit
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(r.root), str(clone)], check=True, capture_output=True)
    c = Repository.open(clone)
    before = probe(clone, qs[:4], "5")
    c.restore(first)
    after = probe(clone, qs[:4], "6")
    assert after["head"] != before["head"]
    old = c.view_at(first)
    assert after["catalog"] == [f"[{i}] {old.peek(i).brief}" for i in old.ids()]
    assert c.tree_id() == c.tree_id(first)


# ------------------------------------------------------------------------------------------ content digest
BUILD = r"""
import sys
from swm2.knowledge import Repository, SettleCase, record_contradiction
from swm2.knowledge.synth import generate
root, label = sys.argv[1], sys.argv[2]
syn = generate(5, n_domains=2, n_episodes=20, n_examples=10, n_mechanisms=4, n_skills=4, n_questions=3)
r = Repository.init(root)
# same knowledge, different transaction messages and authors -> different journal, commit and tree ids
with r.transaction(f"{label}: bulk", t=0, author=f"learner:{label}") as tx:
    for e in syn.entries:
        tx.put(e)
    tx.set_briefing("", "Global briefing.")
with r.transaction(f"{label}: questions", t=5, author=f"consolidation:{label}") as tx:
    a, b = sorted(e.id for e in tx.entries(kinds=("rule",)))[:2]
    record_contradiction(tx, [a, b], evidence={a: ["e1"]}, settle=[SettleCase(description="a case")])
print(r.head)
"""

DIGEST = r"""
import json, sys
from swm2.knowledge import Repository
print(json.dumps({p: [Repository.open(p).content_digest(), Repository.open(p).tree_id()] for p in sys.argv[1:]}))
"""


def _py(code: str, args: list[str], hashseed: str) -> str:
    env = {"PYTHONPATH": str(SRC), "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": hashseed}
    p = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, env=env, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stdout.strip()


def test_content_digest_is_stable_across_runs_and_processes(tmp_path):
    a, b = str(tmp_path / "run_a"), str(tmp_path / "run_b")
    _py(BUILD, [a, "run-a"], "1")  # two runs writing the same knowledge, in different processes and hash seeds
    _py(BUILD, [b, "run-b"], "987654")
    d1 = json.loads(_py(DIGEST, [a, b], "3"))
    d2 = json.loads(_py(DIGEST, [b, a], "424242"))
    assert d1 == d2  # every process computes the same digests
    assert d1[a][0] == d1[b][0]  # same content ...
    assert d1[a][1] != d1[b][1]  # ... although the trees differ (the journals differ)
    ra = Repository.open(a)
    assert ra.content_digest() == d1[a][0] and len(ra.content_digest()) == 64
    # the documented recipe, recomputed from the checked-out files
    files = subprocess.run(["git", "-C", a, "ls-files", "-z"], capture_output=True, check=True).stdout.split(b"\0")
    h = hashlib.sha256(b"swm2.knowledge.content/1\n")
    for f in sorted(x.decode() for x in files if x and x != b"journal.jsonl"):
        h.update(f.encode() + b"\0" + hashlib.sha256((Path(a) / f).read_bytes()).hexdigest().encode() + b"\n")
    assert h.hexdigest() == d1[a][0]
    # content changes change it; a restore brings back the snapshot's digest under a new head
    first = ra.head
    with ra.transaction("one more", t=9) as tx:
        tx.set_briefing("", "Global briefing, revised.")
    assert ra.content_digest() != d1[a][0] and ra.content_digest(first) == d1[a][0]
    ra.restore(first)
    assert ra.head != first and ra.content_digest() == d1[a][0]
