"""Push-only briefing and the v1-equal briefing budget (pure)."""
from __future__ import annotations

import pytest
from slbfix import TRACK

from swm2.knowledge import Entry, Repository, Scope
from swm2.knowledge.schema import approx_tokens
from swm2.knowledge.serving import BRIEF_SEAM
from swm2.slb import push

V1_SLB = TRACK / "results" / "slb"


@pytest.mark.parametrize("scenario", ["banking_l1", "banking_l2"])
def test_budget_constants_match_v1_logs(scenario):
    got = push.v1_budget_from_logs(V1_SLB, scenario)
    if got is None:
        pytest.skip("v1 equal-budget learning logs not on disk")
    assert got == push.V1_MAX_CONTEXT_TOKENS[scenario] == push.v1_budget(scenario)


def test_budget_fallback():
    assert push.v1_budget("retail_l1") == push.V1_FALLBACK_TOKENS == max(push.V1_MAX_CONTEXT_TOKENS.values())


def test_push_only_rewrites_the_pull_lines():
    text = ("[r-1] a rule\n(+58 more entries in this scope -- still readable by id, findable via wm search)"
            + BRIEF_SEAM + "\nmore")
    out = push.push_only(text)
    assert "(+58 more entries not shown)" in out and "[briefing cut to fit the budget]" in out
    assert not push.mentions_pull(out) and push.mentions_pull(text)
    assert len(out) < len(text)


def _repo(tmp_path, n=60):
    repo = Repository.init(tmp_path / "k")
    with repo.transaction("seed", t=10, author="test") as tx:
        for i in range(n):
            tx.add(Entry(id=f"r-{i}", kind="rule", status="confirmed", scope=Scope(paths=["banking"]),
                         brief=f"Rule {i}: when field f{i} is v{i} decide d{i}; " + ("detail " * 25).strip(),
                         evidence_for=[f"e-banking-t{i + 1}"]))
    return repo


def test_empty_repository_gives_no_context(tmp_path):
    repo = Repository.init(tmp_path / "k")
    text, pkg = push.briefing(repo.view, instruction="anything", scope="banking", budget_tokens=1939, now_t=None)
    assert text == "" and push.is_empty(pkg)


@pytest.mark.parametrize("budget", [200, 400, 1939, 2497])
def test_briefing_within_budget_and_push_only(tmp_path, budget):
    repo = _repo(tmp_path)
    raw = repo.view.package(task="field f3", scope="banking", budget_tokens=budget, now_t=10, include_reach=False)
    text, pkg = push.briefing(repo.view, instruction="field f3", scope="banking", budget_tokens=budget, now_t=10)
    assert text and approx_tokens(text) <= budget
    assert not push.mentions_pull(text)
    assert "wm(" not in text and "Reaching the knowledge repository" not in text
    if push.mentions_pull(raw.text):  # the overflow line is rewritten, not dropped
        assert "more entries not shown" in text


def test_briefing_is_pure(tmp_path):
    repo = _repo(tmp_path, n=8)
    head = repo.head
    a = push.briefing(repo.view, instruction="field f3", scope="banking", budget_tokens=500, now_t=10)[0]
    b = push.briefing(repo.view, instruction="field f3", scope="banking", budget_tokens=500, now_t=10)[0]
    assert a == b and repo.head == head
