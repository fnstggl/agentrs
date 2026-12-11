"""Public APIs for other runners: SWMv2.ingest_episodes / log (episodes run outside the loop) and the push-only
knowledge package (no pull channel)."""
import json

import pytest

from swm2.core import ExternalEpisode, KnowledgePlugin, SWMConfig, SWMv2
from swm2.core.plugins import PULL_PHRASES, mentions_pull, push_only_text, push_package
from swm2.knowledge import Entry, Scope
from swm2.knowledge.schema import approx_tokens
from swm2.knowledge.serving import BRIEF_SEAM
from swm2.wm import Transition


def _tr(ep, i, action, status, amount):
    return Transition(id=f"{ep}:{i}", episode=ep, step=i, action=action, args={"amount": amount},
                      pre={"args.amount": amount}, outcome={"status": status}, t=float(i))


def test_ingest_episodes_l0_journal_state_and_restart(tmp_path):
    swm = SWMv2(tmp_path / "s", SWMConfig(l3_every=0))
    head0 = swm.repo.head
    eps = []
    for n in range(4):
        ev = f"ext:blk1:ep{n}"
        status = "ok" if n < 3 else "err:limit exceeded"
        eps.append(ExternalEpisode(evidence_id=ev, t=10 + n, instruction=f"refund order {n}", reward=float(n < 3),
                                   transitions=[_tr(ev, 0, "get_order", "ok", 50 + n),
                                                _tr(ev, 1, "refund", status, 50 + n)], scope="shop/refunds"))
    out = swm.ingest_episodes(eps, label="blk1", save=True)
    assert out["l0"]["commit"] and swm.repo.head != head0 and len(out["entries"]) == 4
    assert all(swm.resolve(e.evidence_id) for e in eps) and all(swm.resolve(t) for t in out["transitions"][eps[0].evidence_id])
    assert swm.state["n_episodes"] == 4 and swm.state["t"] == 13 and "shop/refunds" in swm.state["scopes"]
    ent = swm.repo.view.peek(out["entries"][0])
    assert ent.kind == "episode" and eps[0].evidence_id in ent.derived_from
    j = swm.repo.journal(limit=1)[-1]
    assert j["author"] == "learner/L0"
    run_j = [x for x in swm.journal() if x["kind"] == "ingest"]
    assert run_j and run_j[-1]["label"] == "blk1" and run_j[-1]["episodes"] == [e.evidence_id for e in eps]
    swm.log("L2_external", session="blk1-L2", commits=[])
    assert swm.journal()[-1]["kind"] == "L2_external"
    # pre-observed transitions by id; unknown ids and reused evidence ids are refused, nothing written
    head = swm.repo.head
    with pytest.raises(ValueError):
        swm.ingest_episodes([ExternalEpisode(evidence_id="ext:blk2:ep0", t=20, instruction="x", reward=0.0,
                                             transition_ids=["nope:0"])], label="blk2")
    with pytest.raises(ValueError):
        swm.ingest_episodes([eps[0]], label="again")
    assert swm.repo.head == head
    swm.wm.observe(_tr("ext:blk2:ep0", 0, "get_order", "ok", 70))
    r2 = swm.ingest_episodes([ExternalEpisode(evidence_id="ext:blk2:ep0", t=20, instruction="look up", reward=1.0,
                                              transition_ids=["ext:blk2:ep0:0"], entry_id="e-blk2-ep0")],
                             label="blk2", save=True)
    assert r2["entries"] == ["e-blk2-ep0"] and swm.state["n_episodes"] == 5
    # restart: the ingested evidence still resolves
    back = SWMv2.load(tmp_path / "s")
    assert back.resolve("ext:blk1:ep3") and back.resolve("ext:blk2:ep0:0") and back.state["n_episodes"] == 5
    back.wm.close()
    swm.wm.close()


def test_push_only_package_has_no_pull_channel(tmp_path):
    swm = SWMv2(tmp_path / "s", SWMConfig(l3_every=0))
    task = type("T", (), {"instruction": "refund an order"})()
    # empty repository -> empty push briefing
    kp = KnowledgePlugin(swm.repo, "shop/refunds", budget_tokens=200, push_only=True)
    assert kp.brief(task) == "" and kp.tools(task) == []
    with swm.repo.transaction("seed", t=1, author="learner/L2") as tx:
        for i in range(40):
            tx.add(Entry(id=f"f-fact-{i}", kind="fact", status="confirmed", scope=Scope(paths=["shop/refunds"]),
                         brief=f"refunds over {100 + i} need approval from a manager in region {i}",
                         derived_from=["ext:seed"]))
    pull = KnowledgePlugin(swm.repo, "shop/refunds", budget_tokens=200)
    full = pull.brief(task)
    assert mentions_pull(full) and pull.tools(task)
    push = KnowledgePlugin(swm.repo, "shop/refunds", budget_tokens=200, push_only=True)
    text = push.brief(task)
    assert text and not mentions_pull(text) and approx_tokens(text) <= 200 and push.tools(task) == []
    assert push.trace["package"]["push_only"] and push.trace["package"]["catalog_ids"]
    t2, pkg = push_package(swm.repo, task="refund an order", scope="shop/refunds", budget_tokens=200)
    assert t2 == text and pkg.catalog_ids
    assert "(+3 more entries not shown)" in push_only_text(
        "(+3 more entries in this scope -- still readable by id, findable via wm search)")
    assert "wm recall" not in push_only_text("x" + BRIEF_SEAM)
    assert all(p for p in PULL_PHRASES)
    swm.wm.close()
