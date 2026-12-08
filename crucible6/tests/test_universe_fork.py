"""Mode B universe: evaluator-side counterfactual branching never touches the main line (docs/UNIVERSE_MODE_B.md
section 8). Software evidence only."""
from __future__ import annotations

import numpy as np
import pytest

from crucible6.kernel import canon
from crucible6.kernel.store import RunStore
from crucible6.universe import Universe, make_step
from crucible6.universe.branch import Evaluator, FrozenPolicy
from crucible6.universe.runner import MAIN

from universe_helpers import tiny_spec, tree_digest


@pytest.fixture(scope="module")
def uni(tmp_path_factory):
    root = tmp_path_factory.mktemp("fork") / "u"
    u = Universe.create(root, tiny_spec())
    assert u.run(512) == "paused"
    u.close()
    return root


def _live_artifact(ev, sha):
    ts = ev.tracker_state(sha)
    live = ts.live_ids()
    assert live, "the fixture world has no live artifact at this checkpoint"
    return max(live, key=lambda i: (int((ts.art == i).sum()), -i))


def test_branches_never_touch_the_main_line(uni):
    before = tree_digest(uni)
    ev = Evaluator(uni)
    ck = ev.checkpoints()
    sha = ck[-3]["state_sha"]                                    # tick 384: 128 recorded ticks follow
    aid = _live_artifact(ev, sha)
    ev.branch(sha, "null-recorded", horizon=96, policy="recorded")
    ev.branch(sha, "null-frozen", horizon=96, policy="frozen")
    ev.branch(sha, "wait", horizon=32, policy="wait")
    ev.compare(sha, {"kind": "removal", "mode": "excise", "artifact_id": aid}, horizon=64, policy="frozen",
               name="cmp")
    ev.probe(sha, {"kind": "removal", "mode": "unbond", "artifact_id": aid}, horizon=16, policy="recorded")
    after = tree_digest(uni)
    assert before == after                                       # not one byte of the main line changed
    assert (uni / "branches" / "runs" / "null-frozen" / "manifest.json").is_file()
    assert not (uni / "store" / "runs" / MAIN / "forks").exists()


def test_main_line_continues_and_verifies_after_branching(uni, tmp_path):
    ev = Evaluator(uni)
    ev.branch(ev.checkpoints()[-2]["state_sha"], "pre-continue", horizon=16, policy="recorded")
    u = Universe.open(uni)
    assert u.run(576) == "paused"
    u.close()
    with RunStore(uni / "store", MAIN) as st:
        rep = st.verify(step_fn=make_step(st.cfg, "ref"))
        assert rep["ticks"] == 576


def test_null_recorded_branch_reproduces_the_main_line(uni):
    ev = Evaluator(uni)
    ck = ev.checkpoints()
    start, end = ck[-4], ck[-3]                                  # consecutive checkpoints 64 ticks apart
    h = int(end["tick"]) - int(start["tick"])
    rep = ev.branch(start["state_sha"], "replay-null", horizon=h, policy="recorded")
    assert rep["final_sha"] == end["state_sha"]
    assert rep["evaluation_transitions"] > 0
    stats = ev.verify_branch("replay-null")
    assert stats["ticks"] == h and stats["events"] == h          # branch recorded at trace 2: every tick verified


def test_null_frozen_branch_equals_main_until_the_next_update(uni):
    """Frozen minds restored from a checkpoint act exactly as the main line at least until the main line's next
    learner update (rollout = 16 ticks); the frozen minds' knowledge never changes, while the main line's minds
    learned over the same ticks (their knowledge at the next checkpoint differs)."""
    ev = Evaluator(uni)
    ck = ev.checkpoints()
    c, nxt = ck[-4], ck[-3]
    t0 = int(c["tick"])
    rep = ev.branch(c["state_sha"], "frozen-null", horizon=64, policy="frozen")
    assert rep["frozen_knowledge_unchanged"] is True
    with RunStore(uni / "branches", "frozen-null") as b:
        fa = b.actions(t0, t0 + 64)
    ma = ev.main.actions(t0, t0 + 64)
    T = ev.spec.rollout
    assert np.array_equal(fa[:T], ma[:T])
    k0 = FrozenPolicy(ev.spec, ev.cfg, ev.params, ev.sections(c["state_sha"])).knowledge0
    k1 = FrozenPolicy(ev.spec, ev.cfg, ev.params, ev.sections(nxt["state_sha"])).knowledge0
    assert k0 != k1                                              # the main line learned; the frozen branch did not


def test_removal_counterfactual_diverges_and_controls(uni):
    ev = Evaluator(uni)
    ck = ev.checkpoints()
    sha = ck[-3]["state_sha"]
    aid = _live_artifact(ev, sha)
    rep = ev.compare(sha, {"kind": "removal", "mode": "excise", "artifact_id": aid}, horizon=64,
                     policy="recorded", name="cmp-rec")
    assert rep["counterfactual"]["probe_sink"]["footprint_cells"] > 0
    assert any(v is not None for v in rep["first_divergence"].values())     # excised matter changes the world
    # the factual (null) branch of a recorded comparison is the main line itself
    with RunStore(uni / "store", MAIN) as st:
        s = st.replay(sha, int(ck[-3]["tick"]) + 64, step_fn=make_step(st.cfg, "ref"), verify=False)
        assert canon.state_hash(s, st.cfg) == rep["factual"]["final_sha"]
    # probe with the mandatory null and placebo controls (artifacts.probe): a structured verdict
    pr = ev.probe(sha, {"kind": "removal", "mode": "unbond", "artifact_id": aid}, horizon=16, policy="recorded")
    assert pr["verdict"] in ("functional", "not_functional", "invalid_controls")
    assert pr["controls"]["null"]["ok"] is True                  # the null removal never diverges (determinism)


def test_branch_names_and_policies_are_checked(uni):
    ev = Evaluator(uni)
    sha = ev.checkpoints()[-2]["state_sha"]
    with pytest.raises(ValueError):
        ev.branch(sha, "bad/name", horizon=4)
    with pytest.raises(ValueError):
        ev.branch(sha, "x1", horizon=4, policy="learn")
    ev.branch(sha, "dup", horizon=4)
    with pytest.raises(FileExistsError):
        ev.branch(sha, "dup", horizon=4)
