"""Criterion F measurement on SLB drift windows (pure): drift points from protocol fields only, revision detection,
surprise change and recovery on synthetic data."""
from __future__ import annotations

import json

import pytest
from slbfix import TRACK

from swm2.knowledge import Entry, Repository, Scope
from swm2.slb import fmeasure

V1 = {"banking_l1": "slb_b1eq_swm_s0", "banking_l2": "slb_b2eq_swm_s0"}


@pytest.mark.parametrize("scenario", sorted(V1))
def test_dev_drift_points_match_v1_protocol_fields(scenario):
    p = TRACK / "results" / "slb" / V1[scenario] / "rows.jsonl"
    if not p.exists():
        pytest.skip("v1 rows not on disk")
    rows = fmeasure.read_rows(p)
    assert all(set(r) == {"phase", "window", "timestamp", "reward", "category"} for r in rows)
    assert [d["t"] for d in fmeasure.drift_points(rows)] == fmeasure.DEV_DRIFT_POINTS[scenario]


def test_recovery():
    vals = {t: [True] for t in range(1, 85)} | {t: [False] for t in range(85, 97)} | \
           {t: [True] for t in range(97, 169)}
    r = fmeasure.recovery(vals, 85, n_pre=24, win=12, M=48, tol=0.1, t_end=168)
    assert r["pre"] == 1.0 and r["first_window"] == 0.0 and r["dip"] is True
    # [96, 108) holds 11/12 hits >= 1.0 - 0.1: recovered at 96 (tolerance as pre-registered)
    assert r["recovered_at"] == 96 and r["episodes_to_recover"] == 11 and r["recovered_within_M"] is True
    never = {t: [True] for t in range(1, 85)} | {t: [False] for t in range(85, 169)}
    r = fmeasure.recovery(never, 85, n_pre=24, win=12, M=48, tol=0.1, t_end=168)
    assert r["dip"] is True and r["recovered_within_M"] is False
    flat = {t: [True] for t in range(1, 169)}
    assert fmeasure.recovery(flat, 85, n_pre=24, win=12, M=48, tol=0.1, t_end=168)["dip"] is False


def _rows():
    rows = [{"phase": "serving", "window": 0 if t <= 84 else 1, "timestamp": t, "reward": 1.0, "category": "x"}
            for t in range(1, 169)]
    rows += [{"phase": "test", "window": w, "timestamp": 84 * (w + 1), "reward": r, "category": "hidden"}
             for w, r in ((0, 1.0), (0, 1.0), (1, 1.0), (1, 0.0))]
    return rows


def _memory(tmp_path, *, revise: bool, dip: bool = True):
    mem = tmp_path / "memory"
    (mem / "blocks").mkdir(parents=True)
    slots = []
    for t in range(1, 169):
        hit = not (dip and 85 <= t < 97)
        slots.append({"tid": f"banking:t{t}:s3", "t": t, "target": "reward", "hit": hit, "bits": 0.1 if hit else 4.0})
        slots.append({"tid": f"banking:t{t}:s1", "t": t, "target": "status", "hit": True, "bits": 0.05})
    ev = [{"kind": "drift_suspected", "t": 86, "transition_id": "banking:t86:s3", "target": "reward"}]
    (mem / "blocks" / "b001.json").write_text(json.dumps({"l0_slots": slots, "l0_events": ev}))
    repo = Repository.init(mem / "swm2" / "knowledge")
    with repo.transaction("seed", t=10, author="learner/L2") as tx:
        for i in range(3):
            tx.add(Entry(id=f"r-{i}", kind="rule", status="confirmed", scope=Scope(paths=["banking"]),
                         brief=f"rule {i}", evidence_for=[f"e-banking-t{i + 1}"]))
    if revise:
        with repo.transaction("drift", t=92, author="learner/L2") as tx:
            tx.supersede("r-0", Entry(id="r-0b", kind="rule", status="hypothesis", scope=Scope(paths=["banking"]),
                                      brief="rule 0, revised"), evidence=["e-banking-t90", "banking:t91:s3"],
                         note="new cases contradict r-0")
            tx.contradict("r-1", ["banking:t93:s3"], demote=True)
        with repo.transaction("old evidence only", t=95, author="learner/L2") as tx:
            tx.supersede("r-2", Entry(id="r-2b", kind="rule", status="hypothesis", scope=Scope(paths=["banking"]),
                                      brief="rule 2, revised"), evidence=["e-banking-t50"])
        with repo.transaction("after the recovery horizon b + M", t=150, author="learner/L2") as tx:
            tx.supersede("r-1", Entry(id="r-1b", kind="rule", status="hypothesis", scope=Scope(paths=["banking"]),
                                      brief="rule 1, revised"), evidence=["e-banking-t140"])
    return mem


def test_measure_detects_revision_dip_and_recovery(tmp_path):
    f = fmeasure.measure(_memory(tmp_path, revise=True), _rows(), label="synthetic")
    assert f["drift_points"][0]["t"] == 85 and len(f["boundaries"]) == 1
    b = f["boundaries"][0]
    # r-2b cites pre-drift evidence only; r-1b comes after b + M = 133
    assert b["supersessions_in_window"] == 3 and b["n_drift_revisions"] == 1
    rev = b["drift_revisions"][0]
    assert (rev["old"], rev["new"], rev["old_status"], rev["old_superseded_by"]) == ("r-0", "r-0b", "retired", "r-0b")
    assert rev["old_kept"] and rev["link"] and rev["evidence_t"] == [90, 91]
    assert b["contradictions_post_b"] == 1 and b["drift_suspected_events"] == 1
    assert b["surprise"]["reward"]["rate_pre"] == 0.0 and b["surprise"]["reward"]["rate_post"] == 0.5
    assert b["surprise"]["status"]["delta"] == 0.0
    assert b["wm_reward_recovery"]["episodes_to_recover"] == 11 and b["dip"]
    assert b["test"] == {"hidden_prev": 100.0, "hidden": 50.0, "fs_prev": None, "fs": None, "test_recovered": False}
    assert b["f_boundary_pass"] and f["f_pass"] is True
    assert f["skills_revalidated"].startswith("n/a")


def test_measure_without_revision_fails(tmp_path):
    f = fmeasure.measure(_memory(tmp_path, revise=False), _rows())
    assert f["boundaries"][0]["n_drift_revisions"] == 0 and f["f_pass"] is False


def test_measure_without_dip_fails(tmp_path):
    f = fmeasure.measure(_memory(tmp_path, revise=True, dip=False), _rows())
    assert f["boundaries"][0]["dip"] is False and f["f_pass"] is False


def test_prereg_thresholds_are_written_down():
    text = (TRACK / "results" / "p2_slb" / "PREREG_slb_v2.md").read_text()
    for k, v in fmeasure.PREREG.items():
        assert f"{k} = {v}" in text, k
