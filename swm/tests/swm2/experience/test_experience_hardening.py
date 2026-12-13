"""Regression tests for the audit round-1 findings on the experience pipeline (XP-A*, XP-D*, XP-L*, XP-P*) and for
the mutants that survived the first test-suite / the first audit CLI (M05, M09, M10, M13, M14, M15, M19, M20, M24).
Bare harness, synthetic episodes, no LLM."""
import base64
import itertools
import json
import os
import re

import pytest
from xp_helpers import (HOST, PEOPLE, Harness, account, call, ep_fix, ep_note, ep_task, instruction, lookup, raw,
                        search, task_ok)

from swm2.experience import VERSION, experiences_for, extract, render
from swm2.experience import store as store_mod
from swm2.experience.audit import audit
from swm2.experience.extract import (GOAL_MAX_RUN, SKIP_FROZEN, Attest, key_matches, longest_instruction_run,
                                     reusable_part)
from swm2.experience.leaks import scan
from swm2.experience.pipeline import TOMBSTONE_TYPE
from swm2.experience.store import atomic_write_json, read_json


def problems(rep):
    return sorted({v["problem"] + (":" + v["class"] if v.get("class") else "") for v in rep["violations"]})


def tamper(h, fn, eid=None):
    e = next(x for x in h.exps() if eid in (None, x.id))
    with h.repo.transaction("tamper", t=9, author="learner/XP") as tx:
        c = tx.get(e.id)
        c.payload = json.loads(json.dumps(c.payload))
        fn(c)
        tx.put(c)
    return e.id


# ------------------------------------------------------------------------------------------------ atomic writes (M10)
def test_write_is_atomic_temp_file_then_rename(tmp_path, monkeypatch):
    p = tmp_path / "d" / "x.json"
    atomic_write_json(p, {"v": 1})
    synced, seen = [], {}

    def no_replace(src, dst, *a, **kw):
        seen["tmp"] = json.loads(open(src).read())  # the complete new content is in the temp file before the rename
        seen["old"] = json.loads(open(dst).read())  # .. and the target still holds the old one
        raise OSError("killed before the rename")
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(fd))
    monkeypatch.setattr(os, "replace", no_replace)
    with pytest.raises(OSError):
        atomic_write_json(p, {"v": 2, "big": "x" * 100000})
    assert read_json(p) == {"v": 1}  # a reader never sees a partial or a new file that was not renamed in
    assert seen["old"] == {"v": 1} and seen["tmp"]["v"] == 2 and synced  # written and fsynced before the rename
    left = [q.name for q in p.parent.iterdir() if q.name != "x.json"]
    assert len(left) == 1 and left[0].startswith(".x.json.") and left[0].endswith(".tmp")


def test_recover_removes_temp_files_of_dead_processes_only(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    jobs = tmp_path / "experience" / "jobs"
    dead = jobs / ".abc.json.999999999.1.tmp"
    old_style = tmp_path / "experience" / "raw" / ".ep0009.json.999999998.tmp"
    alive = jobs / f".def.json.{os.getppid()}.1.tmp"  # another live process is in the middle of its write
    for p in (dead, old_style, alive):
        p.write_text("{")
    h.restart().xp.recover()
    assert not dead.exists() and not old_style.exists() and alive.exists()
    assert h.xp.status()["jobs"] == {"extract:done": 1} and audit(tmp_path, h.repo)["ok"]


# ------------------------------------------------------------------------------------------------ queue (XP-D1/D2/D6)
@pytest.mark.parametrize("poison", [{"state": "pending"}, [1, 2], {"id": "zz", "episode_id": "crm:ep0001",
                                                                   "kind": "extract", "attempts": "x"},
                                    {"id": "zz", "episode_id": "crm:ep0001", "kind": "extract", "attempts": 0}])
def test_malformed_job_is_quarantined_with_a_reason_and_the_queue_continues(tmp_path, poison):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    (tmp_path / "experience" / "jobs" / "0000-poison.json").write_text(json.dumps(poison))
    st = h.xp.status()  # read-only: reported, not yet moved
    assert [m["file"] for m in st["malformed_jobs"]] == ["0000-poison.json"] and st["jobs"] == {"extract:done": 1}
    assert audit(tmp_path, h.repo)["malformed_jobs"][0]["file"] == "0000-poison.json"
    r2 = ep_note(2, "b")
    h.l0(r2)
    h.xp.record(r2)
    assert len(h.xp.drain()["done"]) == 1 and len(h.exps()) == 2
    st = h.xp.status()
    assert st["malformed_jobs"] == [] and st["jobs"] == {"extract:done": 2}
    (q,) = st["quarantined"]
    assert q["file"] == "jobs/0000-poison.json" and q["reason"].startswith("malformed_job: ")
    stored = read_json(tmp_path / "experience" / "quarantine" / q["name"])
    assert json.loads(stored["content"]) == poison  # moved aside, nothing lost
    rep = audit(tmp_path, h.repo)
    assert rep["ok"] and len(rep["quarantined"]) == 1
    assert h.restart().xp.recover()["done"] == []


def test_torn_pending_job_is_recovered_by_drain_without_a_restart(tmp_path):
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    h.l0(r)
    h.xp.record(r)
    (jp,) = (tmp_path / "experience" / "jobs").glob("*.json")
    jp.write_text(jp.read_text()[:40])
    assert not audit(tmp_path, h.repo)["ok"]  # full-score episode without a well-formed job
    assert len(h.xp.drain()["done"]) == 1 and len(h.exps()) == 1  # same process, no recover()
    assert h.xp.status()["jobs"] == {"extract:done": 1} and len(h.xp.status()["quarantined"]) == 1
    assert audit(tmp_path, h.repo)["ok"]


def test_copied_and_misnamed_job_files_are_resolved(tmp_path):
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    h.l0(r)
    h.xp.record(r)
    (jp,) = (tmp_path / "experience" / "jobs").glob("*.json")
    (jp.parent / ("copy-" + jp.name)).write_text(jp.read_text())
    assert len(h.xp.drain()["done"]) == 1
    assert [p.name for p in jp.parent.glob("*.json")] == [jp.name] and h.xp.status()["jobs"] == {"extract:done": 1}
    os.replace(jp, jp.parent / "renamed.json")  # the only copy, under a wrong name: put back, not run again
    head = h.repo.head
    assert h.xp.drain()["done"] == [] and [p.name for p in jp.parent.glob("*.json")] == [jp.name]
    assert h.repo.head == head and not h.xp.status()["quarantined"]


def test_version_bump_alone_reruns_nothing_and_reextract_upgrades(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_task(2, "b"))
    h.run(ep_fix(3, "c", 0.5))  # held
    jobs = tmp_path / "experience" / "jobs"
    for p in list(jobs.glob("*.json")):  # make the store look like one written by extraction version 1
        j = json.loads(p.read_text())
        j.update(version="1", id=store_mod.job_id(j["episode_id"], j["kind"], "1"))
        p.unlink()
        (jobs / f"{j['id']}.json").write_text(json.dumps(j))
    for p in (tmp_path / "experience" / "outcomes").glob("*.json"):
        o = json.loads(p.read_text())
        o["extraction_version"] = "1"
        o.pop("attest", None)
        p.write_text(json.dumps(o))
    old = tamper(h, lambda c: c.payload.update(extraction_version="1", goal="Create a follow-up task for Dana"))
    head = h.repo.head
    h2 = h.restart()
    assert h2.xp.recover()["done"] == [] and h2.repo.head == head and len(h2.jobs()) == 3  # nothing re-run
    assert "leak:goal_instruction_word" in problems(audit(tmp_path, h2.repo))
    rep = h2.xp.reextract()
    assert rep == {"stale_experiences": 1, "episodes": 3}
    assert len(h2.xp.drain()["done"]) == 3
    (e,) = h2.exps()
    assert e.id == old and e.payload["extraction_version"] == VERSION and e.payload["support"] == 2  # revived in place
    assert "Dana" not in e.payload["goal"] and {j["version"] for j in h2.jobs()} == {VERSION}
    assert audit(tmp_path, h2.repo)["ok"] and h2.xp.reextract() == {"stale_experiences": 0, "episodes": 0}


# ------------------------------------------------------------------------------------------------ dedup (XP-D4..D8)
def test_retired_experience_is_not_a_dedup_target_a_fresh_generation_is_created(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    (e,) = h.exps()
    with h.repo.transaction("retire", t=5, author="learner/L3") as tx:
        tx.retire(e.id, reason="consolidation")
    h.run(ep_task(2, "b"))
    h.run(ep_task(3, "c"))
    by = {x.id: x for x in h.exps()}
    assert sorted(by) == [e.id, e.id + "-r1"]
    assert by[e.id].status == "retired" and [s["episode"] for s in by[e.id].payload["sources"]] == ["crm:ep0001"]
    new = by[e.id + "-r1"]
    assert [(s["episode"], s["role"]) for s in new.payload["sources"]] == [("crm:ep0002", "origin"),
                                                                           ("crm:ep0003", "support")]
    assert new.status == "confirmed" and new.payload["signature"] == e.payload["signature"]
    assert [x.id for x in experiences_for(h.repo, instruction(PEOPLE["b"]), "crm/deals", 3)] == [new.id]
    rep = audit(tmp_path, h.repo)
    assert rep["ok"] and rep["accounted"] == {"own": 2, "association": 1, "skip": 0}
    assert h.restart().xp.recover()["done"] == []


@pytest.mark.parametrize("status", ["retired", "contradicted"])
def test_association_to_an_unserved_experience_fails_the_audit_and_is_rehomed(tmp_path, status):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_task(2, "b"))
    (e,) = h.exps()
    with h.repo.transaction("demote", t=5, author="learner/L3") as tx:
        if status == "retired":
            tx.retire(e.id, reason="consolidation")
        else:
            tx.contradict(e.id, ["crm:ep0002"], demote=True)
    assert experiences_for(h.repo, instruction(PEOPLE["b"]), "crm/deals", 3) == []  # not served
    assert "association_to_unserved_experience" in problems(audit(tmp_path, h.repo))
    h.xp.drain()  # the associated episode gets an experience that is served
    by = {x.id: x for x in h.exps()}
    assert [s["episode"] for s in by[e.id].payload["sources"]] == ["crm:ep0001"] and by[e.id].status == status
    assert [s["episode"] for s in by[e.id + "-r1"].payload["sources"]] == ["crm:ep0002"]
    assert h.xp.files.associations() == [] and audit(tmp_path, h.repo)["ok"]


@pytest.mark.parametrize("order", list(itertools.permutations(["plain", "fix_full", "fix_failed"])))
def test_pitfall_of_a_supporting_episode_is_kept_and_holds_release_in_any_order(tmp_path, order):
    h = Harness(tmp_path)
    eps = {"plain": ep_task(1, "a"), "fix_full": ep_fix(2, "b", 1.0), "fix_failed": ep_fix(3, "c", 0.5)}
    for name in order:
        h.run(eps[name])
    (pos,) = h.exps("positive")
    (neg,) = h.exps("negative")
    assert sorted(s["episode"] for s in pos.payload["sources"]) == ["crm:ep0001", "crm:ep0002"]
    (pf,) = pos.payload["pitfalls"]  # the error -> fix the full-score run showed, whichever episode is the origin
    assert pf["signature"] == neg.payload["signature"] and pf["fix"]["added"] == ["body.contact_id"]
    assert {s["episode"]: s["pitfalls"] for s in pos.payload["sources"]} == {"crm:ep0001": [],
                                                                             "crm:ep0002": [pf["signature"]]}
    assert not h.xp.files.held()
    # the contrast is the episode whose own trace shows the error, never the plain one (XP-D8)
    assert [(s["episode"], s["role"]) for s in neg.payload["sources"]] == [("crm:ep0003", "origin")]
    assert [s["episode"] for s in neg.payload["contrast"]] == ["crm:ep0002"]
    for e in (pos, neg):
        text = json.dumps(reusable_part(e.payload)) + render(e.payload, 3000)
        assert not [v for p in PEOPLE.values() for v in p.values() if v in text]
    assert audit(tmp_path, h.repo)["ok"]


def test_contrast_episode_without_the_error_fails_the_audit(tmp_path):
    h = Harness(tmp_path)
    for r in (ep_fix(1, "b", 1.0), ep_task(2, "a"), ep_fix(3, "c", 0.5)):
        h.run(r)

    def forge(c):
        for s in c.payload["contrast"]:
            s.update(episode="crm:ep0002", feedback="crm:ep0002:feedback")
        c.evidence_for = ["crm:ep0003", "crm:ep0002"]
    tamper(h, forge, h.exps("negative")[0].id)
    assert "contrast_without_error" in problems(audit(tmp_path, h.repo))


@pytest.mark.parametrize("second", ["other_pattern", "failed"])
def test_redelivery_with_different_content_replaces_the_first_delivery(tmp_path, second):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_task(2, "b"))
    (first,) = h.exps()
    r = ep_note(1, "a") if second == "other_pattern" else ep_task(1, "a", score=0.0)
    if second == "failed":  # the environment's verdict for ep0001 is now a failure
        with h.repo.transaction("L0 again", t=1, author="learner/L0") as tx:
            tx.edit("e-ep0001", meta={"score": 0.0, "t": 1})
    assert h.xp.record(r)["duplicate"] is False
    h.xp.drain()
    exps = {e.payload["signature"]: e for e in h.exps()}
    task = exps[first.payload["signature"]]
    assert [(s["episode"], s["role"]) for s in task.payload["sources"]] == [("crm:ep0002", "origin")]
    assert task.status == "hypothesis" and task.payload["support"] == 1  # no stale source, no stale confirmation
    if second == "other_pattern":
        assert len(exps) == 2 and sum("crm:ep0001" in e.evidence_for for e in exps.values()) == 1
    else:
        # extraction v3: the failed run made the same lookups and the same write as the full-score ep0002, so it
        # is a labelled contrast record of that experience's decision group instead of a ``failed_no_errors`` skip
        oc = h.xp.files.outcome("crm:ep0001")
        assert len(exps) == 1 and oc["skip_reason"] is None and oc["skip_cleared"] == "failed_no_errors"
        assert [(x["experience_id"], x["outcome"]) for x in oc["results"]] == [(task.id, "contrast")]
        assert task.payload["decision_ambiguous"] and "crm:ep0001" in task.evidence_for
    assert len(list((tmp_path / "experience" / "orphans").glob("ep0001.*.json"))) == 1  # the first record is kept
    rep = audit(tmp_path, h.repo)
    assert rep["ok"], problems(rep)
    assert h.restart().xp.recover()["done"] == []


# ------------------------------------------------------------------------------------------------ frozen runs (XP-O1)
def test_frozen_episode_is_recorded_but_never_learned_from(tmp_path):
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    r["learn"] = False
    assert extract(r)["skip_reason"] == SKIP_FROZEN and not extract(r)["experiences"]
    h.run(r)
    assert not h.exps() and h.xp.files.outcome("crm:ep0001")["skip_reason"] == "frozen"
    rep = audit(tmp_path, h.repo)
    assert rep["ok"] and rep["accounted"] == {"own": 0, "association": 0, "skip": 1}
    assert rep["skips_by_reason"] == {"frozen": 1}
    r2 = ep_task(2, "b")  # "frozen" is a valid skip only for a record that says learn=False
    h.l0(r2)
    h.xp.record(r2)
    oc = dict(h.xp.files.outcome("crm:ep0001"), episode_id="crm:ep0002", ref="task-2")
    atomic_write_json(h.xp.files.outcome_path("crm:ep0002"), oc)
    (job,) = [j for j in h.jobs() if j["episode_id"] == "crm:ep0002"]
    job.update(state="done")
    h.xp.files.save_job(job)
    assert "skip_reason_invalid" in problems(audit(tmp_path, h.repo))


def test_step_with_learn_false_stores_no_experience(tmp_path):
    from swm2.core import SWMConfig, SWMv2
    from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor
    from swm2.envs.toy import ToyShopDev
    dev = ToyShopDev(n_tasks=3, seed=0)
    swm = SWMv2(tmp_path / "s", SWMConfig(engine="E4", l3_every=0), executor_llm=ScriptedToyExecutor(),
                learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    recs = [swm.step(dev, r, learn=False) for r in dev.task_refs()[:3]]
    assert any(r["feedback"]["score"] >= 1.0 for r in recs)
    assert not swm.repo.view.ids(kinds=("example",)) and all(r["experience"]["skip_reason"] == "frozen" for r in recs)
    rep = audit(tmp_path / "s")
    assert rep["ok"] and rep["skips_by_reason"] == {"frozen": rep["full_score_episodes"]}
    # audit-3 F7: the score of a frozen run is withheld from every record the system reads; only the trace keeps it
    import json
    from swm2.experience.store import ExperienceFiles
    files = ExperienceFiles(tmp_path / "s")
    raw_files = sorted((files.dir / "raw").glob("*.json"))
    assert raw_files and all((json.loads(p.read_text()).get("feedback") or {}).get("score") is None for p in raw_files)
    assert all(oc.get("score") is None for oc in files.outcomes())
    swm.close()
    # the tolerance is exactly "frozen record, frozen trace, no score in the record": each departure is a violation
    tr_file = sorted((tmp_path / "s" / "episodes").glob("*.json"))[0]
    tr = json.loads(tr_file.read_text())
    assert tr["learn"] is False and tr["feedback"]["score"] is not None
    tr_file.write_text(json.dumps({**tr, "learn": True}))           # a learning run whose record lost its score
    assert "raw_differs_from_trace" in problems(audit(tmp_path / "s"))
    tr_file.write_text(json.dumps(tr))
    assert audit(tmp_path / "s")["ok"]
    raw = json.loads(raw_files[0].read_text())                       # a frozen record that DOES carry a wrong score
    raw_files[0].write_text(json.dumps({**raw, "feedback": {**(raw.get("feedback") or {}), "score": 0.0}}))
    assert "raw_differs_from_trace" in problems(audit(tmp_path / "s"))


# ------------------------------------------------------------------------------------------------ audit (XP-A1..A4)
def test_audit_recomputes_skip_validity_from_the_raw_record(tmp_path):
    """Mutant M19 (a full-score episode with successful actions skipped under a bogus reason) and the stale-reason
    tamper (score of a failed episode flipped to 1.0 in the raw record and the episode entry)."""
    h = Harness(tmp_path)
    p = PEOPLE["a"]
    h.run(raw(1, instruction(p), [lookup(p), account(p)], 0.3))
    assert h.xp.files.outcome("crm:ep0001")["skip_reason"] == "failed_no_errors" and audit(tmp_path, h.repo)["ok"]
    rp = h.xp.files.raw_path("crm:ep0001")
    r = json.loads(rp.read_text())
    r["feedback"].update(score=1.0, success=True)
    rp.write_text(json.dumps(r))
    with h.repo.transaction("flip", t=1, author="learner/L0") as tx:
        tx.edit("e-ep0001", meta={"score": 1.0, "t": 1})
    assert {"skip_reason_invalid", "outcome_score_stale"} <= set(problems(audit(tmp_path, h.repo)))
    for bogus in ("no_successful_actions", "frozen", "made_up"):
        oc = dict(h.xp.files.outcome("crm:ep0001"), skip_reason=bogus, score=1.0)
        atomic_write_json(h.xp.files.outcome_path("crm:ep0001"), oc)
        assert problems(audit(tmp_path, h.repo)) == ["skip_reason_invalid"], bogus


def test_audit_flags_failed_pending_and_missing_jobs_and_unreadable_records(tmp_path):
    h = Harness(tmp_path)
    r = ep_task(1, "a")
    h.l0(r)
    h.xp.record(r)
    assert problems(audit(tmp_path, h.repo)) == ["job_not_done", "unaccounted"]  # pending
    h.xp.drain()
    assert audit(tmp_path, h.repo)["ok"]
    (job,) = h.jobs()
    h.xp.files.save_job({**job, "state": "failed", "retryable": False, "reason": "x"})
    assert problems(audit(tmp_path, h.repo)) == ["job_not_done"]  # failed, although an experience exists
    h.xp.files.job_path(job["id"]).unlink()
    assert problems(audit(tmp_path, h.repo)) == ["job_missing"]
    h.xp.files.save_job(job)
    rp = h.xp.files.raw_path("crm:ep0001")
    rp.write_text(rp.read_text()[:200])
    assert {"raw_unreadable", "evidence_unresolved"} <= set(problems(audit(tmp_path, h.repo)))


def test_audit_resolves_evidence_to_real_transitions_in_order(tmp_path):
    """Mutants M14 (evidence ids shifted by one step) and M15 (an audit that does not resolve evidence)."""
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_fix(2, "b", 1.0))
    assert audit(tmp_path, h.repo)["ok"]
    cases = {
        "evidence_key_mismatch": lambda s: s.update(transitions=["crm:ep0001:0", "crm:ep0001:2"]),  # off by one
        "evidence_out_of_order": lambda s: s.update(transitions=list(reversed(s["transitions"]))),
        "evidence_count_mismatch": lambda s: s.update(transitions=s["transitions"][:1]),
        "evidence_unresolved": lambda s: s.update(transitions=["crm:ep0001:1", "crm:ep0001:9"]),
    }
    for want, fn in cases.items():
        h2 = Harness(tmp_path / want)
        h2.run(ep_task(1, "a"))

        def forge(c, fn=fn):
            fn(c.payload["sources"][0])
            c.derived_from = [c.payload["sources"][0]["feedback"]] + [t for t in c.payload["sources"][0]["transitions"]
                                                                       if not t.endswith(":9")]
        tamper(h2, forge)
        got = problems(audit(tmp_path / want, h2.repo))
        assert want in got or (want == "evidence_out_of_order" and "evidence_key_mismatch" in got), (want, got)
    h3 = Harness(tmp_path / "failed_step")  # a positive pattern step that points at a failed transition
    h3.run(ep_fix(1, "a", 1.0))
    tamper(h3, lambda c: c.payload["sources"][0].update(transitions=["crm:ep0001:0", "crm:ep0001:1"]))
    assert "evidence_outcome_mismatch" in problems(audit(tmp_path / "failed_step", h3.repo))


def test_audit_flags_a_failed_episode_stored_as_positive(tmp_path):
    """Mutant M09."""
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    h.run(ep_task(2, "b", score=0.4))

    def forge(c):
        s = dict(c.payload["sources"][0], episode="crm:ep0002", feedback="crm:ep0002:feedback", role="support",
                 transitions=["crm:ep0002:1", "crm:ep0002:3"], score=1.0)
        c.payload["sources"].append(s)
        c.payload["support"] = 2
        c.evidence_for = ["crm:ep0001", "crm:ep0002"]
    tamper(h, forge)
    got = problems(audit(tmp_path, h.repo))
    assert "failed_episode_stored_as_positive" in got and "source_score_mismatch" in got


def test_audit_flags_hollow_and_tampered_content(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    assert audit(tmp_path, h.repo)["ok"]
    for field, value in (("pattern", []), ("goal", ""), ("slots", {})):
        hx = Harness(tmp_path / field)
        hx.run(ep_task(1, "a"))
        tamper(hx, lambda c, field=field, value=value: c.payload.update({field: value}))
        got = problems(audit(tmp_path / field, hx.repo))
        assert "hollow_experience" in got and "payload_not_reproducible" in got, (field, got)


LEAKY = {
    "leak:email": lambda p: p["pattern"][0]["args"]["params"].update(email=PEOPLE["a"]["email"]),             # M05
    "leak:goal_instruction_run": lambda p: p.update(goal=instruction(PEOPLE["a"])[:80]),                      # M13
    "leak:goal_instruction_word": lambda p: p.update(goal="create tasks for Whitfield [fakecrm]"),
    "leak:constant_in_instruction": lambda p: p["pattern"][1]["args"]["body"].update(owner="Northwind"),      # M20
    "leak:constant_in_observation": lambda p: p["pattern"][1]["args"]["body"].update(owner="gold"),
    "leak:constant_not_structural": lambda p: p["pattern"][1]["args"].update(path={"p0": 77812}),          # M24
    "leak:alnum_id": lambda p: p["pattern"][1]["args"]["body"].update(contact_id=PEOPLE["a"]["contact"]),     # M24
    "leak:instance_key": lambda p: p["pattern"][1]["args"]["body"].update({"Northwind": "<date_1>"}),
    "leak:error_message_word": lambda p: p.update(pitfalls=[{
        "key": "post_fakecrm/v3/tasks", "args": {}, "fix": None, "signature": "0" * 64,
        "error": {"code": 422, "class": "", "message": "contact whitfield has no owner"}}]),
}


@pytest.mark.parametrize("want", sorted(LEAKY))
def test_audit_and_gate_detect_leaks_by_an_independent_rescan(tmp_path, want):
    """Mutants M05 / M13 / M20 / M24 built stores that the first audit CLI accepted: the audit now re-scans what
    is stored against the raw records, and the gate refuses to store it."""
    h = Harness(tmp_path)
    r = ep_fix(1, "a", 1.0) if "error" in want else ep_task(1, "a")
    h.run(r)
    (e,) = h.exps()
    assert scan(e.payload, e.brief, e.body, [r], h.xp.attest(), render(e.payload, 9000)) == []
    tamper(h, lambda c: LEAKY[want](c.payload))
    assert want in problems(audit(tmp_path, h.repo)), problems(audit(tmp_path, h.repo))
    (bad,) = h.exps()
    with h.repo.transaction("probe", t=9, author="learner/XP") as tx:
        reasons = h.xp.gate(tx, bad, "crm/deals")
        tx.rollback()
    assert any(x.startswith(("leak: ", "ids: ")) for x in reasons), reasons


def test_gate_checks_everything_that_is_served_not_only_the_brief(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    (e,) = h.exps()
    for where in ("goal", "body", "enrichment", "consulted"):
        c = e.copy()
        c.payload = json.loads(json.dumps(e.payload))
        if where == "goal":
            c.payload["goal"] = "create tasks for record C_90412"
        elif where == "body":
            c.body = "Follow up with ticket INC-20931\n\nSources: crm:ep0001"
        elif where == "enrichment":
            c.payload["enrichment"] = {"goal": "x", "applies_when": [{"claim": "order ORD-55120 is open", "evidence": []}]}
        else:
            c.payload["consulted"] = [{"key": "get_fakecrm/v3/contacts", "args": [], "content": "text",
                                       "fields": ["results[].INC-20931"], "repeat": 1, "in_pattern": True}]
        with h.repo.transaction("probe", t=9, author="learner/XP") as tx:
            reasons = h.xp.gate(tx, c, "crm/deals")
            tx.rollback()
        assert any(x.startswith("ids: ") for x in reasons), (where, reasons)
        assert e.brief == c.brief  # the brief alone is clean in every case


def test_positive_that_fails_the_leak_scan_is_not_stored_and_the_audit_says_so(tmp_path, monkeypatch):
    h = Harness(tmp_path)
    import swm2.experience.pipeline as pl
    monkeypatch.setattr(pl._leaks, "scan", lambda *a, **kw: [{"class": "email", "where": "payload.goal"}])
    h.run(ep_task(1, "a"))
    (job,) = h.jobs()
    assert not h.exps() and job["state"] == "failed" and job["reason"].startswith("GateRefusal: leak: email@")
    monkeypatch.undo()
    assert problems(audit(tmp_path, h.repo)) == ["job_not_done", "unaccounted"]
    h.xp.drain()
    assert len(h.exps()) == 1 and audit(tmp_path, h.repo)["ok"]


# ------------------------------------------------------------------------------------------------ slotting (XP-L*, M20, M24)
def one(instr, calls, **kw):
    out = extract(raw(1, instr, calls, 1.0), **kw)
    (e,) = out["experiences"]
    return e, out


def test_values_seen_in_the_instruction_or_an_earlier_observation_are_slotted_with_their_source():
    """Mutant M20 (constant-shaped instance values kept)."""
    e, _ = one("Set the tier of account ACC_77812 to gold for region EU.",
               [call("GET", "accounts/ACC_77812", obs={"id": "ACC_77812", "owner": {"full_name": "Dana Whitfield"},
                                                       "segment": "enterprise"}),
                call("POST", "tiers", body={"tier": "gold", "region": "EU", "segment": "enterprise",
                                            "surname": "Whitfield", "mode": "strict"}, obs={"ok": True})])
    body = e["pattern"][-1]["args"]["body"]
    src = {k: e["slots"][v[1:-1]]["from"] for k, v in body.items()}
    assert src["tier"] == "instruction" and src["region"] == "instruction"  # also a 2-character value
    assert src["segment"] == {"step": 0, "field": "segment"}  # a whole leaf of the earlier observation
    assert src["surname"] == {"step": 0, "field": "owner.full_name", "part": True}  # a token inside a leaf
    assert src["mode"] == "agent"  # seen nowhere and not attested as structural: a slot, not a constant
    text = json.dumps(reusable_part(e))
    assert not [v for v in ("gold", "EU", "enterprise", "Whitfield", "strict", "ACC_77812") if v in text]


def test_plain_text_observations_and_documentation_are_sources():
    e, _ = one("Assign the open ticket to its account owner.",
               [search("assignments create"),
                {"action": "api_fetch", "args": {"method": "GET", "url": f"{HOST}/tickets/open"}, "ok": True,
                 "observation": "Ticket 88123 owner: Castellanos (tier gold)"},
                call("POST", "assignments", body={"ticket": "88123", "owner": "Castellanos", "priority": "HIGH",
                                                  "ref": "crm.tasks.create"}, obs={"ok": True})])
    body = e["pattern"][-1]["args"]["body"]
    assert body["priority"] == "HIGH"  # in the documentation text: a structural constant
    assert e["slots"][body["owner"][1:-1]]["from"] == {"step": 0, "field": "", "part": True}
    assert e["slots"][body["ticket"][1:-1]]["from"] == {"step": 0, "field": ""}
    # audit round 2 (XP2-L2): a token of the documentation text is structural for an argument only when the
    # documentation names that argument; here it names "priority", not "ref" -> a slot whose source is the docs
    assert e["slots"][body["ref"][1:-1]]["from"] == "documentation"


def test_numbers_and_identifiers_in_the_path_are_slotted():
    """Mutant M24."""
    e, _ = one("Finish the deal.", [call("GET", "deals", obs={"results": [{"id": 4471, "ref": "DL_99x1"}]}),
                                   call("POST", "deals/4471/close", body={}, obs={"ok": True}),
                                   call("POST", "deals/DL_99x1/notes", body={"n": 5, "big": 123456}, obs={"ok": True})])
    a, b = e["pattern"][1], e["pattern"][2]
    assert a["key"] == "post_fakecrm/v3/deals/{id}/close" and re.fullmatch(r"<id_\d+>", a["args"]["path"]["p0"])
    assert e["slots"][a["args"]["path"]["p0"][1:-1]] == {"type": "id", "from": {"step": 0, "field": "results[].id"}}
    assert re.fullmatch(r"<id_\d+>", b["args"]["path"]["p0"]) and b["args"]["body"]["n"] == "<number>"
    assert re.fullmatch(r"<number_\d+>", b["args"]["body"]["big"])
    assert "4471" not in json.dumps(e) and "DL_99x1" not in json.dumps(reusable_part(e))


def test_instance_route_segment_key_and_data_keys_are_generalised():
    e, _ = one("Archive the workspace of the gold account.",
               [call("GET", "accounts", obs={"Northwind": {"id": "ACC_77812", "slug": "northwind"},
                                             "Bluefjord": {"id": "ACC_20455", "slug": "bluefjord"}}),
                call("POST", "workspaces/northwind/freeze", body={"quotas": {"Northwind": 5000}}, obs={"ok": True})])
    w = e["pattern"][-1]
    assert w["key"] == "post_fakecrm/v3/workspaces/{id}/freeze"
    assert e["slots"][w["args"]["path"]["p0"][1:-1]]["from"] == {"step": 0, "field": "*.slug"}
    (k,) = w["args"]["body"]["quotas"]
    assert re.fullmatch(r"<name_\d+>", k) and e["slots"][k[1:-1]]["from"] == {"step": 0, "field": "<key>"}
    assert e["pattern"][0]["returns"] == []  # keys that are instance names are not listed
    assert key_matches(w["key"], "post_fakecrm/v3/workspaces/northwind/freeze")
    assert not key_matches(w["key"], "post_fakecrm/v3/workspaces/northwind/thaw")
    assert not re.search("northwind|bluefjord", json.dumps(reusable_part(e)) + render(e, 3000), re.I)


def test_error_messages_keep_only_error_vocabulary_and_the_calls_own_words():
    p = PEOPLE["a"]
    bad = call("POST", "tasks", body={"contact": p["contact"]}, ok=False, obs={"error": {
        "code": 422, "message": "Unknown field 'contact': contact whitfield of northwind (C_90412) has no owner Dana"}})
    e, _ = one(instruction(p), [lookup(p), bad, task_ok(p)])
    (pf,) = e["pitfalls"]
    assert pf["error"]["message"] == "Unknown field 'contact': contact <value> of <value> (<id>) has no <value>"
    assert pf["error"]["code"] == 422


def test_cross_episode_attestation_is_order_independent(tmp_path):
    """An enum-shaped value that no instruction, observation or documentation shows stays a constant only when
    two episodes of different tasks used it; the result does not depend on the order of arrival."""
    def ep(n, who, mode):
        p = PEOPLE[who]
        return raw(n, instruction(p), [lookup(p), call("POST", "tasks", body={"contact_id": p["contact"],
                                                                             "mode": mode}, obs={"id": p["task"]})], 1.0)
    alone = extract(ep(1, "a", "strict"))["experiences"][0]
    assert re.fullmatch(r"<value_\d+>", alone["pattern"][-1]["args"]["body"]["mode"])
    final = []
    for order in ([1, 2, 3], [3, 2, 1], [2, 3, 1]):
        h = Harness(tmp_path / "".join(map(str, order)))
        eps = {1: ep(1, "a", "strict"), 2: ep(2, "b", "strict"), 3: ep(3, "c", "lenient")}
        for n in order:
            h.run(eps[n])
        got = {}
        for e in h.exps():
            mode = e.payload["pattern"][-1]["args"]["body"]["mode"]
            got[tuple(sorted(s["episode"] for s in e.payload["sources"]))] = mode if mode == "strict" else "slot"
        final.append(got)
        assert audit(h.root, h.repo)["ok"] and h.restart().xp.recover()["done"] == []
    assert final[0] == final[1] == final[2] == {("crm:ep0001", "crm:ep0002"): "strict", ("crm:ep0003",): "slot"}


# ------------------------------------------------------------------------------------------------ goal (XP-L1)
INSTRUCTIONS = [
    instruction(PEOPLE["a"]),
    "create tasks using contacts fakecrm about contact task and then reply done when finished please",
    "create a renewal task for northwind and tag the harborline deal",
    "Email the summary to Mark and to Will, then notify May of the result.",
    "Create tasks using contacts",
]


@pytest.mark.parametrize("instr", INSTRUCTIONS)
def test_goal_is_an_abstraction_of_the_experience_not_the_instruction(instr):
    p = PEOPLE["a"]
    e, _ = one(instr, [search("crm tasks create"), lookup(p), task_ok(p)])
    goal = e["goal"]
    assert goal.startswith("create tasks")
    assert longest_instruction_run(goal, instr) < GOAL_MAX_RUN  # the hard limit
    api = {"create", "tasks", "using", "contacts", "fakecrm", "about", "task", "contact", "email", "subject", "due",
           "priority"}
    assert set(re.findall(r"[a-z]+", goal.lower())) <= api  # only words of its own operations and argument names
    for name in ("northwind", "harborline", "Mark", "Will", "May", "Dana", "Whitfield", "renewal"):
        assert not re.search(r"\b" + name + r"\b", goal)
    assert extract(raw(1, instr, [lookup(p), task_ok(p)], 1.0))["experiences"][0]["goal"] == \
        extract(raw(1, instr, [lookup(p), task_ok(p)], 1.0))["experiences"][0]["goal"]  # deterministic


def test_goal_verbs_come_from_the_method_or_the_routes_action_word():
    from swm2.experience.extract import op_phrase
    assert op_phrase("post_salesforce/services/data/v61.0/sobjects/Lead") == "create Lead"
    assert op_phrase("patch_salesforce/services/data/v61.0/sobjects/Lead/{id}") == "update Lead"
    assert op_phrase("post_gmail/gmail/v1/users/{id}/messages/send") == "send messages"
    assert op_phrase("post_slack/api/chat.postMessage") == "post chat message"
    assert op_phrase("post_sheets/v4/spreadsheets/{id}/values/{id}:append") == "append values"
    assert op_phrase("delete_fakecrm/v3/tasks/{id}") == "delete tasks"


# ------------------------------------------------------------------------------------------------ parameterization (XP-P1/P2)
def test_queries_are_templates_with_typed_sub_slots():
    p = PEOPLE["a"]
    q1 = f"SELECT Id, Name, StageName FROM Opportunity WHERE Name = '{p['company']} Renewal' AND Amount > 25000 LIMIT 5"
    q2 = "SELECT Id FROM Contact WHERE AccountId = 'ACC_77812' AND Email LIKE '%@northwind.example%' AND Kind = 'Partner'"
    e, _ = one(f"Log a note on the {p['company']} Renewal opportunity for account ACC_77812.",
               [call("GET", "query", params={"q": q1}, obs={"records": [{"Id": "OPP_5531", "Name": "Northwind Renewal"}]}),
                call("GET", "query", params={"q": q2}, obs={"records": [{"Id": p["contact"]}]}),
                call("POST", "notes", body={"opp": "OPP_5531", "contact_id": p["contact"], "text": "Renewal confirmed"},
                     obs={"ok": True})])
    t1, t2 = (s["args"]["params"]["q"] for s in e["pattern"][:2])
    m = re.fullmatch(r"SELECT Id, Name, StageName FROM Opportunity WHERE Name = '<(name_\d+)>' AND Amount > "
                     r"<(number_\d+)> LIMIT <number>", t1)
    assert m, t1  # object, fields and WHERE structure kept; literals are typed slots
    assert e["slots"][m.group(1)] == {"type": "name", "from": "instruction"}
    m2 = re.fullmatch(r"SELECT Id FROM Contact WHERE AccountId = '<(id_\d+)>' AND Email LIKE '%<(\w+)>%' AND "
                      r"Kind = '<(\w+)>'", t2)
    assert m2, t2
    assert e["slots"][m2.group(1)] == {"type": "id", "from": "instruction"}
    assert e["slots"][m2.group(3)]["from"] == "agent"  # an unattested literal is a slot, not a constant
    assert e["pattern"][0]["yields"] and "query" not in {d["type"] for d in e["slots"].values()}
    for needle in ("Northwind", "ACC_77812", "25000", "northwind.example", "Partner"):
        assert needle not in json.dumps(reusable_part(e)), needle


def test_composed_text_and_base64_payloads_record_what_they_were_composed_from():
    p = PEOPLE["a"]
    mail = f"To: {p['email']}\r\nSubject: Renewal for {p['company']}\r\n\r\nHi Dana, your owner is U_5521, due {p['due']}."
    b64 = base64.urlsafe_b64encode(mail.encode()).decode()
    e, _ = one(instruction(p, "Email a renewal reminder"),
               [lookup(p), call("POST", "messages/send", body={"raw": b64}, obs={"id": "M_1"})])
    slot = e["slots"][e["pattern"][-1]["args"]["body"]["raw"][1:-1]]
    assert slot["type"] == "text" and slot["from"] == "composed" and slot["encoding"] == "base64"
    kinds = {e["slots"][m]["type"]: e["slots"][m]["from"] for m in slot["mentions"]}
    assert kinds["email"] == "instruction" and kinds["date"] == "instruction"
    assert kinds["id"] == {"step": 0, "field": "results[].owner"}  # the owner id came from the lookup
    assert [s["key"] for s in e["pattern"]] == ["get_fakecrm/v3/contacts", "post_fakecrm/v3/messages/send"]
    text = render(e, 3000)
    assert "composed (base64-encoded) from <" in text and "text composed" in text and "composed by you" not in text
    assert b64 not in json.dumps(e) and p["email"] not in json.dumps(reusable_part(e))


def test_agent_composed_share_is_small_on_the_synthetic_stream(tmp_path):
    h = Harness(tmp_path)
    for n, (kind, who) in enumerate([(ep_task, "a"), (ep_task, "b"), (ep_note, "c"), (ep_fix, "a")], 1):
        h.run(kind(n, who) if kind is not ep_fix else ep_fix(n, who, 1.0))
    src = audit(tmp_path, h.repo)["slot_sources"]
    assert src.get("agent", 0) == 0 and src["instruction"] >= 2 and src["step"] >= 2 and src["composed"] >= 2


# ------------------------------------------------------------------------------------------------ consulted sources
def test_text_bearing_reads_before_the_first_write_are_listed_as_consulted(tmp_path):
    p = PEOPLE["a"]
    policy = ("Refund policy for enterprise accounts: every refund above the approval limit needs a written note "
              "from the account owner before the task is created.")
    calls = [search("crm tasks create"),
             call("GET", "mail/messages", params={"q": "refund policy"},
                  obs={"messages": [{"id": "MSG_77120", "body": policy, "from": "ops@northwind.example"}]}),
             call("GET", "sheets/values", obs={"values": [["tier", "limit"], ["gold", "5000"], ["basic", "900"]]}),
             call("GET", "mail/messages", params={"q": "refund policy"}, obs={"messages": []}),
             lookup(p), task_ok(p),
             call("GET", "docs/pages", obs={"pages": [{"text": policy}]})]  # after the first write: not consulted
    r = raw(1, instruction(p), calls, 1.0)
    (e,) = extract(r)["experiences"]
    assert [s["key"] for s in e["pattern"]] == ["get_fakecrm/v3/contacts", "post_fakecrm/v3/tasks"]  # unchanged
    assert e["consulted"] == [
        {"key": "get_fakecrm/v3/mail/messages", "args": ["params.q"], "content": "mail", "fields": ["messages[].body"],
         "repeat": 1, "in_pattern": False},
        {"key": "get_fakecrm/v3/sheets/values", "args": [], "content": "sheet values", "fields": ["values[][]"],
         "repeat": 1, "in_pattern": False}]
    assert "using contacts, messages, values" in e["goal"]
    text = render(e, 3000)
    assert "Consulted before the first write" in text and "-> mail in messages[].body" in text
    blob = json.dumps(reusable_part(e)) + text
    assert not [w for w in ("Refund", "approval", "MSG_77120", "ops@", "gold", "5000") if w in blob]
    h = Harness(tmp_path)
    h.run(r)
    assert h.exps()[0].payload["consulted"] == e["consulted"] and audit(tmp_path, h.repo)["ok"]
    for budget in (400, 120, 60, 25):
        assert len(render(e, budget)) // 4 <= budget


def test_attest_counts_task_refs_not_episodes():
    # audit round 2 (XP2-L8): a "free" use carries a fingerprint (<other argument values>.<instruction>); two task
    # refs attest a value only when both halves differ; documentation items carry their strength ("arg" | "text")
    a = Attest()
    item = ("arg", "post_x/v1/t", "body.mode", "strict")
    a.add("task-1", {"free": [list(item) + ["a1.i1"]]})
    a.add("task-1", {"free": [list(item) + ["a1.i1"]]})  # a second episode of the same task ref adds nothing
    assert not a.ok(item, "task-1", seen=False, fp="a2.i2") and a.ok(item, "task-2", seen=False, fp="a2.i2")
    assert not a.ok(item, "task-2", seen=True)  # a value the episode itself was shown needs two other tasks
    a.add("task-3", {"free": [list(item) + ["a3.i3"]]})
    assert a.ok(item, "task-2", seen=True) and not a.ok(item, "task-2", seen=True, enum_like=False)
    a.add("task-9", {"doc": [["arg", "post_x/v1/t", "body.kind", "text/plain", "arg"]]})
    assert a.ok(("arg", "post_x/v1/t", "body.kind", "text/plain"), "task-1", seen=True, enum_like=False)


def test_tombstone_is_not_an_experience(tmp_path):
    h = Harness(tmp_path)
    h.run(ep_task(1, "a"))
    (e,) = h.exps()
    h.xp.record(ep_note(1, "a"))
    h.xp.drain()
    t = h.repo.get(e.id)
    assert t.payload_type == TOMBSTONE_TYPE and t.status == "retired" and not t.evidence_for and not t.body
    assert [x.id for x in h.exps()] != [e.id] and len(h.exps()) == 1 and audit(tmp_path, h.repo)["tombstones"] == 1
