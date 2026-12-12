"""Decision-aware experiences on banking_l1 with the scripted executor (fake models; operations, slots, conditions
and counts only -- no task text). The learning stream of the ``slb_run`` fixture contains requests on which the
executor's default write scored 0 WITHOUT an errored action. Before extraction version 3 nothing was learned from
them and the stored procedure for that write was shown as an unconditional plan on every similar request -- also on
those requests, where the plan-following executor then took the wrong write again."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("servelearnbench")

from slb3_helpers import Recorder

from swm2.experience import decision as D
from swm2.slb.fakes import ScriptedSLBExecutor

PLAN_WRITE = "approve_case"      # what the scripted executor takes by default (and what the stored plan names)
OWN_WRITE = "finish"             # the test's executor, left to itself, declines to decide and ends the episode
                                 # (the other decision tools need a reason value only the hidden policy knows)


def _experiences(root: Path) -> list:
    from swm2.experience.serving import is_experience
    from swm2.knowledge import Repository
    repo = Repository.open(root / "knowledge")
    return [e for e in (repo.view.peek(i) for i in repo.view.ids())
            if is_experience(e) and e.status in ("confirmed", "hypothesis") and e.payload["polarity"] == "positive"]


def _own(instruction: str, writes: list[str]):
    return OWN_WRITE, {}


def _episode(run_mod, dev, root: Path, ref: str):
    a = argparse.Namespace(scenario="banking_l1", thinking=False, max_turns=0, no_skills=False, fake=True)
    ex = ScriptedSLBExecutor(decide=_own, prefer_plan=True)   # follows a shown plan, else decides by itself
    rec = Recorder(ex)
    swm = run_mod.open_system(root, run_mod.parse_arm("R2"), a, dev, {"executor_llm": rec}, learning=False,
                              run_id="p3x_slb_t")
    try:
        env, task = dev.make(ref)
        swm.run_task(env, task, dev=dev, ref=ref, learn=False, save=False)
    finally:
        swm.close()
    writes = [t["name"] for t in env.trace if t["kind"] == "tool" and not dev.is_read(t["name"])]
    assert env.finished
    return ex, rec, writes                                   # the decision tools it called (``finish`` is not one)


def test_the_plan_following_executor_no_longer_takes_the_wrong_write_on_the_contrast_case(
        slb_run, run_mod, dev, tmp_path, monkeypatch, capsys):
    live = slb_run["base"] / "work" / "systems" / "R2_r1"
    exps = [e for e in _experiences(live) if PLAN_WRITE in [s["key"] for s in e.payload["pattern"]]]
    assert exps, "no stored experience for the default write"
    contrast = [(e, r) for e in exps for r in e.payload.get("decision_evidence") or []
                if r["label"] == "contrast_same_write"]
    assert contrast, "no failed-without-error episode became a contrast record"
    e, row = contrast[0]
    p = e.payload
    # the contrast is recorded: the write is conditioned (not_when) or ambiguous -- never an unconditional plan
    assert p["decision_state"] in ("conditioned", "ambiguous") and not (p["decision_state"] == "conditioned"
                                                                        and not p["applies_when"])
    assert row["score"] < 1.0 and row["episode"] in e.evidence_for
    assert [r["key"] for r in p["decision"]["reads"]][0] == "get_case_details"
    oc = json.loads((live / "experience" / "outcomes" / f"{row['episode'].split(':')[1]}.json").read_text())
    assert oc["skip_reason"] is None and any(x["outcome"] == "contrast" for x in oc["results"])
    ref = str(row["ref"])

    # ---- the same request again, frozen, with an executor that follows any plan it is shown
    root = tmp_path / "v3"
    shutil.copytree(live, root, symlinks=True)
    ex, rec, writes = _episode(run_mod, dev, root, ref)
    system = rec.seen[0]["system"]
    assert "Check first" in system and D.CHECK_LINE in system              # the lookup first; mechanics still shown
    assert f"{PLAN_WRITE}: case_id=<id_" in system
    assert ex.followed_plan == 0 and writes == [], writes                    # no plan for it here: its own decision

    # ---- control: with the decision state ignored (the behaviour before version 3) the SAME executor follows
    # the unconditional plan into the wrong write
    monkeypatch.setattr(D, "state_of", lambda payload: "n/a")
    root2 = tmp_path / "v2like"
    shutil.copytree(live, root2, symlinks=True)
    ex2, rec2, writes2 = _episode(run_mod, dev, root2, ref)
    assert "Plan (worked in" in rec2.seen[0]["system"] and ex2.followed_plan == 1
    assert writes2 == [PLAN_WRITE]
    with capsys.disabled():
        print("\n--- decision item of the default write (operations, slots, conditions only) ---")
        print(f"state={p['decision_state']} support={p['support']} "
              f"contrast_records={sum(1 for _, r in contrast if _ is e)}")
        for c in p["applies_when"]:
            print("  applies_when:", D.cond_text([c]), c["support"])
        for c in p["not_when"]:
            print("  not_when:", D.cond_text([c]), c["support"])
        for a in p["alternatives"]:
            print("  alternative:", a["writes"], "full", a["full"], "below", a["below_full"])
        print(f"  contrast case: v3 executor wrote {writes}, v2-like executor wrote {writes2}")
