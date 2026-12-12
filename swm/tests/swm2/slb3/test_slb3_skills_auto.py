"""Automatic skill acquisition on ServeLearnBench (development scenario banking_l1), through the runner
experiments/swm3/slb/run.py, fake models only -- MECHANICS, never evidence. Run inside the VM so that the learned
Python skill executes under the nsbox sandbox:

  SWM_VM_VENV=/home/<vm user>/swm/slb-venv scripts/vm/run.sh -e SWM_VM_VENV -- \\
      python -m pytest tests/swm2/slb3/test_slb3_skills_auto.py -q -p no:cacheprovider

What is shown: the post-task learner (ScriptedL2, variant "swm3") never calls a skill tool; the pipeline job
synthesises ONE skill for the recurring decision write from the served tasks, validates it on fresh copies of served
tasks (never a test task), admits it; from the next task on the executor's decision write runs inside the skill; the
frozen test tasks are run with the skill available and, from the SAME snapshot, with the skills component off; the
rows carry own / skill actions and invocations; the ``skills`` command prints the curve. No task text is printed.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slb3_helpers import TRACK  # noqa: E402,F401

ARMS = ["--arms", "S=R2+skills_auto=true", "N=R2+skills_auto=true+snapshot=S+skills=none"]
BASE = ["--scenario", "banking_l1", "--windows", "0", "--serving-per-window", "12", "--test-per-window", "3",
        "--fake", "--run-id", "p3x_slb_skills_faketest"]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


@pytest.fixture(scope="module")
def run(run_mod, tmp_path_factory):
    base = tmp_path_factory.mktemp("slb3_skills")
    args = BASE + ARMS + ["--work", str(base / "work"), "--out", str(base / "out")]
    rc = {"learn": run_mod.main(["learn", "--arm", "S"] + args), "learn_N": run_mod.main(["learn", "--arm", "N"] + args),
          "test": run_mod.main(["test"] + args), "analyze": run_mod.main(["analyze"] + args),
          "skills": run_mod.main(["skills", "--block", "4"] + args)}
    return {"base": base, "rc": rc, "args": args, "root": base / "work" / "systems" / "S_r1", "out": base / "out"}


def test_runner_binds_and_the_job_admits_from_served_tasks_only(run):
    assert run["rc"] == {"learn": 0, "learn_N": 0, "test": 0, "analyze": 0, "skills": 0}
    assert not (run["base"] / "work" / "systems" / "N_r1").exists()            # N has no learning run of its own
    root = run["root"]
    ev = _jsonl(root / "skills" / "events.jsonl")
    assert [e["kind"] for e in ev].count("bind") == 1
    # the learner never asked for a skill; the job did the whole ladder
    for p in sorted((root / "episodes").glob("*.json")):
        log = (json.loads(p.read_text()).get("l2") or {}).get("log", [])
        assert not [x for x in log if x.get("kind") == "tool" and str(x.get("tool", "")).startswith("skill_")]
    st = json.loads((root / "skills" / "auto" / "state.json").read_text())
    cands = list(st["candidates"].values())
    done = [c for c in cands if c.get("status") in ("admitted_L2", "trusted")]
    assert len(done) == 1 and st["synth_calls"] == 1 and done[0]["rungs"]["contract"] == "pass"
    assert done[0]["rungs"]["L2"] == "pass" and done[0]["n_instances"] >= 3
    # validation ran on fresh copies of SERVED tasks only (never a test-set task)
    audit = _jsonl(root / "skills" / "audit.jsonl")
    assert audit and all(re.fullmatch(r"s\d{4}", x["instance"]) for x in audit)
    runs = _jsonl(root / "skills" / "skill_runs.jsonl")
    assert runs and {r.get("backend") for r in runs if r.get("level") in ("L1", "L2")} == {"nsbox"} \
        if sys.platform.startswith("linux") else True


def test_serving_rows_show_own_actions_falling_and_skill_actions_rising(run):
    rows = _jsonl(run["out"] / "serving_S_r1.jsonl")
    assert len(rows) == 12 and all("own_actions" in r and "skill_actions" in r for r in rows)
    first = next(i for i, r in enumerate(rows) if (r.get("skills_auto") or {}).get("library", {}).get("executable"))
    assert all(r["skill_actions"] == 0 for r in rows[: first + 1])
    used = [r for r in rows[first + 1:] if r["skill_actions"] > 0]
    assert used, [(r["own_actions"], r["skill_actions"], r["skill_attempted"]) for r in rows]
    assert rows[first + 1]["skill_actions"] > 0 and rows[first + 1]["skill_succeeded"] == 1   # used at task k+1
    assert all(r["skills_used"] for r in used)
    # the decision write moved into the skill: one own action fewer than the same task shape before admission
    before = [r["own_actions"] for r in rows[: first + 1] if r["skill_actions"] == 0]
    assert min(r["own_actions"] for r in used) < max(before)
    rep = json.loads((run["out"] / "skills_report.json").read_text())["streams"]["S_r1"]
    cv = rep["curve"]
    assert [c["n"] for c in cv] == [4, 4, 4] and cv[0]["skill_actions"] < cv[-1]["skill_actions"] or \
        cv[1]["skill_actions"] > 0
    assert rep["library"][-1]["executable"] + rep["library"][-1]["suspect"] >= 1
    assert rep["acquisition"]["synthesized"] == 1 and (run["out"] / "skills_events_S_r1.jsonl").exists()


def test_frozen_test_with_skills_vs_same_snapshot_without(run):
    rows = [r for r in _jsonl(run["out"] / "rows_shard0.jsonl") if r["status"] == "ok"]
    by = {(r["arm"], r["ref"]): r for r in rows}
    refs = sorted({r["ref"] for r in rows})
    assert len(refs) == 3 and all(("S", x) in by and ("N", x) in by for x in refs)
    assert all(re.fullmatch(r"w0t\d{3}", x) for x in refs)
    assert all(by[("N", x)]["skill_actions"] == 0 and by[("N", x)]["skill_attempted"] == 0 for x in refs)
    s_rows = [by[("S", x)] for x in refs]
    snap_lib = json.loads((run["root"] / "ckpt" / "skills" / "skills.json").read_text())["status"]
    if snap_lib["admitted"]:                                  # the skill was in service when the window closed
        assert any(r["skill_actions"] > 0 and r["skill_succeeded"] >= 1 for r in s_rows)
        assert sum(r["own_actions"] for r in s_rows) < sum(by[("N", x)]["own_actions"] for x in refs)
    summ = json.loads((run["out"] / "summary.json").read_text())
    assert set(summ["per_arm"]) == {"S", "N"} and "skill_share" in summ["per_arm"]["S"]
    assert "S-N:own_actions" in summ["paired_diff_use_task_cluster_ci95"] or \
        "N-S:own_actions" in summ["paired_diff_use_task_cluster_ci95"]
    # the snapshot both arms were tested on is the one the learning run wrote, untouched
    meta = json.loads((run["base"] / "work" / "snaps" / "S_r1" / "w0.json").read_text())
    assert meta["digest"] == __import__("run").tree_digest(run["base"] / "work" / "snaps" / "S_r1" / "w0")
