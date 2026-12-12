"""SWM3 thick skills on ServeLearnBench (development scenario banking_l1), through the runner
experiments/swm3/slb/run.py, fake models only -- MECHANICS, never evidence. Run inside the VM so that the compiled
skills execute under the nsbox sandbox:

  SWM_VM_VENV=/home/<vm user>/swm/slb-venv scripts/vm/run.sh -e SWM_VM_VENV -- \\
      python -m pytest tests/swm2/slb3/test_slb3_skills_thick.py -q -p no:cacheprovider

What is shown: with ``skills_thick`` the acquisition job compiles (no model call) a READ-ONLY gather skill from the
recurring lookups of the served tasks and an act skill for the recurring decision write, validates both on fresh
copies of served tasks (never a test task) through the whole ladder, and admits them; the scripted executor then
works gather -> decide -> act, and its OWN environment actions per task drop by more than half against the same
stream -- and, on the frozen test tasks, against the same snapshot with the skills component off, which is served
no admitted-skill text. No task text is printed.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slb3_helpers import TRACK  # noqa: E402,F401

THICK = "R2+skills_auto=true+skills_thick=true"
ARMS = ["--arms", f"S={THICK}", f"N={THICK}+snapshot=S+skills=none"]
BASE = ["--scenario", "banking_l1", "--windows", "0", "--serving-per-window", "16", "--test-per-window", "4",
        "--fake", "--run-id", "p3x_slb_thick_faketest"]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


@pytest.fixture(scope="module")
def run(run_mod, tmp_path_factory):
    base = tmp_path_factory.mktemp("slb3_thick")
    args = BASE + ARMS + ["--work", str(base / "work"), "--out", str(base / "out")]
    rc = {"learn": run_mod.main(["learn", "--arm", "S"] + args), "test": run_mod.main(["test"] + args),
          "analyze": run_mod.main(["analyze"] + args), "skills": run_mod.main(["skills", "--block", "4"] + args)}
    return {"base": base, "rc": rc, "root": base / "work" / "systems" / "S_r1", "out": base / "out"}


def test_gather_and_act_skills_are_compiled_and_admitted_from_served_tasks_only(run):
    assert run["rc"] == {"learn": 0, "test": 0, "analyze": 0, "skills": 0}
    root = run["root"]
    st = json.loads((root / "skills" / "auto" / "state.json").read_text())
    cands = st["candidates"]
    gather = [c for k, c in cands.items() if k.startswith("gather:")]
    act = [c for k, c in cands.items() if k.startswith("act:")]
    assert gather and gather[0]["stage"] == "admitted" and gather[0]["status"] in ("admitted_L2", "trusted")
    assert any(c["stage"] == "admitted" for c in act)
    assert st["synth_calls"] == 0 and st["spent_usd"] == 0                    # compiled: no model call at all
    assert all(c["rungs"].get(r) == "pass" for c in gather + [c for c in act if c["stage"] == "admitted"]
               for r in ("static_gate", "L1", "rules", "contract", "L2"))
    # validation ran on fresh copies of SERVED tasks only, under the kernel sandbox
    audit = _jsonl(root / "skills" / "audit.jsonl")
    assert audit and all(re.fullmatch(r"s\d{4}", x["instance"]) for x in audit)
    runs = _jsonl(root / "skills" / "skill_runs.jsonl")
    if sys.platform.startswith("linux"):
        assert {r.get("backend") for r in runs if r.get("level") in ("L1", "L2")} == {"nsbox"}
    ev = _jsonl(root / "skills" / "events.jsonl")
    assert any(e["kind"] == "auto_admitted" and e.get("compiled") == "gather" for e in ev)


def test_serving_stream_own_actions_fall_by_more_than_half(run):
    rows = _jsonl(run["out"] / "serving_S_r1.jsonl")
    assert len(rows) == 16
    first = next(i for i, r in enumerate(rows) if r["skill_actions"] > 0)
    before = [r["own_actions"] for r in rows[:first]]
    last = rows[-4:]
    assert all(r["skill_succeeded"] == r["skill_attempted"] >= 2 for r in last)       # gather, then act
    assert all(r["own_actions"] == 1 for r in last)                                   # only ``finish`` is its own
    assert sum(r["own_actions"] for r in last) / 4 * 2 < sum(before) / len(before)
    assert all(0 < r["skill_surface_tokens"] <= 1500 for r in last)
    rep = json.loads((run["out"] / "skills_report.json").read_text())["streams"]["S_r1"]
    cv = rep["curve"]
    assert cv[0]["own_actions"] > 2 * cv[-1]["own_actions"] and cv[-1]["skill_actions"] > cv[0]["skill_actions"]


def test_frozen_test_with_skills_vs_the_same_snapshot_with_skills_off(run):
    rows = [r for r in _jsonl(run["out"] / "rows_shard0.jsonl") if r["status"] == "ok"]
    by = {(r["arm"], r["ref"]): r for r in rows}
    refs = sorted({r["ref"] for r in rows})
    assert len(refs) == 4 and all(("S", x) in by and ("N", x) in by for x in refs)
    own_s = sum(by[("S", x)]["own_actions"] for x in refs)
    own_n = sum(by[("N", x)]["own_actions"] for x in refs)
    assert own_s * 2 < own_n and all(by[("N", x)]["skill_actions"] == 0 for x in refs)
    assert sum(by[("S", x)]["exec_turns"] for x in refs) < sum(by[("N", x)]["exec_turns"] for x in refs)
    summ = json.loads((run["out"] / "summary.json").read_text())
    pair = summ["paired_diff_use_task_cluster_ci95"]
    key = "S-N:own_actions" if "S-N:own_actions" in pair else "N-S:own_actions"
    assert pair[key][0] != 0 and "skill_surface_tokens" in summ["per_arm"]["S"]
    # the control is clean: no admitted-skill text reached the executor of the N arm
    for x in refs:
        with gzip.open(run["out"] / "traces" / "N" / f"r1_{x}.json.gz", "rt") as f:
            blob = f.read()
        assert "gather_case" not in blob and "skill__" not in blob and "act_approve_case" not in blob
