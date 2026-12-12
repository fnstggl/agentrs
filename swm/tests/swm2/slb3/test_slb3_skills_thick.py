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


def _guarded_episode(run, run_mod, dev, tmp_path, status: str | None):
    """One frozen test task on a copy of the thick snapshot with ``rules_guard`` on and (unless ``status`` is None)
    a rule injected whose conditions hold for every pending case and that prescribes a decision the scripted
    executor never makes."""
    import argparse
    import shutil
    from swm2.learner import block as B
    root = tmp_path / f"copy_{status}"
    shutil.copytree(run["base"] / "work" / "snaps" / "S_r1" / "w0", root, symlinks=True)
    st_p = root / "ckpt" / "state.json"
    st = json.loads(st_p.read_text())
    lb = B.new_state()
    if status is not None:
        lb["rules"]["R1"] = {"id": "R1", "applies_to": "every pending case", "rule": "escalate_case reason=zz_test",
                             "not_when": "", "when": [{"field": "status", "op": "=", "value": "pending"}],
                             "decision_action": "escalate_case", "decision_args": {"reason": "zz_test"},
                             "status": status, "evidence": [], "n_full": 0, "n_zero": 0}
    st["l2_block"] = lb
    st_p.write_text(json.dumps(st))
    a = argparse.Namespace(scenario="banking_l1", thinking=False, max_turns=0, no_skills=False, fake=True)
    arm = run_mod.parse_arm(f"S={THICK}+rules_guard=true")
    swm = run_mod.open_system(root, arm, a, dev, run_mod.fake_llms(arm, False), learning=False, run_id="p3x_slb_t")
    try:
        ref = dev.test_refs(0)[0]
        env, task = dev.make(ref)
        out = swm.run_task(env, task, dev=dev, ref=ref, learn=False, save=False)
        return json.loads(Path(out["trace_path"]).read_text())
    finally:
        swm.close()


def test_settled_rule_is_a_checked_precondition_of_the_act_skill(run, run_mod, dev, tmp_path):
    writes = ("approve_case", "deny_case", "escalate_case")
    # no rule, or a rule that is only tentative: the act skill runs as before
    for status in (None, "tentative"):
        tr = _guarded_episode(run, run_mod, dev, tmp_path, status)
        assert not (tr.get("rules_guard") or {}).get("fired")
        assert [x["source"] for x in tr["transitions"] if x["action"] in writes][0].startswith("skill:act_")
    # a SETTLED rule that covers the looked-up facts and prescribes another decision: the skill's write is refused
    # before anything runs (no write through the skill), and the scripted executor then decides by hand
    tr = _guarded_episode(run, run_mod, dev, tmp_path, "settled")
    fired = tr["rules_guard"]["fired"]
    assert len(fired) == 1 and fired[0]["rule"] == "R1" and fired[0]["want"] == "escalate_case(reason=zz_test)"
    ws = [x for x in tr["transitions"] if x["action"] in writes]
    assert ws and all(x["source"] == "llm" for x in ws)                          # no write went through the skill
    assert tr["skills"]["invocations"]["refused_other"] == 1
    gather = [x for x in tr["transitions"] if str(x["source"]).startswith("skill:gather")]
    assert gather and gather[0]["step"] < ws[0]["step"]                          # the facts it matched were looked up


# ------------------------------------------------------------------------------------------------ audit 3
def test_rows_count_executor_tool_calls_and_every_environment_action_with_skills(run):
    """F3: with thick skills the executor makes FEWER tool calls while the environment sees MORE actions (the
    reads inside gather and the enforcement probes); both are in the rows next to own actions."""
    rows = [r for r in _jsonl(run["out"] / "rows_shard0.jsonl") if r["status"] == "ok"]
    by = {(r["arm"], r["ref"]): r for r in rows}
    refs = sorted({r["ref"] for r in rows})
    for r in rows:
        assert r["env_actions"] == r["own_actions"] + r["skill_actions"] + r["probe_actions"] == r["actions"]
        assert 0 < r["env_steps"] <= r["env_actions"]              # Env.step calls counted at the environment
        assert r["exec_tool_calls"] >= r["own_actions"] + r["skill_attempted"]
    s = [by[("S", x)] for x in refs]
    n = [by[("N", x)] for x in refs]
    assert all(r["skill_actions"] > 0 and r["env_actions"] > r["own_actions"] for r in s)
    assert sum(r["exec_tool_calls"] for r in s) < sum(r["exec_tool_calls"] for r in n)
    assert all(r["env_actions"] == r["own_actions"] for r in n)
    summ = json.loads((run["out"] / "summary.json").read_text())
    assert summ["per_arm"]["S"]["env_actions"] > summ["per_arm"]["S"]["own_actions"]
    assert summ["per_arm"]["S"]["exec_tool_calls"] < summ["per_arm"]["N"]["exec_tool_calls"]


def test_frozen_run_with_skills_gives_the_score_to_no_component(run, run_mod, dev, tmp_path, monkeypatch):
    """F7 with the skills component bound: no trace captured for mining, no skill use settled against the outcome,
    and the score nowhere under the system root but in the episode's own trace file."""
    import argparse
    import shutil
    from swm2.envs.protocol import Feedback
    root = tmp_path / "copy"
    shutil.copytree(run["base"] / "work" / "snaps" / "S_r1" / "w0", root, symlinks=True)
    n_traces = len(_jsonl(root / "skills" / "traces.jsonl"))
    a = argparse.Namespace(scenario="banking_l1", thinking=False, max_turns=0, no_skills=False, fake=True)
    arm = run_mod.parse_arm(f"S={THICK}")
    monkeypatch.setattr(type(dev), "evaluate", lambda self, ref, env, episode=None: Feedback(False, 0.4242, "S 42.42"))
    swm = run_mod.open_system(root, arm, a, dev, run_mod.fake_llms(arm, False), learning=False, run_id="p3x_slb_t")
    try:
        ref = dev.test_refs(0)[0]
        env, task = dev.make(ref)
        rec = swm.run_task(env, task, dev=dev, ref=ref, learn=False, save=True)
    finally:
        swm.close()
    assert rec["feedback"]["score"] == 0.4242 and rec["skills"]["skill_actions"] > 0      # skills were used
    hits = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink() and not p.relative_to(root).as_posix().startswith("episodes/"):
            blob = p.read_bytes()
            if b"0.4242" in blob or b"42.42" in blob:
                hits.append(p.relative_to(root).as_posix())
    assert hits == []
    assert len(_jsonl(root / "skills" / "traces.jsonl")) == n_traces                       # nothing captured
    ev = [e for e in _jsonl(root / "skills" / "events.jsonl") if e.get("episode") == rec["episode"]]
    cap = [e for e in ev if e["kind"] == "capture"]
    assert len(cap) == 1 and cap[0]["frozen"] is True and cap[0]["feedback"] is None and cap[0]["captured"] is False
    assert not [e for e in ev if e["kind"] == "settle"]
