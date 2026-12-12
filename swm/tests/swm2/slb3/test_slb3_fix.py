"""Audit round 3, the repairs that need the ServeLearnBench runner (banking_l1, fake models -- MECHANICS only):

* F1: the fair notes baseline R1B (``l2_block_mode=notes``) through learn / frozen test / export;
* F3: executor tool calls and environment actions in the rows and the analysis, next to own actions;
* F7: in a frozen run (``learn=False``) the score reaches no component of the system.

  SWM_VM_VENV=/home/<vm user>/swm/slb-venv scripts/vm/run.sh -e SWM_VM_VENV -- \\
      python -m pytest tests/swm2/slb3/test_slb3_fix.py -q -p no:cacheprovider
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("servelearnbench")

from slb3_helpers import Recorder

BLOCK = "R2+l2_block=4+procedures=false"
ARMS = ["--arms", f"B={BLOCK}", f"N={BLOCK}+l2_block_mode=notes"]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


@pytest.fixture(scope="module")
def fix_run(run_mod, tmp_path_factory):
    base = tmp_path_factory.mktemp("slb3fix")
    args = ["--scenario", "banking_l1", "--windows", "0,1", "--serving-per-window", "9", "--test-per-window", "2",
            "--fake", "--no-skills", *ARMS, "--work", str(base / "work"), "--out", str(base / "out")]
    for arm in ("B", "N"):
        assert run_mod.main(["learn", "--arm", arm] + args) == 0
    assert run_mod.main(["test"] + args) == 0
    assert run_mod.main(["analyze"] + args) == 0
    return {"base": base, "args": args, "out": base / "out", "work": base / "work"}


# ------------------------------------------------------------------------------------------------ R1B
def test_notes_arm_has_the_block_learners_sessions_flushes_and_material(fix_run):
    out, work = fix_run["out"], fix_run["work"]
    rows = {a: _jsonl(out / f"serving_{a}_r1.jsonl") for a in ("B", "N")}
    ran = lambda rs: [(r["window"], r["pos"], r["l2_block"]["block"]) for r in rs if r["l2_block"]["block"]]  # noqa: E731
    assert ran(rows["N"]) == ran(rows["B"]) == [(0, 3, 1), (0, 7, 2), (1, 3, 4), (1, 7, 5)]
    flush = {a: [(f["window"], f["block"], f["n"], f["flush"]) for f in _jsonl(out / f"blocks_flush_{a}_r1.jsonl")]
             for a in ("B", "N")}
    assert flush["N"] == flush["B"] == [(0, 3, 1, True), (1, 6, 1, True)]
    assert all(("learner_L2B" in r["usage"]) == bool(r["l2_block"]["block"]) for r in rows["N"])
    assert all("learner_notes" not in r["usage"] and "learner_L2" not in r["usage"] for r in rows["N"])
    st = json.loads((work / "snaps" / "N_r1" / "w1" / "ckpt" / "state.json").read_text())
    lb = st["l2_block"]
    assert lb["rules"] == {} and lb["pending"] == [] and lb["n_blocks"] == 6 and len(lb["episodes"]) == 18
    assert st["config"]["l2_block_mode"] == "notes" and st["config"]["rules_guard"] is False
    # block 1 of both arms: the same request records -> the same material apart from the current-document section
    b1 = {a: json.loads((out / f"rules_{a}_r1" / "blocks" / "b001.json").read_text()) for a in ("B", "N")}
    assert "CURRENT NOTES DOCUMENT" in b1["N"]["material"] and "CURRENT RULEBOOK" in b1["B"]["material"]
    assert "CURRENT RULEBOOK" not in b1["N"]["material"]
    tools = lambda d: {e["tool"] for e in d.get("log") or [] if e.get("kind") == "tool"}             # noqa: E731
    assert tools(b1["N"]) <= {"notes_write"} and tools(b1["B"]) <= {"rule_set", "rule_retire"}
    # the export next to the rows: the document and the briefing it renders to
    doc = json.loads((out / "rules_N_r1" / "notes.json").read_text())
    brief = (out / "rules_N_r1" / "briefing.txt").read_text()
    assert doc == lb.get("notes", {"text": "", "version": 0}) and (not doc["text"] or doc["text"] in brief)
    assert not (out / "rules_N_r1" / "rulebook.json").read_text().count('"R1"')
    # the plan: the mode is part of the notes arm only, so plans pinned before the field existed keep their hash
    plan = json.loads((out / "plan.json").read_text())
    assert plan["arms"]["N"]["config"]["l2_block_mode"] == "notes" and "l2_block_mode" not in plan["arms"]["B"]["config"]
    diff = {k for k in plan["arms"]["N"]["config"] if plan["arms"]["N"]["config"][k] != plan["arms"]["B"]["config"].get(k)}
    assert diff == {"l2_block_mode"}                                         # executor and learner settings alike


def test_notes_document_reaches_the_executor_at_turn_zero_and_frozen(fix_run, run_mod, dev, tmp_path):
    from swm2.knowledge.schema import approx_tokens
    from swm2.learner import block as B
    from swm2.learner import notes_block as NB
    root = tmp_path / "copy"
    shutil.copytree(fix_run["work"] / "snaps" / "N_r1" / "w1", root, symlinks=True)
    st_p = root / "ckpt" / "state.json"
    st = json.loads(st_p.read_text())
    if not (st["l2_block"].get("notes") or {}).get("text"):   # the scripted executor happened to score everything
        st["l2_block"]["notes"] = {"text": "- a test note", "version": 1}
        st_p.write_text(json.dumps(st))
    a = argparse.Namespace(scenario="banking_l1", thinking=False, max_turns=0, no_skills=True, fake=True)
    arm = run_mod.parse_arm(ARMS[2])
    llms = run_mod.fake_llms(arm, False)
    rec = Recorder(llms["executor_llm"])
    swm = run_mod.open_system(root, arm, a, dev, {**llms, "executor_llm": rec}, learning=False, run_id="p3x_slb_t")
    try:
        before = json.dumps(swm.state["l2_block"], sort_keys=True)
        env, task = dev.make("w1t000")
        out = swm.run_task(env, task, dev=dev, ref="w1t000", learn=False, save=False)
        tr = json.loads(Path(out["trace_path"]).read_text())
        text = NB.render(swm.state["l2_block"])
        assert text.startswith(B.HEAD_COMMON + "\n") and text in rec.seen[0]["system"]
        assert B.RULE_LEGEND.strip() not in rec.seen[0]["system"]             # no rule legend: there are no rules
        assert tr["rules"]["tokens"] == approx_tokens(text) and tr["rules"]["notes"] is True and tr["rules"]["rules"] == 0
        assert "rules_guard" not in tr and "l2_block" not in tr
        assert json.dumps(swm.state["l2_block"], sort_keys=True) == before and swm.flush_block() is None
    finally:
        swm.close()


def test_run_sh_defines_the_fair_arms_like_r2b_and_r2bs_but_for_the_notes_mode(run_mod):
    import re
    from slb3_helpers import TRACK
    sh = (TRACK / "experiments" / "swm3" / "full" / "run.sh").read_text()
    kinds = re.search(r"KINDS='(.*)'", sh).group(1)
    b = re.search(r'^B="(.*)"$', sh, re.M).group(1).replace("$KINDS", kinds)
    spec = {m.group(1): m.group(2).replace("$B", b) for m in re.finditer(r'^\s+(\w+)\) echo "(.*)" ;;', sh, re.M)}
    ns = argparse.Namespace(thinking=False, max_turns=0, no_skills=False, learner_max_tokens=32000)
    cfg = {k: run_mod.arm_config(run_mod.parse_arm(spec[k]), ns, learning=True) for k in ("R1B", "R1BS", "R2B", "R2BS")}
    from swm2.control import presets
    for fair, ours, extra in (("R1B", "R2B", set()), ("R1BS", "R2BS", {"rules_guard"})):
        (sys_f, cf), (sys_o, co) = cfg[fair], cfg[ours]
        d = presets.diff(co, cf)
        assert set(d) == {"l2_block_mode"} | extra and d["l2_block_mode"] == "notes"
        assert sys_f == sys_o
    c = cfg["R1B"][1]
    assert (c.l2_block, c.l2_block_max_turns, c.l2_block_tokens, c.l2_max_tokens) == (12, 8, 900, 32000)
    assert cfg["R1B"][0]["skills"] is None and cfg["R1BS"][0]["skills"] == "auto" and cfg["R1BS"][1].rules_guard is False


# ------------------------------------------------------------------------------------------------ F3
def test_rows_and_summary_report_executor_tool_calls_and_environment_actions(fix_run):
    rows = [r for r in _jsonl(fix_run["out"] / "rows_shard0.jsonl") if r["status"] == "ok"]
    rows += _jsonl(fix_run["out"] / "serving_B_r1.jsonl")
    assert len(rows) >= 20
    for r in rows:
        assert r["env_actions"] == r["actions"] == r["own_actions"] + r["skill_actions"] + r["probe_actions"]
        assert r["exec_tool_calls"] >= r["own_actions"] and r["exec_tool_calls"] >= r["recall_calls"] + r["skill_calls"]
        assert 0 < r["env_steps"] <= r["env_actions"]            # counted AT the environment; refusals are not steps
    summ = json.loads((fix_run["out"] / "summary.json").read_text())
    for arm in ("B", "N"):
        assert all(summ["per_arm"][arm][k] is not None for k in ("exec_tool_calls", "env_actions", "env_steps"))
    pair = summ["paired_diff_use_task_cluster_ci95"]
    assert {"B-N:exec_tool_calls", "B-N:env_actions", "B-N:env_steps"} <= set(pair)


def test_full_analysis_reports_tool_calls_and_environment_actions_also_for_older_rows(fix_run, tmp_path, capsys):
    import importlib.util
    from slb3_helpers import TRACK
    spec = importlib.util.spec_from_file_location("full_analyze", TRACK / "experiments" / "swm3" / "full" / "analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.tool_calls({"exec_tool_calls": 3, "own_actions": 9}) == 3.0
    assert mod.tool_calls({"own_actions": 2, "skill_calls": 2, "recall_calls": 1}) == 5.0   # a row from before F3
    assert mod.env_actions({"actions": 12}) == 12.0 and mod.env_actions({"env_actions": 7, "actions": 12}) == 7.0
    assert ("R2B", "R1B") in mod.PAIRS and ("R2BS", "R1BS") in mod.PAIRS and ("R2BS", "R1B") in mod.PAIRS
    import sys
    argv, sys.argv = sys.argv, ["analyze.py", f"s1={fix_run['out']}", "--out", str(tmp_path / "a.json"),
                                "--resamples", "200"]
    try:
        assert mod.main() == 0
    finally:
        sys.argv = argv
    capsys.readouterr()
    rep = json.loads((tmp_path / "a.json").read_text())
    cell = rep["per_arm"]["B"]["s1"]["overall"]
    assert cell["exec_tool_calls"] is not None and cell["env_actions"] is not None and cell["env_steps"] is not None


# ------------------------------------------------------------------------------------------------ F7
SENTINEL = 0.4242


def _files_with(root: Path, needle: str) -> list[str]:
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink() and needle.encode() in p.read_bytes():
            out.append(p.relative_to(root).as_posix())
    return out


@pytest.mark.parametrize("learn", [False, True])
def test_frozen_run_gives_the_score_to_no_component(fix_run, run_mod, dev, tmp_path, monkeypatch, learn):
    """The grader's answer is replaced by a score no component could produce itself. After a frozen run it is in
    the returned record and the episode's own trace file (which nothing reads) and NOWHERE else under the system
    root; after the same run with learning on it is in the stores -- so the search would find a leak."""
    from swm2.envs.protocol import Feedback
    root = tmp_path / "copy"
    shutil.copytree(fix_run["work"] / "snaps" / "B_r1" / "w1", root, symlinks=True)
    a = argparse.Namespace(scenario="banking_l1", thinking=False, max_turns=0, no_skills=True, fake=True,
                           learner_max_tokens=0)
    arm = run_mod.parse_arm(ARMS[1])
    monkeypatch.setattr(type(dev), "evaluate", lambda self, ref, env, episode=None: Feedback(False, SENTINEL, "S 42.42"))
    swm = run_mod.open_system(root, arm, a, dev, run_mod.fake_llms(arm, learn), learning=learn, run_id="p3x_slb_t")
    seen = []
    orig = type(swm.inner_wm).feedback
    monkeypatch.setattr(type(swm.inner_wm), "feedback", lambda self, *x, **k: (seen.append(x), orig(self, *x, **k))[1])
    try:
        env, task = dev.make("w1t001")
        rec = swm.run_task(env, task, dev=dev, ref="w1t001", learn=learn, save=True)
    finally:
        swm.close()
    assert rec["feedback"]["score"] == SENTINEL                    # the caller (the runner's row) has the score
    hits = [f for f in _files_with(root, "0.4242") + _files_with(root, "42.42") if not f.startswith("episodes/")]
    tr = json.loads(Path(rec["trace_path"]).read_text())
    assert tr["learn"] is learn and tr["feedback"]["score"] == SENTINEL
    if learn:
        assert hits and seen, "the search must be able to find the score where a learning run stores it"
    else:
        assert hits == [] and seen == [], f"the score of a frozen run reached: {sorted(set(hits))[:8]}"
        assert tr["feedback_events"] == [] and "l2_block" not in tr
