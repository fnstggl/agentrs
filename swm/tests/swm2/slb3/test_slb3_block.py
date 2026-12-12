"""Block-level reasoning learner on ServeLearnBench (banking_l1, fake models): block boundaries, flush of a partial
block at the end of a window, resume after a kill, what the learner is shown, delivery at turn 0."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("servelearnbench")

from slb3_helpers import Recorder

ARM = "B=R2+l2_block=4+procedures=false"


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _args(base: Path, per_window: int = 9, windows: str = "0,1") -> list[str]:
    return ["--scenario", "banking_l1", "--windows", windows, "--serving-per-window", str(per_window),
            "--test-per-window", "2", "--fake", "--arms", ARM, "--no-skills", "--work", str(base / "work"),
            "--out", str(base / "out")]


@pytest.fixture(scope="module")
def block_run(run_mod, tmp_path_factory):
    base = tmp_path_factory.mktemp("slb3block")
    args = _args(base)
    assert run_mod.main(["learn", "--arm", "B"] + args) == 0
    assert run_mod.main(["test"] + args) == 0
    return {"base": base, "args": args}


def test_one_session_per_block_over_exactly_its_episodes_and_a_flush_per_window(block_run):
    out, work = block_run["base"] / "out", block_run["base"] / "work"
    rows = _jsonl(out / "serving_B_r1.jsonl")
    assert len(rows) == 18
    ran = [(r["window"], r["pos"], r["l2_block"]["block"]) for r in rows if r["l2_block"]["block"]]
    assert ran == [(0, 3, 1), (0, 7, 2), (1, 3, 4), (1, 7, 5)]                 # every 4th task of a window's stream
    assert all(r["l2_block"]["stopped"] == "pending" for r in rows if not r["l2_block"]["block"])
    assert all("learner_L2" not in r["usage"] for r in rows)                   # the per-task L2 is replaced
    assert all(("learner_L2B" in r["usage"]) == bool(r["l2_block"]["block"]) for r in rows)
    flush = _jsonl(out / "blocks_flush_B_r1.jsonl")
    assert [(f["window"], f["block"], f["n"], f["flush"]) for f in flush] == [(0, 3, 1, True), (1, 6, 1, True)]
    blocks = sorted((out / "rules_B_r1" / "blocks").glob("b*.json"))
    eps = [json.loads(p.read_text())["episodes"] for p in blocks]
    want = [f"slb:ep{i:04d}" for i in range(1, 19)]
    assert eps == [want[0:4], want[4:8], want[8:9], want[9:13], want[13:17], want[17:18]]
    st0 = json.loads((work / "snaps" / "B_r1" / "w0" / "ckpt" / "state.json").read_text())["l2_block"]
    assert st0["n_blocks"] == 3 and st0["pending"] == [] and st0["episodes"] == want[:9]   # w0's snapshot: flushed
    st1 = json.loads((work / "snaps" / "B_r1" / "w1" / "ckpt" / "state.json").read_text())["l2_block"]
    assert st1["n_blocks"] == 6 and st1["pending"] == [] and st1["episodes"] == want
    assert all(set(r["evidence"]) <= set(want) for r in st1["rules"].values())


def test_the_learner_sees_no_category_task_id_or_reference(block_run, dev):
    out = block_run["base"] / "out"
    mats = [json.loads(p.read_text()) for p in sorted((out / "rules_B_r1" / "blocks").glob("b*.json"))]
    text = "\n".join(m.get("material", "") + "\n" + m.get("instructions", "") for m in mats)
    assert len(text) > 5000 and text.count("SCORE ") == 18
    refs = dev.serving_refs(0)[:9] + dev.serving_refs(1)[:9]
    for ref in refs:
        t = dev._tasks[ref]                                                       # noqa: SLF001 -- evaluator side
        for label in (ref, str(getattr(t, "task_id", "") or ""), str(getattr(t, "id", "") or "")):
            assert not label or label not in text, "a task reference or upstream task id reached the learner"
        assert str(t.task_id) and str(t.task_id) not in text
    low = text.lower()
    assert "fully_specified" not in low and "fully specified" not in low
    assert not re.search(r"\b(slice|grader|verifier|task_id)\s*[:=]", low)
    # every line about a request is one of: its request text, an action with its observation, its score
    for m in mats:
        for rec_id in m["episodes"]:
            assert f"[{rec_id}] t=" in m["material"]
    # the stored records hold nothing but the request, the steps and the score
    recs = list((block_run["base"] / "work" / "systems" / "B_r1" / "rules" / "records").glob("*.json"))
    assert len(recs) == 18
    assert all(set(json.loads(p.read_text())) == {"id", "t", "instruction", "score", "steps"} for p in recs)


def test_resume_after_a_kill_gives_the_same_blocks_and_rulebook(run_mod, tmp_path, block_run):
    args = _args(tmp_path, windows="0")
    orig_row = run_mod.episode_row
    calls = {"n": 0}

    def boom(rec, env, root):
        calls["n"] += 1
        if calls["n"] == 4:           # the 4th task ran its block session, then the process dies before the save
            raise KeyboardInterrupt
        return orig_row(rec, env, root)
    run_mod.episode_row = boom
    try:
        with pytest.raises(KeyboardInterrupt):
            run_mod.main(["learn", "--arm", "B"] + args)
    finally:
        run_mod.episode_row = orig_row
    ck = json.loads((tmp_path / "work" / "systems" / "B_r1" / "ckpt" / "state.json").read_text())["l2_block"]
    assert ck["n_blocks"] == 0 and len(ck["pending"]) == 3                       # the checkpoint: before the block
    assert run_mod.main(["learn", "--arm", "B"] + args) == 0
    rows = _jsonl(tmp_path / "out" / "serving_B_r1.jsonl")
    assert [r["pos"] for r in rows] == list(range(9))
    assert [(r["pos"], r["l2_block"]["block"]) for r in rows if r["l2_block"]["block"]] == [(3, 1), (7, 2)]
    got = json.loads((tmp_path / "work" / "snaps" / "B_r1" / "w0" / "ckpt" / "state.json").read_text())["l2_block"]
    ref = json.loads((block_run["base"] / "work" / "snaps" / "B_r1" / "w0" / "ckpt" / "state.json").read_text())[
        "l2_block"]
    assert got == ref                                                            # same rulebook as the unbroken run
    again = run_mod.main(["learn", "--arm", "B"] + args)                         # a finished stream: nothing re-run
    assert again == 0 and len(_jsonl(tmp_path / "out" / "serving_B_r1.jsonl")) == 9


def test_rulebook_reaches_the_executor_at_turn_zero_within_budget_and_frozen(block_run, run_mod, dev, tmp_path):
    from swm2.knowledge.schema import approx_tokens
    from swm2.learner import block as B
    snap = block_run["base"] / "work" / "snaps" / "B_r1" / "w1"
    root = tmp_path / "copy"
    shutil.copytree(snap, root, symlinks=True)
    st_p = root / "ckpt" / "state.json"
    st = json.loads(st_p.read_text())
    if not st["l2_block"]["rules"]:     # the scripted executor happened to score everything: put one rule in
        st["l2_block"]["rules"] = {"R1": {"id": "R1", "applies_to": "a test situation", "rule": "a test decision",
                                          "not_when": "", "status": "tentative", "evidence": [], "n_full": 0,
                                          "n_zero": 0}}
        st_p.write_text(json.dumps(st))
    a = argparse.Namespace(scenario="banking_l1", thinking=False, max_turns=0, no_skills=True, fake=True)
    arm = run_mod.parse_arm(ARM)
    llms = run_mod.fake_llms(arm, False)
    rec = Recorder(llms["executor_llm"])
    swm = run_mod.open_system(root, arm, a, dev, {**llms, "executor_llm": rec}, learning=False, run_id="p3x_slb_t")
    try:
        before = json.dumps(swm.state["l2_block"], sort_keys=True)
        env, task = dev.make("w1t000")
        out = swm.run_task(env, task, dev=dev, ref="w1t000", learn=False, save=False)
        tr = json.loads(Path(out["trace_path"]).read_text())
        text = B.render(swm.state["l2_block"]["rules"], 900)
        assert text and text in rec.seen[0]["system"]                            # in the system prompt of turn 0
        assert rec.seen[0]["system"].index(B.HEADER) < len(rec.seen[0]["system"])
        assert tr["rules"]["tokens"] == approx_tokens(text) <= 900 and tr["rules"]["rules"] >= 1
        assert "l2_block" not in tr and "l2" not in tr                           # frozen: no learner session
        assert not [n for n in tr["notes"] if n["plugin"] == "procedures"]       # procedures off in this arm
        assert json.dumps(swm.state["l2_block"], sort_keys=True) == before
        assert swm.flush_block() is None
    finally:
        swm.close()


def test_learner_flags_enter_the_plan_only_when_given(run_mod, tmp_path, capsys):
    base = ["--scenario", "banking_l1", "--windows", "0", "--serving-per-window", "2", "--test-per-window", "1",
            "--fake", "--arms", ARM]
    run_mod.main(["plan"] + base)
    plain = capsys.readouterr().out
    run_mod.main(["plan"] + base + ["--learner-thinking", "--learner-max-tokens", "32000"])
    think = capsys.readouterr().out
    sha = lambda s: re.search(r"plan sha256 (\w+)", s).group(1)                  # noqa: E731
    assert sha(plain) != sha(think)
    a = argparse.Namespace(learner_thinking=True, learner_effort="", learner_max_tokens=32000)
    assert run_mod.learner_settings(a) == {"thinking": True, "effort": "high", "max_tokens": 32000}
    assert run_mod.learner_settings(argparse.Namespace()) == {}
    ns = argparse.Namespace(thinking=False, max_turns=0, no_skills=True, learner_max_tokens=32000)
    assert run_mod.arm_config(run_mod.parse_arm(ARM), ns, learning=True)[1].l2_max_tokens == 32000
