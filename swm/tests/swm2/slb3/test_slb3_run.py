"""R0 / R1 / R2 end to end on a tiny slice of banking_l1 with fake models: learning stream with feedback -> window
snapshots -> frozen test -> analysis; experiences, the structural map, the controller, the skills adapter."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("servelearnbench")

from slb3_helpers import SLICE, TRACK, Recorder

_INSTANCE_ID = re.compile(r"\b[A-Z]{2,5}-\d{2,}\b")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------------ end to end
def test_r0_r1_r2_run_end_to_end(slb_run):
    rc, out, work = slb_run["rc"], slb_run["base"] / "out", slb_run["base"] / "work"
    assert all(v == 0 for v in rc.values()), rc
    assert not (out / "serving_R0_r1.jsonl").exists()                      # R0 has no learning stream
    for arm in ("R1", "R2"):
        rows = _jsonl(out / f"serving_{arm}_r1.jsonl")
        assert [(r["window"], r["pos"]) for r in rows] == [(w, p) for w in (0, 1) for p in range(9)]
        assert all(r["finished"] and r["score"] in (0.0, 1.0) for r in rows)
        assert {r["timestamp"] for r in rows if r["window"] == 1} == set(range(85, 94))
        for w in (0, 1):
            assert (work / "snaps" / f"{arm}_r1" / f"w{w}" / "ckpt" / "state.json").exists()
        st = json.loads((work / "snaps" / f"{arm}_r1" / "w0" / "ckpt" / "state.json").read_text())
        assert st["n_episodes"] == 9                                        # window 0's snapshot: its 9 tasks only
    r1 = _jsonl(out / "serving_R1_r1.jsonl")
    r2 = _jsonl(out / "serving_R2_r1.jsonl")
    assert all("learner_notes" in r["usage"] for r in r1) and all(r["l2"] is None for r in r1)
    assert all(r["l2"] == "final" and "learner_L2" in r["usage"] for r in r2)
    assert (work / "systems" / "R1_r1" / "notes.md").read_text().count("## ep") == 18
    tests = [r for s in (0, 1) for r in _jsonl(out / f"rows_shard{s}.jsonl")]
    assert len(tests) == 12 and all(r["status"] == "ok" and r["finished"] for r in tests)
    assert sorted({(r["arm"], r["window"]) for r in tests}) == [(a, w) for a in ("R0", "R1", "R2") for w in (0, 1)]
    assert all("learner_L2" not in r["usage"] and "learner_notes" not in r["usage"] for r in tests)
    assert all(set(r) >= {"unit", "rep", "window", "ref", "arm", "category", "score"} for r in tests)
    assert not any("instruction" in r or "task_id" in r for r in tests + r1 + r2)   # rows carry no task text


def test_resume_does_nothing_and_a_different_plan_is_refused(slb_run, run_mod):
    out = slb_run["base"] / "out"
    n_s = len(_jsonl(out / "serving_R2_r1.jsonl"))
    n_t = len(_jsonl(out / "rows_shard0.jsonl"))
    assert run_mod.main(["learn", "--arm", "R2"] + slb_run["args"]) == 0
    assert run_mod.main(["test", "--shard", "0", "--nshards", "2"] + slb_run["args"]) == 0
    assert len(_jsonl(out / "serving_R2_r1.jsonl")) == n_s and len(_jsonl(out / "rows_shard0.jsonl")) == n_t
    other = [x if x != "9" else "5" for x in slb_run["args"]]
    with pytest.raises(SystemExit, match="refused"):
        run_mod.main(["test"] + other)
    with pytest.raises(SystemExit, match="p3x_slb_"):
        run_mod.main(["plan", "--run-id", "p3x_dev_x"] + SLICE)


def test_interrupted_learning_resumes_at_the_next_task(run_mod, tmp_path):
    args = ["--scenario", "banking_l1", "--windows", "0", "--serving-per-window", "4", "--test-per-window", "1",
            "--fake", "--arms", "R2", "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out")]
    real = run_mod.take_snapshot
    calls = {"n": 0}
    orig_row = run_mod.episode_row

    def boom(rec, env, root):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return orig_row(rec, env, root)
    run_mod.episode_row = boom
    try:
        with pytest.raises(KeyboardInterrupt):
            run_mod.main(["learn", "--arm", "R2"] + args)
    finally:
        run_mod.episode_row = orig_row
    assert len(_jsonl(tmp_path / "out" / "serving_R2_r1.jsonl")) == 2
    assert not (tmp_path / "work" / "snaps").exists()
    assert run_mod.main(["learn", "--arm", "R2"] + args) == 0
    rows = _jsonl(tmp_path / "out" / "serving_R2_r1.jsonl")
    assert [r["pos"] for r in rows] == [0, 1, 2, 3]                        # the killed task is served once
    st = json.loads((tmp_path / "work" / "snaps" / "R2_r1" / "w0" / "ckpt" / "state.json").read_text())
    assert st["n_episodes"] == 4 and run_mod.take_snapshot is real
    assert run_mod.main(["test"] + args) == 0


def test_test_phase_waits_for_missing_snapshots(run_mod, tmp_path):
    args = ["--scenario", "banking_l1", "--windows", "0", "--serving-per-window", "2", "--test-per-window", "1",
            "--fake", "--arms", "R0", "R2", "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out")]
    assert run_mod.main(["test"] + args) == 4                              # R0 ran, R2 has no snapshot yet
    rows = _jsonl(tmp_path / "out" / "rows_shard0.jsonl")
    assert [r["arm"] for r in rows] == ["R0"]


# ------------------------------------------------------------------------------------------------ frozen test
def test_frozen_test_does_not_modify_the_learned_system(slb_run, run_mod):
    work = slb_run["base"] / "work"
    after = {str(p): run_mod.tree_digest(p) for p in (work / "snaps").glob("*/w[0-9]")}
    assert len(after) == 4 and after == slb_run["snap_digests_before"]
    for p in (work / "snaps").glob("*/w[0-9]"):
        assert json.loads((p.parent / f"{p.name}.json").read_text())["digest"] == after[str(p)]
    assert slb_run["sys_after_test"] == slb_run["sys_before"]              # the live systems were not touched either
    assert not any((work / "tmp").iterdir())                                # per-test copies are removed


def test_a_frozen_episode_learns_nothing(slb_run, run_mod, dev, tmp_path):
    import argparse
    snap = slb_run["base"] / "work" / "snaps" / "R2_r1" / "w1"
    root = tmp_path / "copy"
    shutil.copytree(snap, root, symlinks=True)
    a = argparse.Namespace(scenario="banking_l1", thinking=False, max_turns=0, no_skills=False, fake=True)
    arm = run_mod.parse_arm("R2")
    swm = run_mod.open_system(root, arm, a, dev, run_mod.fake_llms(arm, False), learning=False, run_id="p3x_slb_t")
    try:
        assert swm.l1 is None and swm.l2 is None and swm.learner_llm is None
        ids0, head0 = set(swm.repo.view.ids()), swm.repo.head
        util0 = (root / "control" / "utility.json").read_bytes() if (root / "control" / "utility.json").exists() else b""
        env, task = dev.make("w1t000")
        rec = swm.run_task(env, task, dev=dev, ref="w1t000", learn=False, save=False)
        new = set(swm.repo.view.ids()) - ids0
        kinds = {swm.repo.view.peek(i).kind for i in new}
        assert kinds <= {"episode", "question"}                             # L0 bookkeeping only: nothing learned
        assert rec["experience"]["skip_reason"] == "frozen" and "l2" not in rec and "l3" not in rec
        util1 = (root / "control" / "utility.json").read_bytes() if (root / "control" / "utility.json").exists() else b""
        assert util0 == util1
    finally:
        swm.close()
    assert run_mod.tree_digest(snap) == slb_run["snap_digests_before"][str(snap)]   # the snapshot itself: untouched


# ------------------------------------------------------------------------------------------------ experiences
def _experiences(root: Path) -> list:
    from swm2.experience.serving import is_experience
    from swm2.knowledge import Repository
    repo = Repository.open(root / "knowledge")
    out = [repo.view.peek(i) for i in repo.view.ids()]
    return [e for e in out if is_experience(e) and e.status in ("confirmed", "hypothesis")]


def _ops_and_slots(payload: dict) -> str:
    """Operations and slots only (no task text, no instance value)."""
    def step(s: dict) -> str:
        args = ", ".join(f"{k}={v}" for k, v in (s.get("args") or {}).items())
        return f"[{s.get('role', '-')}] {s['key']}({args})" + (f" x{s['repeat']}" if s.get("repeat", 1) > 1 else "")
    lines = [f"  {n + 1}. {step(s)}" for n, s in enumerate(payload.get("pattern") or [])]
    for pf in payload.get("pitfalls") or []:
        lines.append("  pitfall: " + json.dumps({k: pf.get(k) for k in ("key", "args", "error", "fix_key", "fixed")
                                                 if pf.get(k) is not None}))
    slots = {}
    for k, v in (payload.get("slots") or {}).items():
        src = v.get("from")
        slots[k] = f"{v.get('type')} <- " + (f"step {src.get('step')}.{src.get('field')}" if isinstance(src, dict)
                                             else str(src))
    head = f"{payload['polarity']} experience (support {payload.get('support')}, cause {payload.get('cause', '-')}):"
    return "\n".join([head] + lines + [f"  slots: {json.dumps(slots)}"])


def test_experiences_are_extracted_with_slots_not_instance_values(slb_run, capsys):
    root = slb_run["base"] / "work" / "systems" / "R2_r1"
    exps = _experiences(root)
    pos = [e for e in exps if e.payload["polarity"] == "positive"]
    assert pos, [e.payload["polarity"] for e in exps]
    best = max(pos, key=lambda e: e.payload["support"])
    p = best.payload
    assert p["format"] == "swm3.experience/1" and p["env"] == "slb" and p["scope"] == "slb/banking"
    assert [s["key"] for s in p["pattern"]][-2:] == ["approve_case", "finish"]      # decision, then the terminal call
    assert all(s["role"] == "write" for s in p["pattern"][-2:]) and p["consequences"]["writes"] == 2
    dec = p["pattern"][-2]
    assert re.fullmatch(r"<id_\d+>", dec["args"]["case_id"])                        # the case id is a slot ...
    assert p["slots"][dec["args"]["case_id"].strip("<>")]["from"] == "instruction"  # ... given in the request
    assert p["support"] >= 2 and len({s["ref"] for s in p["sources"]}) == p["support"]
    assert set(p["exploration"]["keys"]) <= {"get_case_details", "get_account_details", "get_merchant_details",
                                             "get_payee_details", "escalate_case", "deny_case"}
    # a failed episode with an errored write that was never corrected: a negative experience, HELD by the
    # pipeline's outcome gate until a full-score contrast exists (nothing of it is served)
    held = [json.loads(x.read_text()) for x in sorted((root / "experience" / "held").rglob("*.json"))]
    assert held and all(h["candidate"]["polarity"] == "negative" for h in held)
    assert all(h["reasons"] for h in held)
    gated = held  # every held candidate carries the pipeline's own reasons (an outcome or evidence gate)
    neg = gated[0]["candidate"]
    bad = [pf for pf in neg["pitfalls"]] or neg["pattern"]
    assert bad and any(k in json.dumps(neg) for k in ("escalate_case", "deny_case"))
    assert "unspecified" not in json.dumps({k: neg.get(k) for k in ("pattern", "pitfalls")})  # agent-made value: a slot
    for payload, brief in [(e.payload, e.brief) for e in exps] + [(h["candidate"], "") for h in held]:
        body = json.dumps({k: payload.get(k) for k in ("pattern", "slots", "goal", "pitfalls", "consulted")})
        assert not _INSTANCE_ID.search(body), body                                    # no instance value anywhere
        assert not _INSTANCE_ID.search(brief)
    rows = _jsonl(slb_run["base"] / "out" / "serving_R2_r1.jsonl")
    # a wrong decision without an error: since extraction version 3 a labelled contrast record of the decision
    # group of the write it took (before: skipped as ``failed_no_errors``, nothing learned)
    assert any("negative:contrast" in str(r["xp"]) for r in rows)
    assert any(str(r["xp"]).startswith("positive:") for r in rows)
    assert any(str(r["xp"]).startswith("negative:") for r in rows)
    with capsys.disabled():
        print("\n--- rendered experiences (operations and slots only) ---")
        print(_ops_and_slots(best.payload))
        print(_ops_and_slots(neg) + f"\n  [held: {', '.join(gated[0]['reasons'])}]")
        print("held reasons seen:", sorted({r for h in held for r in h["reasons"]}))


# ------------------------------------------------------------------------------------------------ structural map
def test_structural_map_from_slb_traces_passes_the_map_check(slb_run):
    root = slb_run["base"] / "work" / "snaps" / "R2_r1" / "w1"
    res = subprocess.run([sys.executable, "-m", "swm2.smap.check", str(root / "smap")], capture_output=True,
                         text=True, env={"PYTHONPATH": str(TRACK / "src"), "PATH": "/usr/bin:/bin"})
    assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-500:]
    rep = json.loads(res.stdout)
    assert rep["ok"] and not rep["missing_kinds"] and all(rep["queries"].values())
    assert rep["evidence"]["episodes_observed"] == 18 and rep["evidence"]["refs_unresolved"] == 0
    m = json.loads((root / "smap" / "map.json").read_text())
    ops = {o.split("/")[-1] if "/" in o else o for o in m["operations"]}
    assert any("get_case_details" in o for o in ops) and any("approve_case" in o for o in ops)


# ------------------------------------------------------------------------------------------------ controller
def _frozen_episode(run_mod, dev, root: Path, ref: str):
    import argparse
    a = argparse.Namespace(scenario="banking_l1", thinking=False, max_turns=0, no_skills=False, fake=True)
    arm = run_mod.parse_arm("R2")
    llms = run_mod.fake_llms(arm, False)
    rec = Recorder(llms["executor_llm"])
    swm = run_mod.open_system(root, arm, a, dev, {"executor_llm": rec}, learning=False, run_id="p3x_slb_t")
    try:
        env, task = dev.make(ref)
        out = swm.run_task(env, task, dev=dev, ref=ref, learn=False, save=False)
        ctl = _jsonl(root / "control" / "utilization.jsonl")
    finally:
        swm.close()
    return rec, out, ctl, env


def test_controller_injects_nothing_on_an_empty_store(run_mod, dev, tmp_path):
    rec, out, ctl, env = _frozen_episode(run_mod, dev, tmp_path / "empty", "w0t000")
    assert rec.seen[0]["system"] == dev.system_prompt                      # the plain agent's prompt, byte for byte
    assert rec.seen[0]["tools"] == dev.tool_names()                        # no recall tool, no skill tool
    dec = [d for d in ctl if d["type"] == "decision"]
    assert dec and all(not d["selected"] and d["tokens_injected"] == 0 for d in dec)
    assert not [d for d in ctl if d["type"] == "outcome"] and env.finished


def test_controller_injects_on_a_later_request_of_the_same_kind(slb_run, run_mod, dev, tmp_path):
    rows = _jsonl(slb_run["base"] / "out" / "serving_R2_r1.jsonl")
    assert rows[0]["ctl_items"] == 0 and rows[0]["context_notes"] == 0     # first request ever: nothing to show
    assert sum(r["ctl_items"] > 0 for r in rows[1:]) >= 8
    assert sum(r["ctl_followed"] > 0 for r in rows) >= 4                   # the scripted executor follows shown plans
    root = tmp_path / "copy"
    shutil.copytree(slb_run["base"] / "work" / "snaps" / "R2_r1" / "w1", root, symlinks=True)
    rec, out, ctl, env = _frozen_episode(run_mod, dev, root, "w1t001")
    extra = rec.seen[0]["system"][len(dev.system_prompt):]
    assert rec.seen[0]["system"].startswith(dev.system_prompt)
    assert "=== Selected from earlier runs for this task ===" in extra and "approve_case" in extra
    assert not _INSTANCE_ID.search(extra)                                  # slots, no values of earlier requests
    last = [d for d in ctl if d["type"] == "decision" and d["episode"] == ctl[-1]["episode"]]
    sel = [it for d in last for it in d["selected"]]
    assert sel and sel[0]["kind"] == "procedure" and 0 < sum(d["tokens_injected"] for d in last) <= 1200
    assert "recall" in rec.seen[0]["tools"]


# ------------------------------------------------------------------------------------------------ analysis
def test_analysis_reports_setting_scores_and_paired_cluster_cis(slb_run):
    s = json.loads((slb_run["base"] / "out" / "summary.json").read_text())
    plan = json.loads((slb_run["base"] / "out" / "plan.json").read_text())
    assert s["plan_sha256"] == plan["sha256"] and len(plan["sha256"]) == 64 and s["non_ok_rows"] == 0
    assert set(s["per_arm"]) == {"R0", "R1", "R2"}
    for arm, d in s["per_arm"].items():
        assert d["n_test"] == 4 and d["n_hidden"] + d["n_fully_specified"] == 4
        assert d["serving"]["n"] == (0 if arm == "R0" else 18)
    pairs = s["paired_diff_points_task_cluster_ci95"]
    assert set(pairs) == {f"{x}:{c}" for x in ("R0-R1", "R0-R2", "R1-R2") for c in ("hidden", "fully_specified", "all")}
    mean, lo, hi, n = pairs["R0-R2:all"]
    assert n == 4 and lo <= mean <= hi
    assert plan["arms"]["R2"]["config"]["controller"] is True and plan["arms"]["R2"]["config"]["l2_variant"] == "swm3"
    assert plan["arms"]["R2"]["config"]["show_budget"] is False and plan["block_size"] == 1
    assert plan["arms"]["R0"]["learns"] is False and plan["upstream"].endswith("57aa919b5ae71d60c38a7ed559262447406f1e8b")


def test_plan_hash_is_stable_and_sensitive(run_mod, dev):
    import argparse

    def mk(**kw):
        d = dict(scenario="banking_l1", windows="0", serving_per_window=3, test_per_window=2, reps=1, model="ds-flash",
                 thinking=False, max_turns=0, no_skills=False, fake=True)
        d.update(kw)
        return argparse.Namespace(**d)
    arms = [run_mod.parse_arm(x) for x in ("R0", "R1", "R2")]
    h = run_mod.build_plan(mk(), dev, arms)["sha256"]
    assert h == run_mod.build_plan(mk(), dev, arms)["sha256"]
    assert h != run_mod.build_plan(mk(reps=2), dev, arms)["sha256"]
    assert h != run_mod.build_plan(mk(thinking=True), dev, arms)["sha256"]
    ov = run_mod.parse_arm('R2n=R2+control.kinds=["constraint","fact"]+notes_tokens=500')
    assert ov == {"name": "R2n", "preset": "R2", "overrides": {"control.kinds": ["constraint", "fact"],
                                                               "notes_tokens": 500}}
    p2 = run_mod.build_plan(mk(), dev, arms[:2] + [ov])
    assert p2["sha256"] != h and p2["arms"]["R2n"]["config"]["control.kinds"] == ["constraint", "fact"]


# ------------------------------------------------------------------------------------------------ cost cap
def test_live_models_are_refused_without_the_ledger_and_the_guard_stops_at_the_cap(run_mod, tmp_path, monkeypatch):
    import argparse
    import swm.llm as L
    a = argparse.Namespace(model="ds-flash", cap=0.05, thinking=False)
    monkeypatch.delenv("SWM_COST_LEDGER", raising=False)
    with pytest.raises(SystemExit, match="SWM_COST_LEDGER"):
        run_mod.live_llms(a, "p3x_slb_x", print)
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"run_id": "p3x_slb_x_R2_r1_learn", "provider": "deepseek", "cost_usd": 0.03})
                      + "\n" + json.dumps({"run_id": "p3x_slb_other", "provider": "deepseek", "cost_usd": 9.0}) + "\n")
    monkeypatch.setattr(L, "_deepseek_is_peak", lambda *x: False)

    class Free:
        n = 0

        def chat(self, messages, **kw):
            self.n += 1
            return "ok"
    free = Free()
    g = run_mod.swm3dev.Guard(free, "p3x_slb_x_R2_r1_learn", 0.05, ledger, lambda m: None)
    assert g.spend() == 0.03 and g.chat([]) == "ok"
    with open(ledger, "a") as f:
        f.write(json.dumps({"run_id": "p3x_slb_x_R2_r1_learn", "provider": "deepseek", "cost_usd": 0.03}) + "\n")
    g._n = 0                                                              # the guard re-reads the ledger every 10 calls
    with pytest.raises(L.BudgetExceeded):
        g.chat([])
    assert free.n == 1


# ------------------------------------------------------------------------------------------------ skills adapter
def test_skill_adapter_writes_readback_and_test_refs(dev):
    from swm2.slb.skillenv import SLBSkillEnv, TestRefRefused
    ad = SLBSkillEnv(dev)
    assert ad.write_tools == ("approve_case", "deny_case", "escalate_case") and "finish" not in ad.tool_names()
    assert ad.is_write("approve_case", {}) and not ad.is_write("get_case_details", {})
    assert ad.has_readback("tool:approve_case") and not ad.has_readback("tool:get_case_details")
    with pytest.raises(TestRefRefused):
        ad.make("w0t000")
    env, task = ad.make("s0001")
    assert dev.current is not env                                          # a validation copy is not the running episode
    case = next(tok.strip(",.") for tok in task.instruction.split() if tok[:4] in ("TXN-", "LIM-", "TRF-"))
    probes = ad.readback_probes("approve_case", {"case_id": case}, "")
    assert len(probes) == 1 and probes[0].action == "get_case_details"
    assert probes[0].run(env.execute)["holds"] is False                    # still pending
    assert env.execute("approve_case", {"case_id": case})[0]
    assert probes[0].run(env.execute)["holds"] is True                     # the agent-visible effect of the decision
    assert ad.audit_snapshot(env) is None and ad.audit_diff(None, None) == {}


def test_skill_ladder_runs_on_served_instances_only(run_mod, tmp_path, monkeypatch):
    from swm2.skills.fakes import ScriptedSkillLearner
    from swm2.slb.fakes import ScriptedSLBExecutor
    monkeypatch.setattr(run_mod, "fake_llms", lambda arm, learning: {
        "executor_llm": ScriptedSLBExecutor(), "learner_llm": ScriptedSkillLearner() if learning else None})
    args = ["--scenario", "banking_l1", "--windows", "0", "--serving-per-window", "12", "--test-per-window", "1",
            "--fake", "--arms", "R2", "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out")]
    assert run_mod.main(["learn", "--arm", "R2"] + args) == 0
    root = tmp_path / "work" / "systems" / "R2_r1"
    audit = _jsonl(root / "skills" / "audit.jsonl")
    assert audit and all(re.fullmatch(r"s\d{4}", x["instance"]) for x in audit)       # served tasks, never test refs
    ck = json.loads((root / "ckpt" / "state.json").read_text())
    assert run_mod.main(["test"] + args) == 0
    row = _jsonl(tmp_path / "out" / "rows_shard0.jsonl")[0]
    assert row["status"] == "ok" and ck["n_episodes"] == 12
