"""``run_slb_v2.py`` through the OFFICIAL ServeLearnBench runner with the $0 scripted executor and learner (banking_l1,
two truncated windows): guards, layout, no tool added to the executor, F measurement output, and a kill inside
``update`` resumed with ``--resume --restore-memory``. Needs ``servelearnbench``."""
from __future__ import annotations

import importlib.util
import json

import pytest

pytest.importorskip("servelearnbench")

from slbfix import TRACK  # noqa: E402

KEYS = ("repo_content", "predictions", "wm_hypotheses", "context", "probe_briefings")
ARGS = ["--scenario", "banking_l1", "--windows", "0,1", "--serving-per-window", "24", "--test-per-window", "2",
        "--workers", "4", "--cap", "0", "--fake-executor", "--fake-learner", "--l3-every-blocks", "2"]


@pytest.fixture(scope="module")
def R():
    spec = importlib.util.spec_from_file_location("run_slb_v2", TRACK / "experiments" / "p2" / "slb" / "run_slb_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("scenario", ["banking_l3", "retail_l2", "retail_l3", "pitch_banking"])
def test_held_out_scenarios_refused(R, tmp_path, scenario):
    with pytest.raises(SystemExit, match="not a development scenario"):
        R.main(["--scenario", scenario, "--run-id", "p2dev_x", "--cap", "0", "--out-root", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


def test_paid_run_id_must_start_with_p2(R, tmp_path):
    with pytest.raises(SystemExit, match="start with 'p2'"):
        R.main(["--run-id", "slb_v2_x", "--cap", "0", "--out-root", str(tmp_path)])


def _recording_executor(R, monkeypatch):
    seen: list[list[str]] = []

    class Rec(R.FakeExecutor):
        def complete(self, messages, *, tools=None, **kw):
            seen.append(sorted(t["function"]["name"] for t in tools or []))
            return super().complete(messages, tools=tools, **kw)
    monkeypatch.setattr(R, "FakeExecutor", Rec)
    return seen


@pytest.fixture(scope="module")
def full(R, tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    mp = pytest.MonkeyPatch()
    seen = _recording_executor(R, mp)
    try:
        summ = R.main(["--run-id", "fake_full", "--out-root", str(root), *ARGS])
    finally:
        mp.undo()
    return {"summ": summ, "dir": root / "fake_full", "tools": seen}


def _rows(d):
    lines = [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines() if x.strip()]
    return lines[0]["config"], lines[1:]


def _log(d):
    return [json.loads(x) for x in (d / "memory" / "learning_log.jsonl").read_text().splitlines()]


def test_fake_run_layout(full):
    d, summ = full["dir"], full["summ"]
    assert summ["status"] == "ok" and summ["fake"] and summ["total_usd"] == 0
    man = json.loads((d / "manifest.json").read_text())
    assert man["method"] == "swm2" and man["fake"] and man["push_only"] and man["briefing_tokens"] == 1939
    cfg, rows = _rows(d)
    assert cfg["method"] == "swm2" and cfg["push_only"] is True
    serving = [r for r in rows if r["phase"] == "serving"]
    assert len(serving) == 48 and len([r for r in rows if r["phase"] == "test"]) == 4
    assert all("swm2_context_tokens" in r and r["swm2_context_tokens"] <= 1939 for r in rows)
    assert [r["block"] for r in _log(d)] == [1, 2, 3, 4]
    assert summ["blocks"]["n"] == 4 and summ["briefing_tokens_served"]["max"] <= 1939
    assert (d / "memory" / "knowledge.git.bundle").exists() and (d / "summary.json").exists()
    f = json.loads((d / "f_measure.json").read_text())
    assert len(f["boundaries"]) == 1 and f["boundaries"][0]["window"] == 1 and "f_pass" in summ


def test_executor_gets_only_the_official_tools(full):
    """Push-only: the method adds no tool; the executor's tool list is the scenario's own on every turn."""
    sets = {tuple(s) for s in full["tools"]}
    assert len(sets) == 1
    names = next(iter(sets))
    assert "finish" in names and not any(n == "wm" or n.startswith(("wm_", "kn_")) for n in names)


def test_kill_inside_update_then_resume_with_restore(R, tmp_path, full, monkeypatch):
    from swm2.slb.method import SWMv2Method
    orig = SWMv2Method._learn_block

    def killed_at_block_3(self, eps):
        if self.n_blocks == 2:
            def boom(note=""):
                raise KeyboardInterrupt("killed")
            self.swm.save = boom
        return orig(self, eps)
    monkeypatch.setattr(SWMv2Method, "_learn_block", killed_at_block_3)
    args = ["--run-id", "fake_kill", "--out-root", str(tmp_path), *ARGS]
    with pytest.raises(KeyboardInterrupt):
        R.main(args)
    d = tmp_path / "fake_kill"
    assert [r["block"] for r in _log(d)] == [1, 2]
    monkeypatch.setattr(SWMv2Method, "_learn_block", orig)
    summ = R.main([*args, "--resume", "--restore-memory"])
    assert summ["status"] == "ok"
    recs, ref = _log(d), _log(full["dir"])
    assert [r["block"] for r in recs] == [1, 2, 3, 4]
    for k in KEYS:
        assert recs[-1]["digests"][k] == ref[-1]["digests"][k], k
    man = json.loads((d / "manifest.json").read_text())
    assert "resumed_from" in man
    _, rows = _rows(d)
    assert len([r for r in rows if r["phase"] == "serving"]) == 48


def test_resume_without_restore_relearns_from_scratch(R, tmp_path):
    args = ["--run-id", "fake_relearn", "--out-root", str(tmp_path), *ARGS[:3], "0", *ARGS[4:]]
    R.main(args)
    R.main([*args, "--resume"])
    d = tmp_path / "fake_relearn"
    assert [r["block"] for r in _log(d)] == [1, 2]  # re-learned in a fresh memory
    assert len(list(tmp_path.glob("fake_relearn/memory.prev_*"))) == 1


def test_paid_run_refused_without_the_track_ledger(R, tmp_path, monkeypatch):
    """A frozen snapshot must book its spend in the track's cost ledger, not next to the snapshot."""
    monkeypatch.setattr(R, "DEFAULT_LEDGER", tmp_path / "snapshot" / "results" / "cost_ledger.jsonl")
    with pytest.raises(SystemExit, match="cost ledger"):
        R.main(["--run-id", "p2dev_x", "--cap", "0", "--out-root", str(tmp_path)])
    assert R.LEDGER == TRACK / "results" / "cost_ledger.jsonl" or R.LEDGER.name == "cost_ledger.jsonl"
