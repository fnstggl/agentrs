"""R3P through the runner (experiments/swm3/slb/run.py) with fake models and a scripted proposer: a learning stream
killed in its second window and resumed ends in the same synth state as the uninterrupted stream. The end-of-window
flush of a finished window is not run again (it re-ran on every resume and made the current programs the anchors:
results/swm3/synth/RESULTS.md L8)."""
from __future__ import annotations

import json
import types

import pytest

pytest.importorskip("servelearnbench")

R3P = ('R3P=R2+l2=false+l3_every=0+procedures=false+experience_pipeline=false+control.kinds=["skill"]'
       '+synth=true+synth_first=1+synth_every=3')
PROGRAM = "def decide(request):\n    return {'tool': 'finish', 'args': {}}\n"


class Proposer:
    """Answers every call with the same program and notes the stream position it was called at."""
    def __init__(self):
        self.calls = 0

    def chat(self, msgs, **kw):
        self.calls += 1
        return types.SimpleNamespace(text=f"```python\n{PROGRAM}```", usage=types.SimpleNamespace(cost_usd=0.001))


def _learn(run_mod, monkeypatch, base, kill_at=None):
    args = ["--scenario", "banking_l1", "--windows", "0,1", "--serving-per-window", "6", "--test-per-window", "1",
            "--fake", "--no-skills", "--arms", R3P, "--work", str(base / "work"), "--out", str(base / "out")]
    prop = Proposer()
    fake = run_mod.fake_llms
    monkeypatch.setattr(run_mod, "fake_llms", lambda arm, learning: {**fake(arm, learning), "synth_llm": prop})
    orig, n = run_mod.episode_row, {"n": 0}

    def boom(rec, env, root):
        n["n"] += 1
        if n["n"] == kill_at:
            raise KeyboardInterrupt("killed")
        return orig(rec, env, root)
    monkeypatch.setattr(run_mod, "episode_row", boom)
    assert run_mod.main(["plan"] + args) == 0
    calls = []
    if kill_at:
        with pytest.raises(KeyboardInterrupt):
            run_mod.main(["learn", "--arm", "R3P"] + args)
        calls.append(prop.calls)
        st = json.loads((base / "work/systems/R3P_r1/ckpt/state.json").read_text())
        assert st["stream"] == {"slb:banking_l1:w0": 6, "slb:banking_l1:w1": kill_at - 7}
        assert st["synth"]["flushed"] == {"slb:banking_l1:w0": 6}
    assert run_mod.main(["learn", "--arm", "R3P"] + args) == 0
    calls.append(prop.calls)
    st = json.loads((base / "work/systems/R3P_r1/ckpt/state.json").read_text())["synth"]
    for r in st["rounds"]:
        r.pop("seconds", None)
    flushes = [json.loads(x) for x in (base / "out/synth_flush_R3P_r1.jsonl").read_text().splitlines()]
    return st, calls, flushes


def test_a_killed_and_resumed_r3p_stream_equals_the_uninterrupted_one(run_mod, monkeypatch, tmp_path):
    ref, calls_ref, fl_ref = _learn(run_mod, monkeypatch, tmp_path / "a")
    assert ref["flushed"] == {"slb:banking_l1:w0": 6, "slb:banking_l1:w1": 12} and len(ref["eps"]) == 12
    assert [f["window"] for f in fl_ref] == [0, 1] and calls_ref[-1] > 0
    for kill_at in (8, 11):                       # killed inside the 2nd / 5th request of window 1, then resumed
        monkeypatch.undo()
        st, calls, fl = _learn(run_mod, monkeypatch, tmp_path / f"k{kill_at}", kill_at=kill_at)
        assert [f["window"] for f in fl] == [0, 1]          # window 0 was flushed once, not again on the resume
        assert calls[-1] == calls_ref[-1]                    # no proposer call the uninterrupted stream did not make
        assert st == ref
