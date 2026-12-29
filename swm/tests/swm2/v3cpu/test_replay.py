"""Repeats come only from the first four and match the operation where they can; the reader takes streams and trainings as units and sees a planted gain"""
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("replay_play", os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu", "replay.py"))
RE = importlib.util.module_from_spec(s)
s.loader.exec_module(RE)


def test_repeats():
    r = np.random.default_rng(0)
    order = ["a", "b", "a", "b"] + ["a", "b"] * 6
    p = RE.repeats(order, r)
    assert len(p) == 12 and set(p) <= {0, 1, 2, 3} and all(order[i] == o for i, o in zip(p, order[4:]))
    assert set(RE.repeats(["a"] * 4 + ["b"] * 12, r)) <= {0, 1, 2, 3}


def test_reader(tmp_path):
    r = np.random.default_rng(1)
    f = tmp_path / "r.jsonl"
    with open(f, "w") as h:
        for w in range(12):
            loss = {}
            for scale in ("first eight", "known"):
                base = 1 + r.normal(0, .01, (12, len(RE.AT)))
                gain = {"raw": 0, "frozen": 0, "four": .02, "replay": .03, "new": np.array([.03, .04, .06, .08, .08])}
                loss[f"{scale}: raw"] = base.tolist()
                for a in ("frozen", "four", "replay", "new"):
                    for tail in (" and raw", ""):
                        loss[f"{scale}: {a}{tail}"] = (base - gain[a] + r.normal(0, .001, base.shape)).tolist()
            h.write(json.dumps(dict(world=w, stream=RE.RP.STREAMS[w % 6], unmatched=0, loss=loss)) + "\n")
    o = RE.read(f)
    v = o["verdicts"]
    assert v["1 new over replay at 32"] and v["2 increase 8 to 32"] and v["3 no loss at 8"] and v["new over replay at 1024"] and not v["replay is level at 128 and 1024"]
    assert abs(o["first eight, words and raw"]["new over replay"]["1024"]["trainings"][0] - .05) < .002
