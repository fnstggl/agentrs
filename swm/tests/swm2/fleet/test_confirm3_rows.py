import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import confirm3_rows as R  # noqa: E402


def test_published_numbers_give_the_known_answer():
    r = np.random.default_rng(0)
    org = r.integers(0, 5, (64, 480))
    base = r.normal(.9, .1, (64, 480))
    d = {"origin": org.tolist(), "names": list("abcde"), "loss": {"home": {"old": base.tolist(), "new": (base - .02 - r.normal(0, .02, (64, 1))).tolist(), "same": (base + r.normal(0, .001, (64, 1))).tolist()}}, "bound": {"home": {a: [{"seal": f"{a}{i}"} for i in range(8)] for a in ("old", "new", "same")}}}
    p = R.rows(d)
    x = R.again(p, {"better": ("home", "old", "new"), "equal": ("home", "old", "same")})
    assert x["better"]["raw"]["verdict"] == "SUPPORTED" and abs(x["better"]["raw"]["mean"] - .02) < .01 and x["equal"]["raw"]["verdict"] == "UNSUPPORTED"
    assert p["seals"]["home"]["new"][3] == "new3" and sum(p["problems_of_each"]) == 64 * 480 and p["above_start"]["home"]["old"] > .1
    assert x["better"]["capped"]["mean"] != x["better"]["raw"]["mean"]


def test_the_published_look_r4_gives_its_verdicts_again():
    import json
    f = os.path.join(R.OUT, "public", "confirm_r4.json")
    if not os.path.exists(f):
        return
    p = json.load(open(f))
    x = R.again(p, {"home: writing against 12 numbers": ("home", "12 numbers, sees", "writes, sees"), "home: writing against the best fixed rule": ("home", "best fixed rule, 15 numbers", "writes, sees"),
                    "changed: writing against 12 numbers": ("changed", "12 numbers, sees", "writes, sees"), "other: writing against 12 numbers": ("other", "12 numbers, sees", "writes, sees"),
                    "changed: seeing against the sightless one with its best constant factor": ("changed", "one factor, never saw any", "writes, sees")})
    assert list(x) == list(p["verdict"]["claims"])
    for k, v in x.items():
        assert v["raw"]["verdict"] == p["verdict"]["claims"][k]["verdict"] and abs(v["raw"]["mean"] - p["verdict"]["claims"][k]["mean"]) < 2e-5
    assert p["replay"]["the same"] and p["updates"] == 196608000 and p["replay"]["updates"] == 49152000
