"""Reader of the exchange of bodies on made-up rows."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import campaigns as C                                                                        # noqa: E402
import read as RD                                                                            # noqa: E402


def made(gain):
    plan = C.Bodies.plan("bodies-dev")
    r, rows = np.random.default_rng(0), {}
    for job in plan["jobs"]:
        o, s = job.split(".")
        rows[job] = []
        for b in range(plan["recipients"]):
            for t in plan["problems"]:
                base = r.normal(1, .1)
                for g in plan["graphs"]:
                    for a in plan["arms"] + plan["once"]:
                        for h in range(plan["histories"]) if a in plan["arms"] else [-1]:
                            e = 0 if "unchanged" in a else r.normal(0, .02)
                            rows[job].append({"operation": o, "seed": int(s), "history": h, "recipient": b, "problem": t, "graph": g, "arm": a, "slots": 1, "8": base + .2, "new": base - gain.get(a, 0) + e, "replay": base + .15, "restart": base})
        rows[job] += [dict(search=True, arm=a, seconds=5.0, nats=3.0) for a in plan["arms"]] + [dict(run="bodies-dev", seconds=60)]
    return plan, rows


def test_a_better_body_is_told_from_a_prior():
    v = RD.bodies(*made({"learned": .04, "blind": .01, "wrong operation": -.1, "true": .1, "random, again": .05, "learned, again": .08}), None)
    assert all(p["verdict"] == "SUPPORTED" for p in v["predictions"].values()) and v["true pairs"]["use of new rows, learned minus"]["random"][1] > 0
    v = RD.bodies(*made({"learned": .04, "blind": .04}), None)["predictions"]["learned proposals serve the next problem"]
    assert v["verdict"] == "UNSUPPORTED"


def test_two_names_for_one_body_and_holes():
    plan, rows = made({})
    next(r for r in rows["wave.2"] if r.get("arm") == "unchanged, other name")["new"] += .001
    with pytest.raises(RD.Refused):
        RD.bodies(plan, rows, None)
    plan, rows = made({})
    rows["wave.2"].pop(5)
    with pytest.raises(RD.Refused):
        RD.bodies(plan, rows, None)
