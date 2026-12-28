"""Reader of the precision campaign on made-up rows."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import campaigns as C                                                                        # noqa: E402
import read as RD                                                                            # noqa: E402


def made(gain):
    plan = C.Precision.plan("precision-dev")
    r, rows = np.random.default_rng(0), {}
    for job in plan["jobs"]:
        o, s = job.split(".")
        rows[job] = []
        for b in range(plan["recipients"]):
            for t in plan["problems"]:
                base = r.normal(1, .1)
                for g in plan["graphs"]:
                    for a, n in [(a, n) for a in plan["arms"] for n in plan["origins"]] + [(a, 0) for a in plan["once"]]:
                        x = base - gain(a, n) + (0 if "unchanged" in a else r.normal(0, .01))
                        rows[job].append({"operation": o, "seed": int(s), "history": -1, "recipient": b, "problem": t, "graph": g, "arm": a, "slots": 1, "8": x + .2, "new": x, "replay": x + .1, "restart": x} | ({"origins": n} if n else {}))
        rows[job] += [dict(search=True, arm=a, origins=n, seconds=5.0) for a in plan["arms"] for n in plan["origins"]] + [dict(run="precision-dev", seconds=60)]
    return plan, rows


def test_growth_and_rival_are_told():
    up = {1: 0, 2: .02, 4: .04, 8: .06, 16: .08}
    v = RD.precision(*made(lambda a, n: up[n] if a in ("again", "loosened") else 0), None)["predictions"]
    assert {x["verdict"] for x in v.values()} == {"SUPPORTED"}
    v = RD.precision(*made(lambda a, n: up[n] if a in ("again", "loosened", "network") else 0), None)["predictions"]
    assert v["better than ordinary training"]["verdict"] != "SUPPORTED" and v["experience makes the operation better"]["verdict"] == "SUPPORTED"
    assert RD.precision(*made(lambda a, n: 0), None)["predictions"]["experience makes the operation better"]["verdict"] == "UNSUPPORTED"


def test_holes_are_refused():
    plan, rows = made(lambda a, n: 0)
    rows["wave.1"].pop(7)
    with pytest.raises(RD.Refused):
        RD.precision(plan, rows, None)
