"""Reader of the unlabelled stream on made-up rows."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import campaigns as C                                                                        # noqa: E402
import read as RD                                                                            # noqa: E402


def made(gain):
    plan = C.Stream.plan("stream-dev")
    r, W, N, T = np.random.default_rng(0), plan["worlds"], plan["origins"], plan["problems"]
    rows = {}
    for w in range(W):
        base = r.normal(1, .1, (2, N, T - 1, 3))
        rows[f"world.{w}"] = [dict(world=w, stream=s, origin=o, arm=a, operation="xy"[o % 2], words=2, loss=(base[s, o] - gain(a, o) + r.normal(0, .003, (T - 1, 3))).tolist(), kept=[]) for s in range(2) for o in range(N) for a in plan["arms"]]
        rows[f"world.{w}"] += [dict(world=w, stream=s, log=[dict(stage="promote", kept=True)], kin={"new1": ["x", "x", "y"]}) for s in range(2)] + [dict(world=w, seconds=10)]
    return plan, rows


def test_reuse_is_told_from_more_functions_and_from_the_hosts_sorting():
    o = RD.stream(*made(lambda a, o: .05 * (a in ("stream", "grouped", "told") and o > 3)), None)
    assert {k: v["verdict"] for k, v in o["predictions"].items()} == {"reuse without labels": "SUPPORTED", "sorting by prediction is enough": "SUPPORTED", "judging is worth its price": "SUPPORTED"} and o["kin of a word that share its commonest operation"] == .667
    assert RD.stream(*made(lambda a, o: .05 * (a in ("stream", "swap", "grouped", "recent", "pooled"))), None)["predictions"]["reuse without labels"]["verdict"] != "SUPPORTED"
    v = RD.stream(*made(lambda a, o: .05 * (a in ("grouped", "told"))), None)["predictions"]
    assert v["reuse without labels"]["verdict"] == "UNSUPPORTED" and v["sorting by prediction is enough"]["verdict"] == "UNSUPPORTED"


def test_holes_and_doubles_are_refused():
    for change in (lambda R: R.pop(3), lambda R: R.append(R[0])):
        plan, rows = made(lambda a, o: 0)
        change(rows["world.2"])
        with pytest.raises(RD.Refused):
            RD.stream(plan, rows, None)
