"""Reader of the cultures campaign on made-up rows."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import read as RD                                                                            # noqa: E402

from swm2.v3cpu import cultures as CU                                                        # noqa: E402


def made(gain, words=lambda a, o, c: 2, W=3):
    r, C, N, T = np.random.default_rng(0), 2, 8, 9
    plan = {"worlds": W, "operations": ["length", "wave"], "origins": N, "problems": T, "arms": list(CU.ARMS), "cuts": [8, 16, 32]}
    rows = {}
    for w in range(W):
        base = r.normal(1, .1, (C, N, T - 1, 3))
        rows[f"world.{w}"] = [dict(world=w, culture=c, origin=o, arm=a, loss=(base[c, o] - gain(a, o) + r.normal(0, .002, (T - 1, 3))).tolist(), kept=["('new1', 1, 2)"] if a == "carried" else ["3"], words=words(a, o, c)) for c in range(C) for o in range(N) for a in CU.ARMS]
        rows[f"world.{w}"] += [dict(world=w, culture=c, log=[dict(stage="propose", kept=True, worth=9.0, origins=3)]) for c in range(C)] + [dict(world=w, seconds=10)]
    return plan, rows


def test_carried_knowledge_is_told_from_more_functions():
    o = RD.cultures(*made(lambda a, o: .05 * (a in ("carried", "bank", "told") and o > 2)), None)
    late = o["origins 5 to 8"]
    assert late["carried over within, problems 5 to 9, 32 rows"][1] > .03 and late["carried over others, problems 5 to 9, 32 rows"][1] > .03 and abs(late["bank over carried, problems 5 to 9, 32 rows"][0]) < .005
    assert o["growth of carried over within, 32 rows, problems 5 to 9"][1] > .03 and o["share of origins whose kept quantities use it, by origin"]["carried"] == [1] * 8 and o["what became of the proposals"]["propose"] == {"made": 6, "kept": 6}
    o = RD.cultures(*made(lambda a, o: .05 * (a in ("carried", "bank", "others"))), None)
    assert abs(o["origins 5 to 8"]["carried over others, problems 5 to 9, 32 rows"][0]) < .005


def test_holes_are_refused():
    plan, rows = made(lambda a, o: 0)
    rows["world.1"].pop(3)
    with pytest.raises(RD.Refused):
        RD.cultures(plan, rows, None)


def test_verdicts_and_the_fair_control():
    help = lambda a, o: .05 * (a in ("carried", "bank", "told") and o > 2) + .02 * (a not in ("given",))
    o = RD.cultures(*made(help, W=8), None)
    assert {k: v["verdict"] for k, v in o["predictions"].items()} == {k: "SUPPORTED" for k in o["predictions"]} and o["carried over others where both have a word"]["origins"] == 64
    o = RD.cultures(*made(help, lambda a, o, c: 1 if a == "others" else 2, W=8), None)          # the control never had a word: nothing is known about whose words they were
    assert o["predictions"]["it is what was invented here"]["verdict"] == "INCONCLUSIVE" and o["carried over others where both have a word"]["origins"] == 0
    o = RD.cultures(*made(lambda a, o: 0, W=8), None)
    assert o["predictions"]["experience of other origins makes the next one cheaper"]["verdict"] == "UNSUPPORTED"


def test_nested_interval_covers_when_trainings_differ():
    r, hit = np.random.default_rng(0), 0
    world, training = [w for w in range(8) for _ in range(4)], [w % 4 for w in range(8) for _ in range(4)]
    for _ in range(400):
        d = .02 * r.normal(size=4)[training] + .03 * r.normal(size=32)
        q = RD.nested(d, world, training)
        hit += q[1] <= 0 <= q[2]
    assert hit / 400 > .92
