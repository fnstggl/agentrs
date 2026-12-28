"""The campaign of lives and its reader on a tiny made-up case: complete, refuses holes, sees a memory that helps and one that does not."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import campaigns as C                                                                        # noqa: E402
import read as RD                                                                            # noqa: E402

from swm2.v3cpu import programs as PG                                                         # noqa: E402
from swm2.v3cpu import rivals as RI                                                          # noqa: E402


def made(gain):
    r, B, T = np.random.default_rng(0), 6, 12
    plan = {"units": {"turned": [{"life": b, "source": f"domain {b}", "kind of function": "gate3"} for b in range(B)]}, "seeds": [1, 2], "problems": T, "cuts": [8, 16, 32], "arms": list(C.Lives.ARMS)}
    base, rows = r.normal(1, .1, (B, T, 3)), {}
    for s in (1, 2):
        rows[f"turned.{s}"] = [dict(life=b, seed=s, arm=a, loss=(base[b] - (gain.get(a, 0) * (np.arange(T) > 0))[:, None] + r.normal(0, .002, (T, 3))).tolist(), share=dict(inputs=np.zeros((T, 2)).tolist(), directions=np.zeros((T, 2)).tolist()), seconds=1.0)
                              for a in plan["arms"] for b in range(B)]
    at = list(C.Lives.AT)
    rows["turned.conventional"] = [dict(life=b, arm=f"conventional {a}", at=at, loss=base[b][at, 2].tolist()) for b in range(B) for a in ("alone", "inputs", "directions", "programs", "all")]
    return plan, rows


def test_the_reader_tells_help_from_its_imitation():
    o = RD.lives(*made({"memory": .1}), None)["turned"]
    assert o["contrasts, last problems"]["memory over shuffled, 32 rows"][1] > .05 and o["gain over none"]["memory, first, 32 rows"][1] > .05
    o = RD.lives(*made({a: .1 for a in ("memory", "shuffled", "misleading")}), None)["turned"]
    assert abs(o["contrasts, last problems"]["memory over shuffled, 32 rows"][0]) < .01


def test_the_reader_refuses_holes():
    plan, rows = made({})
    rows["turned.2"].pop()
    with pytest.raises(RD.Refused):
        RD.lives(plan, rows, None)
    plan, rows = made({})
    rows["turned.conventional"].pop()
    with pytest.raises(RD.Refused):
        RD.lives(plan, rows, None)


def test_conventional_memory_finds_the_inputs():
    from swm2.v3cpu import lives as LI
    P, D, _ = LI.life(("test", 5), 1, 9)
    out = RI.life(P, 0, "mech", (0, 8))
    assert out["alone"][0] == out["inputs"][0] == out["directions"][0] and all(np.isfinite(v) for a in out.values() for v in a.values()) and out["inputs"][8] != out["alone"][8]
    r = np.random.default_rng(4)
    e = RI.Engineer(beam=4)
    for _ in range(3):
        X = r.normal(size=(32, 5)) * [1, 100, 1, 1, .01] + [0, 5e3, 0, 0, 1]
        s = X[:, 0] * (X[:, 1] - 5e3)
        e.see(X, (s > 0).astype(int), np.ones(5, bool))
    assert any(PG.uses(p) == {0, 1} for p in e.choose())                                      # the rival can make quantities as well
    w = np.array([.4, .05, .3, .05, .2])
    assert set(RI.top(w, np.ones(5, bool))) == {0, 2, 4}


def test_the_second_origin_comes_when_it_is_said():
    from swm2.v3cpu import lives as LI
    a, D, h = LI.life(("test", 6), 2, 4)
    b, F, g = LI.life(("test", 6), 2, 4, order=(0, 0, 1, 0))
    assert h.all() and g[:, [0, 1, 3]].all() and not g[:, 2].any()
    assert all(np.array_equal(a[t]["X"], b[t]["X"]) for t in (0, 1, 3)) and not np.array_equal(a[2]["X"], b[2]["X"])


def test_the_predictions_of_the_plan_get_verdicts():
    def all_kinds(gain):
        plan, rows = made(gain)
        for r in rows["turned.1"] + rows["turned.2"]:                                         # memories that go on growing
            if gain and r["arm"] in ("memory", "programs", "invented"):
                r["loss"] = [[x - .005 * t for x in l] for t, l in enumerate(r["loss"])]
        kinds = [k for k in C.Lives.KINDS if k != "return"]
        plan["units"] = {k: plan["units"]["turned"] for k in kinds}
        return plan, {f"{k}.{j.split('.')[1]}": v for k in kinds for j, v in rows.items()}
    good = {a: .1 for a in ("memory", "programs", "invented", "told")} | {"inputs": .02, "directions": .05, "sir": .02, "fixed": .02, "untracked": .05}
    o = RD.lives(*all_kinds(good), None)["predictions"]
    v = {k: x["verdict"] for k, x in o.items()}
    assert v["quantities are found"] == v["the record of inputs carries over"] == v["trust is learned"] == "SUPPORTED" and v["operations are invented"] != "SUPPORTED" and v["nothing but more hypotheses"] == "UNSUPPORTED"
    o = RD.lives(*all_kinds({}), None)["predictions"]
    assert o["quantities are found"]["verdict"] == "UNSUPPORTED" and o["the record of inputs carries over"]["verdict"] == "UNSUPPORTED"
