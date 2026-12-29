"""The reader of the composition test: what is made to hold holds, what is broken is not called good"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import compound as CO                                                                        # noqa: E402

ENDS = ("here", *map(str, CO.AT))
TRUE = {"raw": .8, "true quantities": .2, "true inner ones": .5, "raw, strong": .7, "scratch, pairs": .75, "scratch, triples": .7, "after 4": .6, "after 16": .5, "replay": .58, "foreign": .76, "true": .4, "library": .68, "scratch, five deep problems": .55}


def written(folder, loss, seed=0):
    r = np.random.default_rng(seed)
    for h in range(24):
        for c in (0, 1):
            have = [q for q in loss if (q != "library" or c == h % 2) and (q != "scratch, five deep problems" or c == h % 2 and h % 4 < 2)]
            base = r.normal(0, .1)
            R = dict(history=h, number=c, loss={q: {m: loss[q] + base + r.normal(0, .02) for m in ENDS} for q in have}, seconds={"after 16": 1.}, kept={q: loss[q] + r.normal(0, .02) for q in have if q not in ("raw", "raw, strong")},
                     right={q: dict(found=1, chosen=1, fresh=[1, 1, 1]) for q in ("after 16", "scratch, triples")})
            json.dump(R, open(folder / f"c.{h}.{c}.json", "w"))
    return CO.read(str(folder))


def test_reader(tmp_path):
    good = written(tmp_path, TRUE)
    assert all(good["verdicts"].values()) and good["histories"] == 24 and good["compositions"] == 48
    assert abs(good["contrasts"]["after 16 over scratch, triples"]["1024"][0] - .2) < .02 and good["memory chosen over scratch"]["after 16"] > .95 and good["memory chosen over scratch"]["foreign"] < .1
    no = written(tmp_path, {**TRUE, "after 16": .585, "foreign": .585})["verdicts"]            # words of another life do as well, new problems no better than old ones
    assert [v for q, v in no.items() if q[0] in "12"] == [False, False]
    no = written(tmp_path, {**TRUE, "after 16": .72, "library": .5})["verdicts"]
    assert not any(v for q, v in no.items() if q[0] in "12456")


def test_places():
    P = [(0, 1, 2), (3, 4, 5)]
    assert CO.right([(("f", 1, 0), 2), (("f", 3, 4), 5)], P) == 2 and CO.right([(("f", 0, 2), 1), (3, 4)], P) == 0 and CO.right([(2, 0, 1), (4, 3, 5)], P) == 2
