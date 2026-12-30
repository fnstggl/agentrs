"""The unseen-sources test on formulas of volume I and hand-made languages: no learner touches a fresh law here"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
import elsewhere as EL                                                                       # noqa: E402
from swm2.v3cpu import chains as CH                                                          # noqa: E402


def test_drawn_answered_and_judged(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    real = list(EL.ALL)
    monkeypatch.setattr(EL.LA, "fresh", lambda: ["I.12.1", "I.25.13"])
    monkeypatch.setattr(EL.LA, "L", {n: EL.FM.F[n] for n in ("I.12.1", "I.25.13")})
    monkeypatch.setattr(EL, "ALL", [("line", 0), ("person", 0), ("own", 4), ("own", 28), ("alien", 28), ("flat", 28)])
    monkeypatch.setattr(EL, "AT", (16, 32))
    monkeypatch.setattr(EL.GR, "SIZES", (4, 28))
    langs, d = str(tmp_path / "l"), str(tmp_path / "d")
    os.makedirs(langs), os.makedirs(d)
    for k in ("own", "alien"):
        for t in (4, 28):
            for i in range(4):
                torch.save((CH.person() if k == "own" else CH.line(), {}), EL.GR.file(langs, "language", k, t, i))
    pub, prv = EL.draw("t")
    assert pub["new_X"].shape == (4, 512, 14) and sorted(prv["law"].tolist()) == ["I.12.1"] * 2 + ["I.25.13"] * 2 and not {"law", "value", "asked_y", "salt"} & set(pub)
    assert all(len({int(pub["life"][i]) for i in range(4) if prv["law"][i] == n}) == 2 for n in set(prv["law"].tolist()))      # the two problems of a law go to two lives
    EL.grow(pub, langs, d, 0, 1)
    R = torch.load(EL.GR.file(d, "grow", 0), weights_only=False)
    assert np.array_equal(R["own 28", 32], R["own 4", 32]) and np.allclose(R["own 28", 32].sum(1), 1, atol=1e-4)
    late = {q: v.copy() for q, v in pub.items()}                                             # labels nobody has paid for, asked rows of the others
    late["new_y"][0, 32:] = 0
    late["new_X"][1:] = 7.
    EL.grow({q: v[:1] for q, v in late.items()}, langs, str(tmp_path), 0, 1)
    again = torch.load(EL.GR.file(str(tmp_path), "grow", 0), weights_only=False)
    assert all(np.array_equal(R[q], again[q]) if isinstance(R[q], np.ndarray) else R[q] == again[q] for q in R)
    for i in range(4):                                                                       # arms the judge asks for although this small run has none; more labels of a small run are its 32
        r = torch.load(EL.GR.file(d, "grow", i), weights_only=False)
        for w in ("", "one "):
            for q in ("own 4", "own 28", "alien 28", "again 28", "counted 28", "flat 28", "line 0", "person 0"):
                for n in (16, 32, 64, 128):
                    r[w + q, n] = r.get((w + q, n), r[w + ("own 28" if q in ("again 28", "counted 28") else q), 32])
        torch.save(r, EL.GR.file(d, "grow", i))
    monkeypatch.setattr(EL, "AT", (16, 32, 64, 128))
    monkeypatch.setattr(EL, "ALL", [a for a in real if a[1] in (0, 4, 28)])
    J = EL.judge(pub, prv, d)
    assert J["laws"] == 2 and J["over"]["own 28 over own 4"]["32"] == [0, 0, 0] and J["registered"]["B3 28 finds over 4 at 64"]["holds"] is False
    assert J["over"]["own 28 over again 28"]["64"] == [0, 0, 0] and set(J["registered"]) == {q for q in J["registered"] if q[0] == "B"}
    lead = np.array(J["loss"]["line 0"]) - np.array(J["loss"]["own 28"])
    assert abs(J["registered"]["B1 own over line at 64"]["interval"][0] - lead[2]) < 2e-4
