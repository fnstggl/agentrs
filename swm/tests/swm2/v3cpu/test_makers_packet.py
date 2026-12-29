"""The registered test of makers end to end on a tiny packet: all arms, the privileged ones, the judge"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu"))
import kinds as KP                                                                           # noqa: E402
import makers as MS                                                                          # noqa: E402
from swm2.v3cpu import kinds as KI                                                           # noqa: E402


def test_whole_packet(tmp_path, monkeypatch):
    for m in (KP, MS):
        monkeypatch.setattr(m, "PAST", 80)
    monkeypatch.setattr(KP, "NEW", 3)
    monkeypatch.setattr(MS, "CODES", 256)
    monkeypatch.setattr(MS, "MAKE", dict(steps=8, codes=16, batch=8, check=4))
    monkeypatch.setattr(MS, "LONG", dict(rounds=4, check=2))
    pub, prv, _ = KP.draw("makers test", 2, past=80, new=3)
    ops = KI.draw("makers test", 2)[0]
    few = lambda op, T, seed, count=20000, f=MS.exact: f(op, T, seed, 200)
    for i in range(2):
        out, facts = MS.answer(pub, i, str(tmp_path))
        assert out["maker, own 1024"].shape == (7, 6, 64, 4) and len(facts["seconds"]) == 7
        T = KP.problems(pub, "new", i)
        np.savez(tmp_path / f"kind.{i}.npz", **out, facts=np.array(__import__("json").dumps(facts)))
        np.savez(tmp_path / f"told.{i}.npz", **{"covariance told": MS.forecasts(KP.told_prior(ops[i][0], i), T, i), "exact": few(KI.either(ops[i][0]), T, i)})
        again, _ = MS.answer(pub, i, str(tmp_path))
        assert all(np.array_equal(out[a], again[a]) for a in out)                            # kept learners, keyed chance
    r = MS.judge(pub, prv, str(tmp_path))
    assert len(r["verdicts"]) == 5 and set(r["contrasts"]["maker, own 1024 over exact"]) == {str(m) for m in MS.AT}
    assert r["loss"]["exact"][-1] < r["loss"]["maker, own 64"][-1]                           # who knows the kind wins
    assert 0 < r["likeness to the nearest past operation, median"] <= 1
