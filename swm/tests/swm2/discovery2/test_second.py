"""The judging code of the second confirmation, on made-up tables: right verdicts for a real effect, no effect, a harmful one; nothing decided when something is missing."""
import numpy as np
import pytest

from swm2.discovery2 import second as S
from swm2.discovery2.steady import KS


def made(trust=0.0, exchanged=0.0, median=0.0, doubt=0.0, practice=0.0, kinds=16, n=8, seed=0):
    r = np.random.default_rng(seed)
    f = np.repeat([f"k{i}" for i in range(kinds)], n)
    base = np.repeat(r.normal(-2, 0.8, kinds), n)[:, None] + r.normal(0, 0.3, (len(f), len(KS)))
    e = lambda g: base - g - np.repeat(r.normal(0, 0.03, kinds), n)[:, None] - r.normal(0, 0.05, base.shape)
    X = {}
    for part, d in (("random", 0.0), ("doubt", doubt)):
        X[f"{part}|present"] = e(d) if d else base
        X[f"{part}|median"], X[f"{part}|best belief (knows the truth)"] = e(d + median), e(d + 0.3)
        for s in range(3):
            X[f"{part}|cut.s{s}"], X[f"{part}|exchanged.s{s}"] = e(d + trust), e(d + exchanged)
    X["raw|present"] = e(-practice)
    return X, f


def test_verdicts_follow_the_effects():
    v = lambda **k: S.judge(*made(**k), KS)["verdicts"]
    assert v(trust=0.2, doubt=0.2, practice=0.4) == dict(S1="SUPPORTED", S2="SUPPORTED", S3="SUPPORTED", S4="SUPPORTED", S5="SUPPORTED")
    assert set(v().values()) == {"UNSUPPORTED"} or v()["S1"] != "SUPPORTED"
    assert v(trust=-0.2, doubt=-0.2, practice=-0.2) == dict(S1="UNSUPPORTED", S2="UNSUPPORTED", S3="UNSUPPORTED", S4="UNSUPPORTED", S5="UNSUPPORTED")
    assert v(trust=0.2, exchanged=0.2, median=0.2)["S1"] == "INCONCLUSIVE"                    # the signs did nothing
    assert v(trust=0.2, median=0.2)["S2"] != "SUPPORTED"


def test_no_false_alarms_without_an_effect():
    hits = [k for s in range(40) for k, q in S.judge(*made(seed=s), KS)["verdicts"].items() if q == "SUPPORTED"]
    assert len(hits) <= 10                                                                   # 200 verdicts, 2.5 % expected


def test_a_missing_or_changed_part_decides_nothing(tmp_path, monkeypatch):
    d = {"kinds": ["nowhere"], "first": 1}
    d["seal"] = S.R.digest(d)
    p = str(tmp_path / "d.json")
    S.R.write_json(p, d)
    monkeypatch.setattr(S, "DRAWN", p)
    assert set(S.verdicts()["verdicts"].values()) == {"NOT TESTED"}
    S.R.write_json(p, dict(d, first=2))
    with pytest.raises(AssertionError):
        S.verdicts()
