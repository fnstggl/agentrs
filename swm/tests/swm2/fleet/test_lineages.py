"""The gate in front of the lineages: nothing is judged before roster and reservation are in order (R000010/F29). The experiment itself is replaced by one that counts judging."""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import lineages as L  # noqa: E402
from swm2.fleet import banks as BK, records as RD  # noqa: E402

A, N = L.ARMS, L.LIN


class Fake:
    judged, stop = 0, 99

    def __init__(self, first, swap=False):
        g = torch.Generator().manual_seed(first)
        self.t0, self.first, self.I0 = 0.0, first, torch.randn(N, 5, generator=g)
        self.imp = type("I", (), {"r": torch.randn(N * 4, 5, generator=g) + (1.0 if swap else 0.0)})()
        self.bank = type("B", (), {"plan": {l: np.arange(l * 10, l * 10 + 6) for l in range(48)}})()
        self.about = {"lineages": list(range(first, first + N)), "pool": ["bank_lineage", "d"], "M": 16}

    def zero(self):
        Fake.judged += 1
        return {"R0": {}, "I0": {"who": L.prints(self.I0)}}

    def generation(self, g, S):
        if g >= Fake.stop:
            raise KeyboardInterrupt
        Fake.judged += 1
        D, h = S["cur"].repeat_interleave(len(A), 0) + g + torch.arange(N * len(A))[:, None], torch.ones(N * len(A), 3) * g
        at = lambda a: torch.arange(N) * len(A) + A.index(a)
        return {"who": L.prints(D), "memory_out": L.prints(h)}, {"cur": D[at("live")], "line0": D[at("line0")], "lineS": D[at("lineS")], "mem": h[at("live")]}, D


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "ROSTER", str(tmp_path / "manifests" / "lineages.json"))
    monkeypatch.setattr(L, "TAKEN", str(tmp_path / "manifests" / "taken"))
    monkeypatch.setattr(RD, "RUNS", str(tmp_path / "a"))
    monkeypatch.setattr(L, "Experiment", Fake)
    Fake.judged, Fake.stop = 0, 99
    os.makedirs(tmp_path / "manifests")

    def roster():
        out = {"manifest": {"pool": ["bank_lineage", "d"], "M": 16, "generations": 3}, "lineages": {}}
        for first in range(0, 48, N):
            X = Fake(first)
            r0, i0 = np.reshape(L.prints(X.imp.r), (N, 4)).tolist(), L.prints(X.I0)
            out["lineages"].update({str(first + l): {"I0": i0[l], "R0": r0[l], "problems": BK.same(X.bank.plan[first + l])} for l in range(N)})
        json.dump(out, open(L.ROSTER, "w"))
    return type("Lab", (), {"roster": staticmethod(roster), "path": tmp_path, "patch": monkeypatch})


def refused(*a):
    with pytest.raises(SystemExit) as e:
        L.main(*a)
    return str(e.value)


def test_nothing_is_judged_without_a_roster_or_with_other_recipients(lab):
    assert "roster" in refused("a", 3, 0) and Fake.judged == 0
    lab.roster()
    assert "lineage 8" in refused("a", 3, 8, True) and Fake.judged == 0
    assert "settings" in refused("a", 2, 0) and Fake.judged == 0
    assert not os.path.exists(L.TAKEN)


def test_a_lineage_is_taken_once_whatever_the_name_and_the_folder(lab):
    lab.roster()
    L.main("a", 3, 0)
    n = Fake.judged
    assert n == 4 and len(os.listdir(L.TAKEN)) == N
    assert "finished" in refused("a", 3, 0)
    assert "taken" in refused("b", 3, 0)
    lab.patch.setattr(RD, "RUNS", str(lab.path / "empty"))
    assert "taken" in refused("a", 3, 0) and "taken" in refused("c", 3, 0) and Fake.judged == n
    L.main("d", 3, 8)
    assert Fake.judged == 2 * n


def test_an_interrupted_run_goes_on_and_only_from_its_own_weights(lab):
    lab.roster()
    L.main("whole", 3, 8)
    Fake.judged, Fake.stop = 0, 2
    with pytest.raises(KeyboardInterrupt):
        L.main("a", 3, 0)
    assert Fake.judged == 2                                                                  # the start and generation 1
    p = f"{RD.RUNS}/lineages_a_1.pt"
    good = torch.load(p, weights_only=False)
    torch.save({"S": {**good["S"], "cur": good["S"]["cur"] + 1}}, p)
    assert "not those of the record" in refused("a", 3, 0) and Fake.judged == 2
    torch.save(good, p)
    x = json.load(open(f"{RD.RUNS}/lineages_a.json"))
    json.dump(dict(x, token="another"), open(f"{RD.RUNS}/lineages_a.json", "w"))
    Fake.stop = 99
    assert "not held" in refused("a", 3, 0) and Fake.judged == 2
    json.dump(x, open(f"{RD.RUNS}/lineages_a.json", "w"))
    L.main("a", 3, 0)
    y = json.load(open(f"{RD.RUNS}/lineages_a.json"))
    assert Fake.judged == 4 and y["complete"] and y["gens"][0] == x["gens"][0] and y["token"] == x["token"]
