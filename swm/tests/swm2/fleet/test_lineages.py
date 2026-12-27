"""The gate in front of the lineages: nothing is judged before roster and reservation are in order (R000010/F29). The experiment itself is replaced by one that counts judging."""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import lineages as L  # noqa: E402
from swm2.fleet import banks as BK, engine as F, records as RD  # noqa: E402

A, N = L.ARMS, L.LIN


class Fake:
    judged, stop = 0, 99

    def __init__(self, first, swap=False):
        g = torch.Generator().manual_seed(first)
        self.t0, self.first, self.I0 = 0.0, first, torch.randn(N, 5, generator=g)
        self.fam, who = "wide", L.names("bank_lineage", first)
        if swap in ("young", "mature", "edits of R0", "edits", "schedules"):
            who[swap][0] = L.names("bank_trial", 0)[swap][0]
        self.imp = type("I", (), {"r": torch.randn(N * 4, 5, generator=g) + (1.0 if swap is True else 0.0), "who": who})()
        self.bank = type("B", (), {"plan": {l: np.arange(l * 10, l * 10 + 6) + (1 if swap == "problems" else 0) for l in range(48)}})()
        self.about = {"lineages": list(range(first, first + N)), "pool": ["bank_lineage", "d"], "M": 16, "inputs": "changed" if swap == "inputs" else "i", "source": "other" if swap == "source" else "s"}

    def zero(self):
        Fake.judged += 1
        if Fake.stop == 0:
            raise KeyboardInterrupt
        F.MADE[0] += 5
        return {"updates_start": {"made": 5}, "R0": {"who": np.reshape(L.prints(self.imp.r), (N, 4)).tolist(), "problems": [[self.bank.plan[self.first + l].tolist()] * 4 for l in range(N)]}, "I0": {"who": L.prints(self.I0)}}

    def generation(self, g, S):
        if g >= Fake.stop:
            raise KeyboardInterrupt
        Fake.judged += 1
        F.MADE[0] += 7
        D, h = S["cur"].repeat_interleave(len(A), 0) + g + torch.arange(N * len(A))[:, None], torch.ones(N * len(A), 3) * g
        at = lambda a: torch.arange(N) * len(A) + A.index(a)
        return {"who": L.prints(D), "memory_out": L.prints(h), "updates_made": 7}, {"cur": D[at("live")], "line0": D[at("line0")], "lineS": D[at("lineS")], "mem": h[at("live")]}, D


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "ROSTER", str(tmp_path / "manifests" / "lineages.json"))
    monkeypatch.setattr(L, "TAKEN", str(tmp_path / "manifests" / "taken"))
    monkeypatch.setattr(RD, "RUNS", str(tmp_path / "a"))
    monkeypatch.setattr(L, "Experiment", Fake)
    used = [set()]
    monkeypatch.setattr(L, "trial", lambda fam: ({json.dumps(v) for f in (0, 8) for k in L.names("bank_trial", f).values() for v in k}, used[0]))
    Fake.judged, Fake.stop = 0, 99
    os.makedirs(tmp_path / "manifests")

    def roster():
        out = {"manifest": {"pool": ["bank_lineage", "d"], "M": 16, "inputs": "i", "source": "s", "generations": 3}, "lineages": {}}
        for first in range(0, 48, N):
            X = Fake(first)
            r0, i0 = np.reshape(L.prints(X.imp.r), (N, 4)).tolist(), L.prints(X.I0)
            out["lineages"].update({str(first + l): {"I0": i0[l], "R0": r0[l], "problems": BK.same(X.bank.plan[first + l])} for l in range(N)})
        json.dump(out, open(L.ROSTER, "w"))
    return type("Lab", (), {"roster": staticmethod(roster), "path": tmp_path, "patch": monkeypatch, "used": used})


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


def test_an_interrupted_start_keeps_its_lineages_and_every_try_has_a_receipt(lab):
    lab.roster()
    Fake.stop = 0
    with pytest.raises(KeyboardInterrupt):
        L.main("a", 3, 0)
    assert "taken" in refused("b", 3, 0)
    Fake.stop = 99
    L.main("a", 3, 0)
    x, t = json.load(open(f"{RD.RUNS}/lineages_a.json")), [json.load(open(os.path.join(RD.RUNS, f))) for f in os.listdir(RD.RUNS) if f.startswith("attempt_")]
    assert x["complete"] and len(t) == 5 and sorted((r["generation"], r["finished"], r["updates_made"]) for r in t) == [(0, False, 0), (0, True, 5), (1, True, 7), (2, True, 7), (3, True, 7)]
    assert sorted(r["attempt"] for r in t if r["finished"]) == sorted(x["attempts"])


def test_a_replay_reaches_no_judge_unless_everything_it_starts_from_is_the_record(lab):
    """R000011/F32: a generation that was never recorded, another parent, recipients, problems, source or roster."""
    lab.roster()
    swap = [False]
    lab.patch.setattr(L, "rebuilt", lambda x: Fake(x["lineages"][0], swap[0]))
    Fake.stop = 2
    with pytest.raises(KeyboardInterrupt):
        L.main("a", 3, 0)                                                                    # only the start and generation 1 are recorded; the parent of generation 2 is there
    Fake.stop, n = 99, Fake.judged

    def no(why, *g):
        with pytest.raises(SystemExit, match=why):
            L.replay("a", *g)
        assert Fake.judged == n and not [f for f in os.listdir(RD.RUNS) if f.startswith("attempt_replay")]
    no("recorded", 2)
    no("recorded", 0, 1, 2)
    no("recorded", 1, 1)
    no("recorded")
    for what, why in ((True, "recipients"), ("problems", "problems"), ("source", "source"), ("inputs", "inputs"), ("mature", "trial lineages")):
        swap[0] = what
        no(why, 0, 1)
    swap[0] = False
    os.rename(L.ROSTER, L.ROSTER + ".away")
    no("roster", 1)
    os.rename(L.ROSTER + ".away", L.ROSTER)
    L.main("a", 3, 0)
    n = Fake.judged
    p = f"{RD.RUNS}/lineages_a_1.pt"
    good = torch.load(p, weights_only=False)
    torch.save({**good, "S": {**good["S"], "cur": good["S"]["cur"] + 1}}, p)
    no("not those of the record", 1, 2)                                                      # generation 1 alone would do, but nothing starts before all is checked
    torch.save(good, p)
    L.replay("a", 0, 1, 2, 3)
    L.replay("a", 2)
    t = [json.load(open(os.path.join(RD.RUNS, f))) for f in sorted(os.listdir(RD.RUNS)) if f.startswith("attempt_replay")]
    x = json.load(open(f"{RD.RUNS}/lineages_a.json"))
    assert Fake.judged == n + 5 and [r["generation"] for r in t] == [0, 1, 2, 2, 3] and [r["updates_made"] for r in t] == [5, 7, 7, 7, 7]
    assert all(all(r["same"].values()) and r["content"] == L.content({k: v for k, v in x["gens"][r["generation"] - 1].items() if k != "wall_s"}) for r in t if r["generation"])


@pytest.mark.parametrize("what", ["young", "mature", "edits of R0", "edits", "schedules", "fingerprint"])
def test_nothing_of_the_trial_lineages_comes_back_under_the_name_of_the_blind_bank(lab, what):
    """R000012/F35: one origin, stream or schedule of the pilot, or one of its recipients, whatever it is called now."""
    lab.roster()
    if what == "fingerprint":
        lab.used[0] = {L.prints(Fake(0).imp.r)[5]}
    assert "trial lineages" in refused("a", 3, 0, what) and Fake.judged == 0 and not os.path.exists(L.TAKEN)
    lab.used[0] = set()
    L.main("a", 3, 0)
    assert Fake.judged == 4


def test_registered_and_trial_lineages_draw_nothing_in_common():
    """... and lineages of one kind nothing from each other except the schedules of their group. No arm is named, so all arms of a lineage draw the same."""
    flat = lambda where, first, k: [json.dumps(v) for v in L.names(where, first)[k]]
    kinds = ("young", "mature", "edits of R0", "edits")
    mine, theirs, weak = ([v for f in range(0, n, N) for k in (*kinds, "schedules") for v in flat(w, f, k)] for w, n in (("bank_lineage", 48), ("bank_trial", 16), ("bank_weak", 48)))
    assert len(set(mine)) == len(mine) == len(set(weak)) == 48 * (4 + 2 + 4 + 1) + 12 and not set(mine) & set(theirs) and not set(weak) & (set(mine) | set(theirs))
    s = [v for f in range(0, 48, N) for v in flat("bank_lineage", f, "schedules")]
    assert len(set(s)) == 12 and not set(s) & {v for f in (0, 8) for v in flat("bank_trial", f, "schedules")}


def test_practice_inputs_are_measured_and_not_quoted(lab):
    """R000012/F36: a changed value under unchanged metadata, exchanged rows of the researchers one practises on, or other settings of their controllers give another digest, and the
    gate stops on it: at the start, when a run goes on, and in a replay (above)."""
    class P:
        names, digest = ["a", "b"], "quoted"
        t = {"X": torch.arange(6.0).reshape(2, 3), "y": torch.arange(2)}
    c = type("C", (), dict(width=24, nf=11, sight=1, out=12, early=False, base=torch.zeros(12)))()
    d = type("C", (), dict(width=24, nf=11, sight=1, out=12, early=True, base=torch.zeros(12)))()
    rows = torch.arange(8.0).reshape(4, 2)
    good = L.inputs(P, [(c, rows)])
    assert good == L.inputs(P, [(c, rows.clone())])
    assert L.inputs(P, [(c, rows[[1, 0, 2, 3]])])["recipients"] != good["recipients"] != L.inputs(P, [(d, rows)])["recipients"]
    P.t["X"][1, 2] += 1e-3
    assert L.inputs(P, [(c, rows)])["practice"] != good["practice"] and P.digest == "quoted"
    lab.roster()
    assert "settings" in refused("a", 3, 0, "inputs") and Fake.judged == 0
    Fake.stop = 2
    with pytest.raises(KeyboardInterrupt):
        L.main("a", 3, 0)
    n = Fake.judged
    assert "other settings" in refused("a", 3, 0, "inputs") and Fake.judged == n


def test_the_two_registered_experiments_have_their_own_roster_and_reservations(lab):
    lab.roster()
    lab.patch.setattr(L, "Experiment", lambda first: Weak(first))

    class Weak(Fake):
        def __init__(self, first):
            super().__init__(first)
            self.about["pool"] = ["bank_weak", "d"]
            self.imp.who.update(L.names("bank_weak", first))
    assert "no roster" in refused("w", 3, 0) and Fake.judged == 0                            # the other experiment's roster does not count
    ro = json.load(open(L.ROSTER))
    ro["manifest"]["pool"] = ["bank_weak", "d"]
    json.dump(ro, open(L.roster_of("bank_weak"), "w"))
    L.main("w", 3, 0)
    assert "taken" in refused("v", 3, 0) and sorted(os.listdir(L.TAKEN)) == [f"weak_{l}.json" for l in range(N)]
    lab.patch.setattr(L, "Experiment", Fake)
    L.main("a", 3, 0)                                                                        # its lineages are still free
    assert len(os.listdir(L.TAKEN)) == 2 * N
