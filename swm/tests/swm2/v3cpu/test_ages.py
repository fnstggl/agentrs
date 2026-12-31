import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
import ages as AG                                                                            # noqa: E402


def test_growth_fails_when_learning_ends_after_the_early_discovery():
    """The planted case of R000111/F164: a constant lead from problem four on, different from history to history"""
    r = np.random.default_rng(0)
    base, lead = .6 + .1 * r.normal(size=(16, 3)), r.choice([.03, .04], (16, 1))
    noise = lambda s: s * r.normal(size=(16, 3))
    step = {"plain": base, "four": base - lead, "longer": base - lead, "replay": base - lead + noise(.005), "sixteen": base - lead + noise(.005)}
    J = AG.judged(step)
    assert not J["growth"] and min(v[1] for v in J["S the step: four laws over plain columns"].values()) > .02
    exact = AG.judged(step | {"replay": base - lead, "sixteen": base - lead})
    assert not exact["growth"] and all(q["chance after Holm"] == 1. for q in exact["registered"].values())
    grows = AG.judged(step | {"sixteen": base - lead - .02 + noise(.005)})
    assert grows["growth"]
    half = AG.judged(step | {"replay": base - lead - .02, "sixteen": base - lead - .02 + noise(.005)})      # sixteen better than four, but so is replaying the first four
    assert not half["growth"] and half["registered"]["G1 sixteen laws over the first four, frozen at 16"]["holds"]


def test_arms_share_everything_but_the_past(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    names = ["I.12.1", "I.25.13", "I.14.4", "I.26.2", "I.6.2", "I.12.2"]
    monkeypatch.setattr(AG.OL, "sources", lambda: {n: AG.FM.F[n] for n in names})
    for q, v in (("HISTORIES", 2), ("PAST", 4), ("FEW", 2), ("ASKED", 1), ("AT", (16, 32)), ("PAID", 48), ("ROWS", 64)):
        monkeypatch.setattr(AG, q, v)
    past, new = AG.history("t", 0)
    P = {a: AG.lived("t", 0, a) for a in AG.SCHOOLS}
    assert len(P["sixteen"]) == len(P["replay"]) == 4 and len(P["four"]) == len(P["longer"]) == 2 and not set(past) & set(new)
    assert {q.rsplit(" ", 1)[0] for q in P["replay"]} == set(past[:2]) == {q.rsplit(" ", 1)[0] for q in P["four"]} and set(P["four"]) <= set(P["sixteen"]) & set(P["replay"])
    q = past[0]
    assert all(np.array_equal(P["four"][f"{q} 0"][0], P[a][f"{q} 0"][0]) for a in P) and not np.array_equal(P["replay"][f"{q} 0"][0], P["replay"][f"{q} 1"][0])
    assert all(len(v[0]) == len(v[1]) == 48 for a in P.values() for v in a.values())
    seen, d = [], str(tmp_path)
    monkeypatch.setattr(AG.DI, "learned", lambda P, rounds, seed: (seen.append((len(P), rounds)), (AG.CH.person(), {n: ([], 0.) for n in P}))[1])
    monkeypatch.setattr(AG.BK, "ordinary", lambda U, y, k, n, A: np.full((6, len(A), k), 1 / k))
    plain = AG.OL.spoken
    heard = []
    monkeypatch.setattr(AG.OL, "spoken", lambda G, U, y, k, m, s: (heard.append((m, s, U.tobytes(), y[:m].tobytes())), plain(G, U, y, k, m, s))[1])
    AG.school("t", d), AG.common("t", d, 0, 1), AG.ask("t", d, 0, 1)
    assert sorted(seen) == sorted(2 * [(2, 4), (2, 8), (4, 4), (4, 4)])                      # equal work: twice the rounds on half the problems
    assert len(set(heard)) == 2 * 2 and len(heard) == 2 * 2 * 5                              # five arms, the same rows, labels and draws
    monkeypatch.setattr(AG.RV, "interval", lambda v: (float(np.mean(v)), float(np.min(v)), float(np.max(v))))
    J = AG.read(d, "t")
    assert J["loss"]["four"] == J["loss"]["sixteen"] and not J["growth"]
