"""Curricula change only which laws are practised when."""
import numpy as np

from swm2.discovery import curriculum as C
from swm2.discovery import worlds as W

F = sorted(W.TRAIN_FAMILIES)


def test_shares_are_distributions_and_follow_the_plan():
    for name in C.PLANS:
        p = C.Plan(name, F)
        for i in range(60):
            for f in F:
                p.told([f], [-1.0 if f != "power" else -1.0 - 0.05 * i])
        for d in (0.0, 0.6):
            w = p.shares(d)
            assert abs(w.sum() - 1) < 1e-9 and (w >= 0).all()
    at = lambda name, d: dict(zip(F, C.Plan(name, F).shares(d)))
    assert at("staged", 0.1)["valve"] == 0 and at("staged", 0.5)["valve"] > 0
    assert at("blocked", 0.6)["power"] == 0 and at("rehearsed", 0.6)["power"] > 0 and at("blocked", 0.1)["power"] > 0


def test_progress_prefers_the_law_that_moves_and_drops_none():
    p = C.Plan("progress", F)
    for i in range(80):
        for f in F:
            p.told([f], [-1.0 - (0.05 * i if f == "gyro" else 0.0)])
    w = dict(zip(F, p.shares(0.5)))
    assert max(w, key=w.get) == "gyro" and min(w.values()) > 0.02
    h = C.Plan("hard", F)
    for f in F:
        h.told([f], [-3.0 if f != "valve" else -0.5])
    w = dict(zip(F, h.shares(0.5)))
    assert max(w, key=w.get) == "valve"


def test_training_with_a_plan_practises_only_the_planned_laws():
    from swm2.discovery import neural as N, novel as NV
    G = NV._gen("unit", ("power", "nlperm"), 8, salt="cur")
    p = C.Plan("blocked", ["nlperm", "power"])
    N.train(N.Learner("solve", seed=0), G, 6, batch_size=2, warmup=2, plan=p)
    assert p.seen["power"] > 0 and p.seen["nlperm"] > 0 and p.seen["power"] + p.seen["nlperm"] == 12
    h = []
    N.train(N.Learner("solve", seed=0), G, 4, batch_size=2, warmup=2, plan=C.Plan("uniform", ["nlperm", "power"]), half=lambda m: h.append(1))
    assert h == [1]
