"""L1 with a graded read phase: same learner, one budget, verified use of its own programs."""
import numpy as np

from swm2.sl.l1soft import GradedL1
from swm2.ws.learner import Config, WakeSleepLearner
from test_learner import make


def learner(cls, spread=0.3):
    L = cls(Config(budget=600, sleep_every=16, seed=0, n_dreams=20, recog_base=True, epochs=5))
    if cls is GradedL1:
        L.spread = spread
    return L


def test_without_experience_it_is_l1():
    t, _ = make("(gravity (flip_lr x) d_up)", 60, uid="a")
    a, b = learner(GradedL1).wake(t, learn=False), learner(WakeSleepLearner).wake(t, learn=False)
    assert (a["corpus"], a["evals"], a["first_evals"]) == (b["corpus"], b["evals"], b["first_evals"])


def test_a_verified_program_is_varied_for_the_next_task_within_the_budget():
    for spread in (0.3, None):
        L = learner(GradedL1, spread)
        t, _ = make("(gravity (map_fg x c3) d_up)", 61, uid="a")
        L.memory.append({"uid": "a", "feats": np.zeros(51), "corpus": "(gravity (map_fg x c3) d_up)", "demo_in": t.demo_in,
                         "demo_out": t.demo_out, "test_in": t.test_in, "solved": True, "ranker_X": [], "ranker_y": [], "found": []})
        q, out = make("(gravity (map_fg x c7) d_left)", 62, uid="b")
        r = L.wake(q, learn=True)
        assert r["corpus"] == "(gravity (map_fg x c7) d_left)" and r["phases"][0]["phase"] == "read" and r["evals"] < 240
        assert all((p == o).all() for p, o in zip(r["_preds"][0], out)) and L.memory[-1]["corpus"] == r["corpus"]
        n, _ = make("(rot90 (map_fg x c7))", 63, uid="c")
        r = L.wake(n, learn=False)
        assert r["evals"] <= 600 and [p["phase"] for p in r["phases"]][0] == "read"


def test_it_consolidates_and_sleeps_like_l1():
    L = learner(GradedL1)
    for i, c in enumerate(("c3", "c5")):
        t, _ = make(f"(map_fg (flip_lr x) {c})", 70 + i, uid=str(i))
        L.wake(t, learn=True)
    L.consolidate()
    L.sleep()
    assert len(L.memory) == 2 and L.has_recognizer()
