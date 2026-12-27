"""The privileged planner must win where winning is possible, judge on other questions than the examination, and repeat exactly."""
import numpy as np

from swm2.discovery2 import ceiling as C, labs as L


def world():
    return L.cached("dev", "allee", L.usable("dev", "allee", 1, first=5000, limit=400)[0][0])[:2]


def test_planner_uses_other_questions_than_the_examination():
    w, j = world()
    q = L.Judge(w, bank="plan")
    assert not np.allclose(q.y0, j.y0) and q.world is j.world


def test_the_planner_takes_the_candidate_with_the_best_result(monkeypatch):
    w, _ = world()
    calls = []

    class Fake:
        def predict(self, b, *a):
            return b
    monkeypatch.setattr(C, "believe", lambda net, tag, spec, obs: (Fake(), len(obs)))
    values = iter([5, 1, 3, 9, 2, 8, 0, 7])
    monkeypatch.setattr(C.V, "score", lambda j, P: calls.append(next(values)) or calls[-1])
    acts, seen = C.sequence("plan", w, L.Judge(w, bank="plan"), None, "base", 0, 2, 4, 3)
    r = C.rng("ceiling", "chosen", 0, *w.key)
    M = [[L.sample_action(L.Lab(w, 1e9).spec, r) for _ in range(4)] for _ in range(3)]
    assert [M[0][1], M[1][2], M[2][0]] == acts and [s[0] for s in seen] == [1, 0]


def test_random_and_fill_are_reproducible_and_different():
    w, _ = world()
    f = lambda r: C.sequence(r, w, None, None, "base", 0, 3, 6, 5)[0]
    assert f("random 0") == f("random 0") != f("random 1") and f("fill") == f("fill") != f("random 0")
