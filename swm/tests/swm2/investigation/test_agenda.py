"""Choosing the next task without a given order: the pool hides the levels, solved tasks stay solved by the learner's own measure, and the choice reads nothing privileged."""
import numpy as np

from swm2.investigation import agenda as A
from swm2.investigation import ladder as L


def test_pool_holds_every_kind_in_random_order_and_hopeless_tasks_carry_no_known_mechanism():
    W = L.ladder(1)
    w, k = A.pool(1, W, each=6, noise=4, foreign=4)
    assert w.B == 32 and sorted(np.unique(k)) == [-1, 0, 1, 2, 3, 4] and (np.bincount(k + 1) == [4, 4, 6, 6, 6, 6]).all() and not (np.diff(k) >= 0).all()
    w2, k2 = A.pool(1, W, each=6, noise=4, foreign=4)
    assert (k == k2).all() and np.array_equal(w.y, w2.y)
    q = w.clone(np.flatnonzero(k == 0))
    before = q.loo.copy()
    L.search(q, W[0])
    assert (np.log(before / q.loo) < A.SOLVED).all()                                         # a straight line and noise: nothing to be found


def test_linear_learner_finds_what_pays_and_starts_from_earlier_lives():
    r = np.random.default_rng(0)
    m = A.Linear(3)
    X = r.normal(0, 1, (200, 3))
    m.seen(X, X @ [0.5, -1.0, 0.0] + r.normal(0, 0.3, 200))
    assert np.allclose(m.draw(r), [0.5, -1.0, 0.0], atol=0.15)
    again = A.Linear(3, (m.A, m.b))
    assert np.allclose(again.draw(r), [0.5, -1.0, 0.0], atol=0.15) and again.A is not m.A


def test_every_order_attempts_tasks_and_only_level_may_read_the_answer_key(monkeypatch):
    W = L.ladder(1)
    for o in ("shuffled", "unsolved", "news", "pilot", "learned", "no memory", "level"):
        rec, _ = A.live(1, o, W, rounds=2, size=2, each=2)
        assert len(rec["rounds"]) == 2 and sum(rec["tries"]) == 4 and rec["rounds"][-1]["candidates"] > 0
    # the same life with another answer key: identical attempts for every order that may not look at it
    true = A.pool

    def lie(*a, **k):
        w, kind = true(*a, **k)
        return w, kind[::-1].copy()
    for o in ("unsolved", "news", "pilot", "learned"):
        a = A.live(1, o, W, rounds=2, size=2, each=2)[0]
        monkeypatch.setattr(A, "pool", lie)
        b = A.live(1, o, W, rounds=2, size=2, each=2)[0]
        monkeypatch.setattr(A, "pool", true)
        assert a["tries"] == b["tries"] and a["store"] == b["store"]
