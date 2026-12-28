"""A memory that keeps several origins apart."""
import numpy as np
import torch

from swm2.v3cpu import lives as LI
from swm2.v3cpu import origins as OR
from swm2.v3cpu import shelves as SH
from test_memories import life, m, origins                                                   # noqa: F401

QUICK = dict(steps=3)


def test_one_shelf_is_the_old_memory(m, origins, life):                                      # noqa: F811
    P = life[0]
    for h in (0.0, 0.3):
        with torch.no_grad():
            whole = OR.live_through(m, origins, P, (8, 16), rest=QUICK, hazard=h)[0]
        for b in range(3):
            L, put, _ = SH.live(m, origins, [SH.one(p, b) for p in P], (8, 16), hazard=h, arm="one", rest=QUICK)
            assert put == [0, 0, 0] and np.allclose(L, [[float(c[b]) for c in r] for r in whole], atol=2e-4)


def test_shelves_are_told_apart_and_left_alone(m, origins):                                  # noqa: F811
    P = [SH.one(p, 0) for p in LI.life(("shelves", 1), 1, 4, order=(0, 1, 0, 0))[0]]
    L, put, belief = SH.live(m, origins, P, (8, 16), arm="told", tags=[0, 1, 0, 0], rest=QUICK)
    assert put == [0, 1, 0, 0] and all(abs(sum(p) - 1) < 2e-3 and abs(sum(q) - 1) < 2e-3 for p, q in belief) and np.isfinite(L).all()
    filed, put, belief = SH.live(m, origins, P, (8, 16), arm="filed", tags=[0, 1, 0, 0], rest=QUICK)
    assert put == [0, 1, 0, 0] and belief[2][0] == [0.1, 0.8, 0.1] and L != filed            # written where it belongs, but not told where to look
    two = SH.live(m, origins, [P[0], P[2], P[3]], (8, 16), arm="one", rest=QUICK)[0]
    assert np.allclose(L[2], two[1], atol=1e-5) and np.allclose(L[3], two[2], atol=1e-5)     # the foreign problem in between left no trace
    free, put, _ = SH.live(m, origins, P, (8, 16), rest=QUICK, hazard=1 - 1e-6)
    assert put[0] == 0 and max(put) >= 1 and np.isfinite(free).all()
    assert set(SH.live(m, origins, P, (8, 16), rest=QUICK, new=1e-12)[1]) == {0}


def test_no_label_of_a_question_is_used(m, origins):                                         # noqa: F811
    P = [SH.one(p, 0) for p in LI.life(("shelves", 2), 1, 3)[0]]
    a = SH.live(m, origins, P, (8, 16), rest=QUICK)
    Q = [dict(p, yq=1 - p["yq"].clamp(max=1)) for p in P]
    b = SH.live(m, origins, Q, (8, 16), rest=QUICK)
    assert a[1:] == b[1:] and a[0] != b[0]


def test_sorting_at_rest(m, origins):                                                        # noqa: F811
    P = [SH.one(p, 0) for p in LI.life(("shelves", 1), 1, 4, order=(0, 1, 0, 0))[0]]
    a = SH.live(m, origins, P, (8, 16), arm="sorted", rest=QUICK, near=1e6)
    b = SH.live(m, origins, P, (8, 16), arm="one", rest=QUICK)
    assert a[1] == [0, 0, 0] and np.allclose(a[0], b[0], atol=1e-5)                          # neighbours always together: one shelf, written again or not
    c = SH.live(m, origins, P, (8, 16), arm="sorted", rest=QUICK, near=-1e6)
    assert len(set(c[1][:2])) == 2 and np.isfinite(c[0]).all()


def test_the_partition_with_the_best_pairs_is_found(m, origins):                            # noqa: F811
    s, r = SH.Sorter(m, origins, 20, (8,), 0.2), np.random.default_rng(0)
    true = [0, 1, 0, 2, 1, 0, 2, 2]
    s.eps, s.label = [None] * 8, [0, 0, 0, 0, 1, 1, 1]
    s.pair = torch.tensor([[(1.0 if a == b else -1.0) for b in true] for a in true]) + torch.as_tensor(r.normal(0, 0.1, (8, 8)))
    got = s.sort()
    assert all((got[i] == got[j]) == (true[i] == true[j]) for i in range(8) for j in range(i))


def test_many_at_once_is_one_by_one(m, origins):                                            # noqa: F811
    from swm2.v3cpu import factors as FA
    P = [SH.one(p, 0) for p in LI.life(("shelves", 3), 1, 3)[0]]
    with torch.no_grad():
        a = SH.courses(m, origins, [(p, m.start(1)) for p in P], (8, 16), most=2)
        b = [FA.course(m, m.start(1), p, (8, 16), m.tau.exp(), origins.ledger.sharp.exp()) for p in P]
    for x, y in zip(a, b):
        assert all(torch.allclose(u, v, atol=1e-4) for c, d in zip(x[0], y[0]) for u, v in zip(c, d)) and all(torch.allclose(x[1][q], y[1][q], atol=1e-4) for q in x[1])
