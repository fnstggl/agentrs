import itertools

import numpy as np

from swm2.v3cpu import buyer as BU, unitbelief as UB


def test_worth_is_mutual_information():
    r = np.random.default_rng(0)
    P, A, w = r.dirichlet(np.ones(3), (5, 6)), r.dirichlet(np.ones(3), (5, 4)), r.dirichlet(np.ones(5))
    j = BU.worth(P, w, A, 1)[0]

    def info(i):
        v = 0
        for q in range(4):
            t = np.einsum("h,hy,hz->yz", w, P[:, i], A[:, q])
            v += (t * np.log(t / (t.sum(1, keepdims=True) * t.sum(0)))).sum()
        return v
    assert j == int(np.argmax([info(i) for i in range(6)]))


def test_a_row_that_says_nothing_about_the_questions_is_not_bought():
    # four hypotheses = two bits; the questions depend on the first bit only. Row 0 tells the second bit sharply, row 1 the first one roughly, row 2 nothing
    bits, w = np.array(list(itertools.product((0, 1), (0, 1)))), np.full(4, .25)
    say = lambda b, sure: np.stack([np.where(b == 0, sure, 1 - sure), np.where(b == 0, 1 - sure, sure)], -1)
    P = np.stack([say(bits[:, 1], .99), say(bits[:, 0], .8), np.full((4, 2), .5)], 1)
    A = say(bits[:, 0], .95)[:, None]
    assert BU.worth(P, w, A, 1) == [1] and BU.disagree(P, w, 1) == [0]


def test_belief_and_lots():
    r = np.random.default_rng(1)
    X = r.normal(size=(1200, 4))
    y = (np.sin(2 * X[:, 0]) + X[:, 1] > 0).astype(int)
    law = UB.Law(X[:500, :2], y[:500], 2)
    Z = r.normal(size=(300, 4))
    a = (np.sin(2 * Z[:, 2]) + Z[:, 3] > 0).astype(int)                                      # the other binding holds here
    Z = (Z - Z[:40].mean(0)) / Z[:40].std(0, ddof=1)
    b = BU.Belief([lambda x: x[..., :2], lambda x: x[..., 2:4]], law, Z, 40, range(4), draws=64).told([], [])
    assert np.allclose(b.w, .5)
    got = []
    for _ in range(2):
        got += BU.pick(b, "worth", [i for i in range(8, 40) if i not in got], range(200, 260))
        b.told(got, a[got])
    assert len(set(got)) == 8 and set(got) <= set(range(8, 40)) and b.w[1] > .9
    p = b.forecast(range(100, 300))
    assert np.allclose(p.sum(1), 1) and (p.argmax(1) == a[100:]).mean() > .85
    assert np.allclose(b.told(got, a[got]).forecast(range(100, 300)), p)                     # restored replies, the same numbers
