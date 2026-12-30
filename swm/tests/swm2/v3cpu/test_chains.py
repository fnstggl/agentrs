"""Sums inside sums (chains.py): forms no sum can say are found from labels; the price is a belief; the learner's language is learned without labels"""
import numpy as np
import torch

from swm2.v3cpu import book as BK, chains as CH, formulas as FM, sums as SU


def test_a_distance_between_two_points_is_found_although_no_column_matters_alone():
    X, y, k, t, at = FM.problem("I.8.14", ("practice4", "asked"), cuts="varied")
    U = BK.unit(X)
    M = CH.Chains(CH.person(), U[:64], y[:64], k, seed=2)
    H = M.search()
    e = H[0][1]
    assert CH.likeness(M.number(e, U[512:1536]), t[512:1536]) > .98 and len(e[0]) == 2 and not e[1]
    pairs = {frozenset(c for c, *_ in q[1]) for _, q, _ in e[0]}
    assert pairs == {frozenset(int(c) for c in at[:2]), frozenset(int(c) for c in at[2:])}
    assert max(CH.likeness(SUM.number(SUM.terms(U[512:1536]), [h])[0], t[512:1536]) for SUM in [SU.Sums(SU.person(), U[:64], y[:64], k)] for _, h in SUM.search()[:3]) < .5


def test_no_later_label_is_read_and_a_repeated_pattern_costs_less():
    X, y, k, *_ = FM.problem("I.12.4", ("chains",), cuts="varied")
    U = BK.unit(X)
    a, b = (CH.Chains(CH.person(), U[:16], z[:16], k, seed=0, keep=4, most=4).search()[:5] for z in (y, np.r_[y[:16], 1 - y[16:] % 2]))
    assert a == b
    L, q = CH.person(), lambda c, d: ((), ((c, 0, 1.), (d, 0, -1.)))
    same, other = (((2, q(0, 1), 1.), (2, q(2, 3), 1.)), ()), (((2, q(0, 1), 1.), (0, q(2, 3), 1.)), ())
    assert L.level(same, 8) > L.level(other, 8) + 2


def test_describe_and_polish_bend_a_curve_towards_what_the_finds_need():
    """Three computations with a logarithm in them; the language starts with plain columns"""
    back = lambda u: 3 + 1.1547 * u
    items = {"a": (lambda x: back(x[..., 0]).log() - 2 * back(x[..., 1]).log(), 2), "b": (lambda x: back(x[..., 0]).log() + back(x[..., 1]).log(), 2), "c": (lambda x: back(x[..., 0]).log() + back(x[..., 1]).log() - back(x[..., 2]).log(), 3)}
    line = SU.KNOTS[None] * 1.
    L, said = CH.learned(items, rounds=2, begin=CH.tidy(line, CH.FAR[None] ** 2))
    log = SU.unit(torch.log(back(SU.KNOTS).clamp(.5, 5.7))[None])[0][0]
    far = lambda c: float((c[2:-2] - log[2:-2]).abs().mean())
    assert far(L.scales[0]) < .5 * far(SU.unit(line)[0][0])
    assert min(l for _, l in said.values()) > .97


def test_one_expression_goes_into_text_and_back_and_the_cut_takes_the_curves_only():
    X, y, k, t, at = FM.problem("I.12.2", ("speak",), cuts="varied")
    U = BK.unit(X)
    M = CH.Speaker([CH.person()], U[:16], y[:16], k)
    H = M.search()
    h = M.lock(H, U[128:256])
    g = 0, CH.unlisted(__import__("json").loads(__import__("json").dumps(CH.listed(h[1]))))
    a = M.reading(h, U[:32], y, U[256:512], (16, 32))
    assert g == h and np.array_equal(a, CH.Speaker([CH.person()], U[:16], y[:16], k).reading(g, U[:32], y, U[256:512], (16, 32)))
    assert np.allclose(a.sum(-1), 1, atol=1e-5) and not np.allclose(a, CH.Speaker([CH.straight(CH.person())], U[:16], y[:16], k).reading(g, U[:32], y, U[256:512], (16, 32)))


def test_words_come_back_as_often_as_they_did_among_the_finds():
    e = lambda c, d: ((), ((c, 0, 1.), (d, 0, -1.)))
    lone = {str(i): ([(1., ((), ((0, 0, 1.),) + tuple((j + 1, 0, 1.) for j in range(i))))], .99) for i in range(9)}
    q, fresh = CH.words(lone)
    assert len(q) == 9 and fresh / (fresh + sum(q.values())) > .9
    q, fresh = CH.words({str(i): ([(1., e(i, i + 1))], .99) for i in range(9)})
    assert len(q) == 1 and fresh / (fresh + sum(q.values())) < .1
    assert CH.words({"a": ([(1., e(0, 1))], .5)}) == ({}, 0)
    L = CH.person()
    before = L.price(e(3, 1), 6)
    L.whole, L.fresh = q, fresh
    assert L.price(e(3, 1), 6) > before + 2


def test_the_line_control_says_weighted_sums_of_columns_and_nothing_else():
    X, y, k, t, at = FM.problem("I.12.2", ("line",), cuts="varied")
    U = BK.unit(X)
    M = CH.Chains(CH.line(), U[:32], y[:32], k)
    H = M.search()
    assert all(not e[0] and all(a == 0 for _, a, _ in e[1]) for _, e in H)
    e, x = H[0][1], M.known.numpy()
    v = sum(w * U[:200, c] for c, _, w in e[1])
    assert abs(np.corrcoef(v, M.number(e, U[:200]).numpy())[0, 1]) > .9999
