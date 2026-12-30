"""The public pairs of WIRE1: same parts, same first eight labels, only later rows tell; and the reviewer's witness"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
import wirings as WI                                                                         # noqa: E402


def test_pairs_are_matched_and_the_first_eight_labels_say_nothing():
    Z = np.load(os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu", "WIRE1.npz"), allow_pickle=False)
    null = Z["null"]
    assert (Z["y"][:, 0, :8] == Z["y"][:, 1, :8]).all() and 20 <= null.sum() < (~null).sum()
    assert (Z["y"][null, 0] == Z["y"][null, 1]).all() and (Z["yq"][null, 0] == Z["yq"][null, 1]).all()
    for i in np.flatnonzero(~null):
        a, b = Z["value"][i].astype(float)
        assert (Z["y"][i, 0] != Z["y"][i, 1]).mean() > .1 and abs(a.mean() - b.mean()) < .2 and abs(a.std() - b.std()) < .15
        assert abs(Z["X"][i, :, int(Z["d"][i]):]).max(initial=0) == 0


def test_the_witness_and_why_no_sum_can_tell_it():
    m, f = WI.GIVEN["R102"]
    assert f(4, 5, 3, 1) == -2 and f(4, 3, 5, 1) == 4                                        # (a-b)(c-d) and (a-c)(b-d) on the same row
    up = [f(5, 3, c, d) - f(4, 3, c, d) for c, d in ((4, 1), (1, 4))]
    assert up[0] > 0 > up[1]                                                                 # the effect of a turns round: not so in any fixed sum


def test_the_second_file_is_the_first_one_shuffled_alike_for_both_twins():
    F = os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu")
    a, b = (np.load(os.path.join(F, f"WIRE{i}.npz"), allow_pickle=False) for i in (1, 2))
    r, i = b["rows"].astype(int), np.arange(len(a["names"]))[:, None]
    assert (r[:, :8] == np.arange(8)).all() and (np.sort(r, 1) == np.arange(512)).all() and b["X"].shape[2] == 14 and b["X"].min() >= 1 and b["X"].max() <= 5
    for t in (0, 1):
        assert (a["y"][:, t][i, r] == b["y"][:, t]).all() and (a["yq"][:, t] == b["yq"][:, t]).all()
    for j in range(len(r)):
        d = int(b["d"][j])
        X = b["X"][j, :, :d]
        assert np.abs((X - X.mean(0)) / X.std(0) - a["X"][j][r[j], :d]).max() < 3e-3 and (b["X"][j, :, d:] == 1).all()
    far = [(z["y"][:, 0] != z["y"][:, 1])[~z["null"]] for z in (a, b)]
    assert far[0][:, 8:16].mean() > far[0][:, 16:].mean() + .1 and abs(far[1][:, 8:16].mean() - far[1][:, 16:].mean()) < .06


def test_an_export_of_another_task_or_with_anything_missing_is_refused(tmp_path):
    F = os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu")
    pub, key, f = os.path.join(F, "WIRE2.npz"), os.path.join(F, "WIRE2_keys.json"), str(tmp_path / "e.npz")
    K = WI.json.load(open(key))["sides"]
    first, paid, bill, graph, read = np.full((118, 4, 3), 1 / 3), np.tile(np.arange(16), (118, 1)), np.ones((118, 2)), np.array(["x1"] * 118), np.full((118, 2, 4, 3), 1 / 3)
    sides = {"key": np.array([q["key"] for q in K]), "print": np.array([q["print"] for q in K])}
    good = sides | {f"{n}:s/{a}": v for a in "ab" for n, v in dict(first=first, paid=paid, bill=bill, graph=graph, read=read).items()}
    said = lambda q=good, **w: (np.savez(f, **(q | w)), WI.check(pub, key, f))[1]
    assert said() == []
    assert said(sides) == ["no arm"] and said({"first:a": first}) == ["key or print missing"]
    for n in WI.FIELDS:                                                                      # every single field of an arm is asked for
        assert any("missing" in q for q in said({a: v for a, v in good.items() if a != f"{n}:s/b"})), n
    assert said(key=good["key"][:-1]) and said(key=np.r_[good["key"][:-1], good["key"][:1]])
    other = good["print"].copy()
    other[5] = other[7]
    apart, twice, shifted, free, blank = first.copy(), paid.copy(), paid.copy(), bill.copy(), np.array(["x1"] * 117 + [" "])
    apart[3, 0], twice[9, 12], shifted[:, 15], free[4] = (.5, .25, .25), 3, 40, 0
    assert len(said(print=other)) == 1 and len(said(**{"paid:s/b": shifted})) == 1           # other rows than its sister arm
    assert len(said(**{"first:s/b": apart})) == 2 and len(said(**{"paid:s/b": twice})) == 2 and len(said(**{"bill:s/b": free})) == 1 and len(said(**{"graph:s/b": blank})) == 1
    assert len(said(**{"read:s/b": read * .5})) == 1


def test_the_fixed_rival_reads_the_columns_as_they_are():
    """The witness of review R000105, and a lock that does not move with the questions"""
    m, s, R = 3., np.array([1.5, 1, 1, 1]), np.array([[4.2, 4, 4, 3], [3.1, 3, 4, 3], [2, 3, 4, 3]])
    q = ("product", 0, 1, 2, 3)
    assert np.allclose(WI.said(q, R), [.2, .1, -1]) and np.allclose(WI.said(q, (R - m) / s), [-.2, .0667, -.6667], atol=1e-3)
    r = np.random.default_rng(1)
    X = r.uniform(1, 5, (512, 6)) * [1, 1, 1, 1, 3, .2]
    v = WI.said(("product", 0, 4, 1, 5), X)
    y = np.searchsorted(np.quantile(v, [.33, .66]), v)
    A = r.uniform(1, 5, (50, 6))
    g, a, T = WI.fixed(X, y, 3, 32, A)
    h, b, _ = WI.fixed(X, y, 3, 32, A[:7] + 1)
    assert g == h == ("product", 0, 4, 1, 5) and np.array_equal(a.numpy().argsort(), WI.said(g, A).argsort()) and np.allclose(a[:3], WI.fixed(X, y, 3, 32, A[:3])[1])


def test_arms_that_differ_in_what_was_held_only_look_at_equally_many():
    import torch
    from swm2.v3cpu import chains as CH, formulas as FM, book as BK
    X, y, k, _, _ = FM.problem("I.12.2", ("work",), cuts="varied")
    U, G = BK.unit(X), CH.person()
    held = [e for _, e in CH.Chains(G, U[:8], y[:8], k).search()[:12]]
    N = CH.Chains(G, U[:16], y[:16], k)
    assert N.search() and N.tried > 1000
    for work in (N.tried, 700):
        for f in WI.FORK.values():
            C = CH.Chains(G, U[:16], y[:16], k)
            H = C.search(held if f["held"] else (), anew=f["anew"], swaps=f["swaps"], work=work)
            assert C.tried == work and (not f["held"] or set(held) & {e for _, e in H})


def test_the_fixed_dictionary_holds_the_example_and_the_distance():
    X, D = np.random.default_rng(0).uniform(1, 5, (50, 10)), WI.dictionary(10)
    assert len(D) == 1260
    a, b, c, d = X[:, 7], X[:, 2], X[:, 0], X[:, 5]
    V = np.stack([WI.said(q, X) for q in D])
    assert min(np.abs(V - (a - b) * (c - d)).max(1).min(), np.abs(V + (a - b) * (c - d)).max(1).min()) < 1e-9 and np.abs(V - (a - b) ** 2 - (c - d) ** 2).max(1).min() < 1e-9
