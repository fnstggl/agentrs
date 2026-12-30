"""A life through a book of formulas: recall with edits, trust and habit learned from problems lived through, nothing of the asked problem's later labels in its forecasts"""
import importlib
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "v3cpu"))
from swm2.v3cpu import book as BK, edits as ED, formulas as FM                                # noqa: E402

torch.set_num_threads(1)
ITEMS = {"I.14.3": BK.truth("I.14.3"), "I.12.2": BK.truth("I.12.2"), "I.26.2": BK.truth("I.26.2")}


def rows(name, key="edits", n=64):
    X, y, k, t, at = FM.problem(name, (key,))
    return BK.unit(X), y, k, at


def test_ways_count_the_hypotheses_of_each_kind():
    R = ED.Recall({"f": (lambda x: x.sum(-1), 2)}, np.zeros((4, 3)), np.array([0, 1, 0, 1]), 2)
    assert np.isclose(np.exp(R.ways((0, 1, 3))), 6)                                             # two inputs of three columns, in order
    assert np.isclose(np.exp(R.ways((0, 3, 3))), 3)                                             # one of two inputs empty, any column for the other
    assert np.isclose(np.exp(R.ways((0, 1, 2))), 6) and np.isclose(np.exp(R.ways((3, 1, 0))), 6)


def test_habit_is_a_chance_over_items_and_parts_and_learns_what_was_used():
    parts = [(False, False), (False, True), (True, False)]
    H = ED.Habit()
    total = lambda: sum(np.exp(H.log(n, e, j, 2)) for n in "fg" for e in parts for j in (False, True))
    assert np.isclose(total(), 1)
    H.note([(0., "f", (0, 5, 5), 0.)], 5)                                                       # item f, its second input empty, nothing joined
    assert np.isclose(total(), 1) and H.log("f", (False, True), False, 2) > H.log("f", (True, False), False, 2) > H.log("g", (True, False), False, 2)
    F = ED.Habit(learn=False)
    F.note([(0., "f", (0, 5, 5), 0.)], 5)
    assert not F.uses


def test_a_part_of_a_stored_computation_and_a_larger_one_around_it_are_recalled():
    U, y, k, at = rows("I.12.1")                                                                # a b, inside m g z
    H = ED.Recall({"I.14.3": ITEMS["I.14.3"]}, U[:64], y[:64], k).hypotheses()
    d = U.shape[1]
    assert {j for j in H[0][2] if j != d} == set(at.tolist())
    U, y, k, at = rows("I.34.8")                                                                # a v B / p, one column more than a b / c
    X = {"a b / c": BK.person()["a b / c"]}
    H = ED.Recall(X, U[:128], y[:128], k).hypotheses()
    assert {j for j in H[0][2] if j != U.shape[1]} == set(at.tolist()) and H[0][2][-1] != U.shape[1]
    plain = ED.Recall(X, U[:128], y[:128], k, edits=False).hypotheses()
    assert all(h[2][-1] == U.shape[1] and U.shape[1] not in h[2][:-1] for h in plain) and plain[0][0] < H[0][0]


def test_later_labels_are_not_read_and_equals_can_be_kept_out():
    U, y, k, at = rows("I.14.3")
    z = y.copy()
    z[128:] = 0
    parts = {"all": set(ITEMS), "others": {"I.12.2", "I.26.2"}, "nothing": set()}
    out = []
    for q in (y, z):
        B = BK.Belief(ITEMS, U, q, k, ED.Habit(), 0, U[512:700])
        out.append([B.forecast(n, parts) for n in (16, 128)])
    for a, b in zip(*out):
        assert a["nothing"] is None and np.allclose(a["all"][0], b["all"][0]) and np.allclose(a["all"][0].sum(1), 1)
        assert all(h[1] != "I.14.3" for h in a["others"][1])
    assert out[0][1]["all"][1][0][1] == "I.14.3"


def test_trust_goes_to_the_forecaster_that_was_right_and_starts_even():
    T, r = BK.Trust(), np.random.default_rng(0)
    assert np.allclose(T.weights(16, 3), 1 / 3)
    for _ in range(6):
        y = r.integers(0, 2, 200)
        good = np.where(np.eye(2)[y] > 0, .9, .1)
        T.note(16, np.stack([good, np.full((200, 2), .5), 1 - good]), y)
    w = T.weights(16, 3)
    assert w[0] > .9 and np.isclose(w.sum(), 1) and np.allclose(T.weights(32, 3), 1 / 3)


def test_likeness_of_formulas():
    assert FM.alike("I.12.1", "I.14.4") < .99 and FM.alike("I.14.3", "II.34.2") > .999          # m g z and a v r
    assert FM.alike("I.12.1", "I.14.3") == 0. and FM.alike("I.11.19", "I.11.19") > .999


def test_a_short_life_and_its_reading(tmp_path, monkeypatch):
    L = importlib.import_module("formulas_life")
    few = {n: FM.F[n] for n in ("I.12.1", "I.14.3", "II.15.4", "II.34.2", "II.8.7")}
    monkeypatch.setattr(FM, "F", few)
    monkeypatch.setattr(L.BK.VA, "find", lambda X, y, k, f=L.BK.VA.fit: (f(X[:, :2], y, k, steps=60)[0], [0, 1], 0.))
    monkeypatch.setattr(BK, "ordinary", lambda U, y, k, n, A: np.full((BK.PARTS, len(A), k), 1 / k))
    L.live("test", str(tmp_path), 0, "III")
    r = L.read(str(tmp_path), ("II",))
    assert r["formulas"] == 3 and r["lives"] == 1 and len(r["verdicts"]) == 6 and r["second time"]["formulas"] == 3 and os.path.exists(tmp_path / "done.0")
    z = np.load(tmp_path / "life.0.npz")
    assert z["likeness"][0] == 0 and z["likeness"][3] > .99 and (z["likeness"][5:] > .99).all()  # a v r after m g z; everything the second time
    assert z["own|16"][0] == z["conventional|16"][0] and z["own, volume I|32"][2] == pytest.approx(z["own|32"][2])
    assert all(len(z[q]) == (5 if "found" in q else 10) for q in z.files if q not in ("names", "habit") and "seconds" not in q)


def test_stretches_are_summed_out_exactly():
    """Against the sum written down: every order of the classes, every set of borders, every blur"""
    import itertools
    import math
    from swm2.v3cpu import readers as RE
    r = np.random.default_rng(0)
    for k in (2, 3):
        v, y = torch.tensor(r.normal(0, 1, (2, 7)), dtype=torch.float32), r.integers(0, k, 7)
        H, b = RE.Heard(y, k), RE.place(v).numpy()
        a = torch.tensor([-1.2, .3])
        want, tell = np.zeros(2), np.zeros((2, k))
        for s in range(len(RE.SOFT)):
            T = RE.TABLE[s].exp().numpy()
            for order in itertools.permutations(range(k)):
                for cuts in itertools.combinations(range(1, RE.GRID), k - 1):
                    g = (0, *cuts, RE.GRID)
                    p = np.stack([T[:, g[order.index(c)], g[order.index(c) + 1]] for c in range(k)], 1)      # [bins, classes]
                    q = np.array([np.prod(p[b[h], y]) for h in range(2)]) / len(RE.SOFT) / math.factorial(k) / math.comb(RE.GRID - 1, k - 1)
                    want += q
                    tell += q[0] * p[RE.place(a).numpy()]
        assert np.allclose(H.evidence(v).numpy(), np.log(want), atol=1e-4)
        p, w = H.tell(v[0], a)
        assert np.allclose(p.numpy(), tell / tell.sum(1, keepdims=True), atol=1e-4) and np.isclose(float(w.sum()), 1)


def test_sharp_recall_finds_the_stored_computation_from_few_labels_and_reads_no_later_one():
    U, y, k, at = rows("I.14.3")
    out = []
    for z in (y, np.r_[y[:48], np.zeros(len(y) - 48, int)]):
        B = BK.Belief(ITEMS, U, z, k, ED.Habit(), 0, U[512:700])
        out.append([B.forecast(n, {"all": set(ITEMS)})["all"] for n in (16, 32)][-1])
    (p, H), (q, _) = out
    assert np.allclose(p, q) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert H[0][1] == "I.14.3" and {j for j in H[0][2][:-1] if j != U.shape[1]} == set(at.tolist())
    N = ED.Habit()
    N.note(H, U.shape[1], extra=1)
    assert max(N.uses["I.14.3"], key=N.uses["I.14.3"].get) == (False, False, False)


def test_the_conventional_rival_may_use_one_ordered_number_too():
    r = np.random.default_rng(0)
    X = r.normal(0, 1, (900, 4)).astype(np.float32)
    y = np.array([2, 0, 1])[np.searchsorted([-.5, .6], X[:, 0] + X[:, 1])]
    p = BK.bottleneck(X[:128], y[:128], 3, X[400:])
    assert np.allclose(p.sum(1), 1) and -np.log(p[np.arange(500), y[400:]]).mean() < .35


def scripted(monkeypatch, score):
    """Recall whose scores are written down: score[item](labels)"""
    monkeypatch.setattr(BK, "MOST", {16: 99, 32: 99, 64: 3, 128: 2})
    seen = []

    class Script:
        def __init__(self, items, U, y, k, **_):
            self.n, self.k, self.blurs = len(y), k, None

        def search(self, only, seeds=None, top=8):
            seen.append((self.n, only[0]))
            return {q: [(score[q](self.n), q, (0,), 0.)] for q in only}

        def answer(self, H, A):
            return np.tile(np.arange(1, self.k + 1) * abs(H[0][0]), (len(A), 1))
    monkeypatch.setattr(BK.SP, "Sharp", Script)
    return seen


def test_what_other_arms_ask_changes_nothing(monkeypatch):
    """R000099/F150: the item just below the shortlist would win at 64 labels; taking the best one out of ANOTHER arm lets that arm look at it, the full memory must not see it"""
    score = {q: (lambda n, v=v: -n / 2 - v) for v, q in enumerate("abcdef")}
    score["d"] = lambda n: -n / 2 - 3 if n < 64 else 0.                                       # fourth of six; three are looked at with 64 labels
    scripted(monkeypatch, score)
    out = []
    for parts in ({"own": set(score)}, {"own": set(score), "no equal": set(score) - {"a"}}, {"no equal": set(score) - {"a"}, "own": set(score)}):
        B = BK.Belief(dict.fromkeys(score), np.zeros((128, 2)), np.zeros(128, int), 2, None, 0, np.zeros((3, 2)))
        r = [B.forecast(n, parts) for n in (16, 32, 64, 128)]
        out.append(([v["own"][1] for v in r], [v["own"][0].tolist() for v in r], [B.tried["own", n] for n in (16, 32, 64, 128)]))
        if len(parts) > 1:
            assert r[2]["no equal"][1][0][1] == "d"
    assert out[0] == out[1] == out[2] and "d" not in {h[1] for h in out[0][0][2]}


def test_a_dropped_computation_does_not_come_back_on_an_old_score(monkeypatch):
    score = {q: (lambda n, v=v: -n / 2 - v) for v, q in enumerate("abcdefgh")}
    seen = scripted(monkeypatch, score)
    B = BK.Belief(dict.fromkeys(score), np.zeros((128, 2)), np.zeros(128, int), 2, None, 0, np.zeros((3, 2)))
    H = [B.forecast(n, {"own": set(score)})["own"][1] for n in (16, 32, 64, 128)]
    assert {q for n, q in seen if n == 64} == set("abc") and {q for n, q in seen if n == 128} == set("ab") and H[-1][0][1] == "a"
