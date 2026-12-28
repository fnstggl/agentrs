"""The memory of the unlabelled stream: sorts origins by prediction alone; the host's label goes nowhere but into the diagnostic arm"""
import itertools

import numpy as np
import pytest
import torch

from swm2.v3cpu import lives as LI
from swm2.v3cpu import programs as PG
from swm2.v3cpu import space as SP
from swm2.v3cpu import stream as ST


class Lived:
    """What a library leaves behind, made up: problems whose classes depend on one operation of two of four inputs"""
    def __init__(self, op, seed, T=6, n=48):
        r = np.random.default_rng(seed)
        a, b = (int(i) for i in r.permutation(4)[:2])
        self.past, self.record, self.words = [], {}, {}
        for _ in range(T):
            X = r.normal(size=(n, 4))
            v = op(X[:, a], X[:, b])
            w, k = r.normal(size=3), int(r.integers(2, 4))
            v = (v - v.mean()) / v.std()
            s = np.tanh(w[0] + 1.5 * v) + np.sin(v * (1 + abs(w[1]))) + .1 * r.normal(size=n)
            self.past.append((X, (s.argsort().argsort() * k) // n, k))
        for p in [(o, i, j) for o in ("mul", "add", "sub", "max", "min") for i, j in itertools.permutations(range(4), 2)]:
            self.record[p] = [float(PG.alone(PG.standard(PG.run(p, X)[None]), y, k)[0]) for X, y, k in self.past]


@pytest.fixture(scope="module")
def space():
    torch.manual_seed(0)
    return SP.train(0, steps=1500, d=6, width=64).eval()


def grown(space, ops, **how):
    from swm2.v3cpu import invent as IN
    M = ST.Memory(space, **how)
    for j, o in enumerate(ops):
        l = Lived(o, 100 + j)
        q = IN.Origin(l)
        M.live(l, SP.find(space, [q], seed=j, rest=[q.best()])[0])
    return M


def test_origins_are_sorted_by_prediction(space):
    A, B = LI.UNKNOWN["length"], lambda a, b: np.abs(a - .3 * b)
    M = grown(space, [A, B, A, B, A, B, A, B])
    kinds = {n: {i % 2 for i in k} for n, k in M.kin.items()}
    assert M.words and any(e["stage"] == "promote" and e["kept"] for e in M.log) and sum(len(k) == 1 for k in kinds.values()) >= len(kinds) - 1
    assert all(len(set(k)) == len(k) for k in M.kin.values()) and set(M.words) == set(M.kin) == set(M.next)


def test_a_second_search_when_the_kin_have_doubled(space, monkeypatch):
    seen, old = [], SP.refind
    monkeypatch.setattr(SP, "refind", lambda s, o, first, seed=0: seen.append(len(o)) or old(s, o, first, seed=seed, tries=20, steps=4, wide=8))
    M = grown(space, [LI.UNKNOWN["length"]] * 5, again=True)
    assert M.words and seen and set(seen) <= {2, 4}


def test_nothing_becomes_a_word_where_labels_say_nothing(space):
    def noise(a, b):
        return np.random.default_rng(int(abs(a[0]) * 1e6)).normal(size=len(a))
    assert not grown(space, [noise] * 6).words


def test_swap_has_as_many_slots_and_other_bodies():
    class M:
        def __init__(s, words, candidates):
            s.words, s.candidates = words, candidates
    w = ST.partner_words(M({"new1": 1, "new3": 2, "new4": 3}, []), M({"new1": 7}, [dict(op=8), dict(op=9)]))
    assert w == {"new1": 7, "new3": 9, "new4": 8} and ST.partner_words(M({"a": 1}, []), M({}, [])) == {}


def test_order_is_mixed_and_the_words_do_not_know_it():
    O = ST.orders(("t", 1), 4, [("x", "y")] * 4, 16)
    assert all(o.count("x") == 8 for o in O) and len({tuple(o) for o in O}) == 4
    import inspect
    assert "kind" not in inspect.getsource(ST.Memory)


def test_the_past_does_not_see_the_future(space):
    """A tiny stream: the rows of the first origins are the same whether or not more follow"""
    from swm2.investigation import episodes as E
    from swm2.v3cpu import practice as PR
    try:
        m = PR.load("rel.learned.1", True)
    except FileNotFoundError:
        pytest.skip("no trained learner here")
    how = dict(N=2, T=3, fams=E.HELD_FAM, D=E.D, arms=("within", "stream", "swap"))
    a, _, _ = ST.live(m, space, ("test", 0), [("length", "angle"), ("wave", "nearer")], **how)
    assert len(a) == 2 * 2 * 3 and all(np.isfinite(r["loss"]).all() for r in a)
    first = {(r["stream"], r["arm"]): r["loss"] for r in a if r["origin"] == 0}
    assert all(first[s, "within"] == first[s, "stream"] == first[s, "swap"] for s in (0, 1))
