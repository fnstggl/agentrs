"""The learner on logic circuits: a part learned from one output opens another, hidden labels stay hidden, random labels teach nothing."""
import numpy as np

from swm2.sl import bools as B
from swm2.sl.setlearn import SetLearner, _sample, make_case, ok

N, D = 9, B.domain(9)
f = lambda e: D.value(e, D.View(), {})
X = [(f"x{i}",) for i in range(1, 10)]
PART = ("xor", ("xor", ("and", X[0], X[1]), ("or", X[2], ("and", X[3], X[4]))), ("xor", X[5], X[6]))
WHOLE = ("xor", ("and", PART, X[7]), ("or", X[8], ("xor", PART, X[0])))


def case(uid, e, seed=0):
    r = np.random.default_rng(seed).permutation(512)
    s = lambda q: sum(1 << int(k) for k in q)
    return make_case(uid, f(e), s(r[:256]), s(r[256:384]), np.zeros(3)), s(r[384:])


def test_sample_is_a_subset_of_the_right_size():
    s = f(PART)
    t = _sample(s, 20, np.random.default_rng(0))
    assert bin(t).count("1") == 20 and t & ~s == 0


def test_a_known_part_opens_a_harder_output():
    c, hid = case("whole", WHOLE)
    L = SetLearner(D, store=True, build=True)
    assert not L.solve(c, 2000).solved
    L.ops["r1"] = __import__("swm2.sl.ops", fromlist=["Op"]).Op("r1", PART, "part", "solved")
    A = L.solve(c, 2000)
    assert A.solved and "r1" in str(A.expr) and ok(L.value_, (f(WHOLE) & hid, hid & ~f(WHOLE)))


def test_query_building_needs_no_memory_and_is_charged():
    e = ("or", ("and", ("and", X[0], X[1]), ("not", X[2])), ("and", ("and", X[3], ("not", X[4])), X[5]))
    c, _ = case("dnf", e)
    L = SetLearner(D, count_a=None)
    A = L.solve(c, 50)
    assert A.solved and L.built_at_query and A.evals > 50 and not L.ops
    assert not SetLearner(D, count_a=None, query_build=False).solve(c, 50).solved


def test_random_labels_do_not_yield_a_rule():
    c, _ = case("part", PART)
    L = SetLearner(D, store=True, build=True, permute=1)
    L.F.append(c.feats)
    assert L._build(c) == {} and L.build_evals > 0


def test_plain_first_gives_the_answer_of_the_learner_without_memory():
    e = ("or", ("and", ("and", X[0], X[1]), ("not", X[2])), ("and", ("and", X[3], ("not", X[4])), X[5]))
    c, _ = case("dnf", e)
    known, _ = case("part", PART, 1)
    base = SetLearner(D, count_a=None).solve(c, 50)
    out = {}
    for first in (False, True):
        L = SetLearner(D, store=True, build=True, plain_first=first)
        L.ops["r1"] = __import__("swm2.sl.ops", fromlist=["Op"]).Op("r1", PART, "part", "solved")
        L.mem.append((known.feats, {"xor": 2.0, "x1": 1.0}))
        L.F.append(known.feats)
        out[first] = L.solve(c, 50)
    assert out[True].solved and out[True].expr == base.expr and out[True].evals == base.evals
    w, hid = case("whole", WHOLE)                                             # and a known part still opens what needs it
    L.ops["r1"].expr = PART
    A = L.solve(w, 2000)
    assert A.solved and "r1" in str(A.expr)


def test_a_rule_keeps_no_value_from_another_learner_or_an_older_version():
    """r2 has the same text in both cases, but r1 means something else. Values were once shared through the domain."""
    r2 = ("or", ("r1",), X[2])
    for body in (X[0], ("not", X[1]), ("and", X[0], X[3])):
        assert D.value(("r2",), D.View(), {"r1": body, "r2": r2}) == f(body) | f(X[2])
