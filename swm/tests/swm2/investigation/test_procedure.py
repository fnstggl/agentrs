"""The improver that edits its own procedure: edits stay legal and are used, the frozen rival never edits a descendant, and scores do not read what the learner cannot see."""
import numpy as np

from swm2.investigation import procedure as P


def test_edits_stay_in_range_and_always_change_something():
    r = np.random.default_rng(0)
    for _ in range(300):
        p, q = P.edit(P.START, r), P.several(P.START, r)
        assert sum(p[k] != P.START[k] for k in p) <= 1 <= sum(q[k] != P.START[k] for k in q) <= 3
        assert all(P.RANGE[k][0] <= q[k] <= P.RANGE[k][1] for k in P.RANGE) and all(type(q[k]) is type(P.START[k]) for k in q)


def test_recursion_accumulates_where_one_edit_is_not_enough_and_the_frozen_rival_cannot():
    """Known truth: the score improves only by moving several settings, one edit at a time."""
    def toy(p, seed):
        return abs(p["tools"] - 24) / 12 + abs(np.log(p["worth"] / 0.8)) + abs(np.log(p["single"] / 1.0)), 1
    a = [toy(P.generations("recursive", s, 12, 8, live=toy)[-1]["procedure"], 0)[0] for s in range(12)]
    b = [toy(P.generations("frozen", s, 12, 8, live=toy)[-1]["procedure"], 0)[0] for s in range(12)]
    c = [toy(P.generations("drift", s, 12, 8, live=toy)[-1]["procedure"], 0)[0] for s in range(12)]
    assert np.mean(a) < np.mean(b) - 0.5 and np.mean(b) < np.mean(c)


def test_the_first_generation_is_the_same_for_recursive_and_frozen():
    toy = lambda p, seed: (p["single"] + p["tools"] / 10, 1)
    a, b = P.generations("recursive", 1, 2, 5, live=toy), P.generations("frozen", 1, 2, 5, live=toy)
    assert a[1] == b[1] and a[2]["scores"][0] == b[2]["scores"][0]


def test_a_procedure_changes_what_is_discovered_and_a_life_is_repeatable():
    s = P.live(P.START, 1, each=2)
    assert s == P.live(P.START, 1, each=2)
    assert P.live(dict(P.START, single=1.5, pair=1.5), 1, each=2) != s


def _toy(p, seed):
    """Two settings matter, the others do nothing; every world has its own level and every score some noise."""
    r = np.random.default_rng([seed, int(1000 * p["single"]), p["tools"], p["turns"]])
    return (0.0 if p["null"] else 1.0) + abs(p["turns"] - 1) / 3 + np.random.default_rng(seed).normal(0, 2) + r.normal(0, 0.05), 1


def _true(p):
    return (0.0 if p["null"] else 1.0) + abs(p["turns"] - 1) / 3


def test_outcomes_of_earlier_changes_guide_later_ones_and_exchanged_outcomes_do_not():
    past = P.history([P.generations("recursive", 100 + s, 3, 6, live=_toy) for s in range(6)])
    after = lambda kind, g: np.mean([_true(P.generations(kind, s, g, 6, live=_toy, past=past)[-1]["procedure"]) for s in range(10)])
    one = {k: after(k, 1) for k in ("recursive", "learned", "carried", "misled")}
    assert one["carried"] < one["recursive"] - 0.15 and one["carried"] < one["misled"] - 0.15, one
    assert abs(one["learned"] - one["recursive"]) < 0.3                                       # nothing learned yet
    assert after("learned", 4) < after("recursive", 4) + 0.05


def test_heir_starts_where_the_earlier_life_ended():
    first = dict(P.START, null=True)
    L = P.generations("heir", 3, 2, 4, live=_toy, start=first)
    assert L[0]["procedure"] == first and P.START["null"] is False and L[1]["scores"][0] == round(_toy(first, 3030)[0], 4)


def test_experience_uses_differences_only_and_history_rebuilds_them():
    L = P.generations("recursive", 7, 2, 4, live=_toy)
    h = P.history([L])
    assert len(h) == 2 and all(len(b) == 4 for b in h) and abs(h[0][1][2] - (L[1]["scores"][2] - L[1]["scores"][0])) < 1e-9
    e = P.Experience([q for b in h for q in b])
    (A, B), best = e.fit()
    assert np.allclose(e.cov((A, B), (A, A), 0.6, 1.0), 0)                                     # no change, no difference
    assert np.isfinite(best[0])
