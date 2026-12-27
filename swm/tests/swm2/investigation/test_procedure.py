"""The improver that edits its own procedure: edits stay legal and are used, the frozen rival never edits a descendant, and scores do not read what the learner cannot see."""
import numpy as np

from swm2.investigation import procedure as P


def test_edits_stay_in_range_and_follow_the_editing_settings():
    r = np.random.default_rng(0)
    for _ in range(300):
        p = P.edit(P.START, r)
        assert sum(p[k] != P.START[k] for k in p) <= 1
        q = P.edit(dict(p, wild=4, bold=2.5), r)
        assert all(P.RANGE[k][0] <= q[k] <= P.RANGE[k][1] for k in P.RANGE) and all(type(q[k]) is type(P.START[k]) for k in q)
    many = [sum(a[k] != P.START[k] for k in a) for a in (P.edit(dict(P.START, wild=4), r) for _ in range(100))]
    assert np.mean(many) > 2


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
