"""Graded generalisation: best-first order, exactness of the queue, and learning how examples generalise."""
import math

import numpy as np

from swm2.sl import generalise as G
from swm2.sl.soft import Memory, Spread, proposals
from swm2.ws.program import parse

SORT = "(arrange (l_sort (l_objs x {s} p_true) {k}) {d})"
DOM = {"C": ["c1", "c2", "c3"], "D": ["d_up", "d_down", "d_left", "d_right"], "I": ["i1", "i2", "i3"]}
ONE, F0 = np.ones(3), np.zeros(3)


def mem(*texts):
    M = Memory()
    for t in texts:
        M.add(parse(t), F0)
    return M


def test_best_first_complete_and_normalised():
    M = mem("(gravity (map_fg x c1) d_up)")
    xs = list(proposals(M, Spread(0.3), F0, ONE, DOM, {}))
    lp = [a for a, _ in xs]
    assert lp == sorted(lp, reverse=True) and xs[0][1] == parse("(gravity (map_fg x c1) d_up)")
    assert len(xs) == len({e for _, e in xs}) == 12 and abs(sum(math.exp(a) for a in lp) - 1) < 1e-9


def test_zero_rate_is_exact_memory():
    s = Spread(0.0, learn_r=False)
    M = mem("(gravity x d_up)", "(map_fg x c2)")
    assert {e for _, e in proposals(M, s, F0, ONE, DOM, {})} == {parse("(gravity x d_up)"), parse("(map_fg x c2)")}


def test_a_colour_absent_from_the_task_must_change():
    M = mem("(map_fg x c9)")
    xs = [e for _, e in proposals(M, Spread(0.0, learn_r=False), F0, ONE, DOM, {"c2": {"added"}})]
    assert xs[0] == parse("(map_fg x c2)") and len(xs) == 3


def test_experience_changes_what_one_new_example_teaches():
    """Same new example, two histories: where sort keys varied, key variations come first; where the segmentation varied, those do."""
    a, b = Spread(), Spread()
    for i in range(6):
        a.observe(parse(SORT.format(s="s_cc8", k=G.NULLARY["K"][i], d="d_up")))
        b.observe(parse(SORT.format(s=G.NULLARY["S"][i], k="k_size", d="d_up")))
    assert a.rate("K") > 0.6 > 0.3 > a.rate("S") and b.rate("S") > 0.6 > 0.3 > b.rate("K")
    new = SORT.format(s="s_cc4", k="k_width", d="d_left")
    first = {n: [e for _, e in proposals(mem(new), s, F0, ONE, DOM, {})][1:6] for n, s in (("a", a), ("b", b))}
    changed = lambda e: [t for (v, t, _, _), (u, *_) in zip(G.leaves(e), G.leaves(parse(new))) if u != v]
    assert all(changed(e) == ["K"] for e in first["a"]) and all(changed(e) == ["S"] for e in first["b"])


def test_fixed_spread_ignores_experience():
    s = Spread(0.3, learn_r=False, learn_q=False)
    before = [e for _, e in proposals(mem("(gravity x d_up)"), s, F0, ONE, DOM, {})]
    for d in DOM["D"]:
        s.observe(parse(f"(gravity x {d})"))
    assert before == [e for _, e in proposals(mem("(gravity x d_up)"), s, F0, ONE, DOM, {})] and s.rate("D", "gravity", 2) == 0.3
