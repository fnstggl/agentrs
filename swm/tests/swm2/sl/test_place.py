"""Counting and copying operations: layouts are fitted from demonstrations only, charged, and change nothing elsewhere."""
from types import SimpleNamespace

import numpy as np
import pytest

from swm2.sl.enum import Language
from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.place import PLACE, fit_stamp, fit_tally, n_parts, place_language, stamp, tally
from swm2.sl.solver import SolverConfig
from swm2.sl.substrate import l_objs, rich_language, substrate_language
from swm2.ws.dsl import PRIMS
from swm2.ws.grid import EvalError


def grid(rows):
    return np.array([[0 if c == "." else int(c) for c in r] for r in rows], dtype=np.int8)


def count_demo(cells, size=(9, 11), n=None):
    x = np.zeros(size, dtype=np.int8)
    for r, c in cells:
        x[r, c] = 3
    y = x.copy()
    for i in range(len(cells) if n is None else n):
        y[size[0] - 1, 2 * i] = 7
    return x, y


CELLS = [[(1, 1), (3, 4), (5, 8)], [(2, 2), (4, 6)], [(0, 0), (2, 5), (4, 2), (5, 9), (6, 4)]]


def mktask(demos, test, alt=()):
    xs, ys = [d[0] for d in demos], [d[1] for d in demos]
    t = SimpleNamespace(uid="t", demo_in=xs, demo_out=ys, test_in=[test], alt_demos=list(alt))
    t.colors = lambda: set(np.unique(np.concatenate([g.ravel() for g in xs + ys + [test]])).tolist())
    return t


def test_tally_layouts_reproduce_every_demonstration():
    demos = [count_demo(c) for c in CELLS]
    Y = fit_tally(*zip(*demos))
    assert Y
    for y in Y:
        for (x, out), c in zip(demos, CELLS):
            assert (tally(x, len(c), y) == out).all()


def test_tally_refuses_what_does_not_fit_or_is_irregular():
    x, y = count_demo(CELLS[0])
    lay = fit_tally([x], [y])[0]
    with pytest.raises(EvalError):
        tally(x, 25, lay)
    z = y.copy()
    z[0, 10] = 7
    assert fit_tally([x], [z]) == []
    z = y.copy()
    z[0, 10] = 5
    assert fit_tally([x], [z]) == []


def test_stamp_layouts_hold_in_every_demonstration():
    demos = []
    for r, c, h, w, H, W in ((1, 1, 2, 3, 10, 12), (2, 3, 3, 2, 12, 9), (0, 2, 1, 4, 8, 14)):
        x = np.zeros((H, W), dtype=np.int8)
        x[r:r + h, c:c + w] = 4
        y = x.copy()
        y[H - h:, W - w:] = 4
        y[H - h:, :w] = 4
        demos.append((x, y))
    Q, checks = fit_stamp(*zip(*demos))
    assert Q and checks > 0
    from swm2.ws.dsl import PRIMS as P
    for q in Q:
        assert all((stamp(l_objs(x, "cc4", P["p_true"].fn()), q) == y).all() for x, y in demos)


def test_n_parts_matches_a_full_mask_and_a_checkerboard():
    assert n_parts(np.ones((5, 5), dtype=bool)) == 1
    assert n_parts(np.indices((4, 4)).sum(0) % 2 == 0) == 8
    assert n_parts(np.zeros((3, 3), dtype=bool)) == 0


def test_no_queue_without_a_layout_and_no_name_clash():
    x, y = count_demo(CELLS[0])
    assert place_language(mktask([(x, x.T.copy())], x)) is None
    assert place_language(mktask([(x, np.where(x == 3, 5, x).astype(np.int8))], x)) is None
    assert not set(PLACE) & set(PRIMS)


def learner(extra):
    L = StructureLearner(SolverConfig(tpl_share=0.0, macro_share=0.0), Policy("ignore", "keep"), count_read=True, lang=rich_language)
    L.solver.count_a, L.solver.two_queues = 0.25, (Language, substrate_language)
    if extra:
        L.solver.task_queue = place_language
    return L


def test_counting_is_solved_only_with_the_new_queue_and_within_budget():
    demos, alt = [count_demo(c) for c in CELLS], [[count_demo([(1, 1), (3, 3), (5, 5), (6, 8)])]]
    test = count_demo([(1, 2), (3, 8), (5, 1), (6, 6)])
    t = mktask(demos, test[0], alt)
    A = learner(True).solve(t, 3000, verify=True)
    assert A.verified and A.evals <= 3000 and (A.preds[0] == test[1]).all()
    fit = place_language(t).fit_cost
    assert fit >= 1 and A.evals > 3 * fit
    assert not learner(False).solve(t, 3000, verify=True).verified
    L = learner(True)
    L.observe(t, A)
    assert L.progs and not any(n[1:2] == ":" for n in L.progs[0][1])            # no layout constant is remembered


def test_tasks_without_a_layout_are_searched_exactly_as_before():
    x, _ = count_demo(CELLS[0])
    x2, _ = count_demo(CELLS[1])
    t = mktask([(x, np.where(x == 3, 5, x).astype(np.int8)), (x2, np.where(x2 == 3, 5, x2).astype(np.int8))], x)
    a, b = learner(True).solve(t, 2000, verify=True), learner(False).solve(t, 2000, verify=True)
    assert (a.evals, a.expr, a.verified) == (b.evals, b.expr, b.verified)
