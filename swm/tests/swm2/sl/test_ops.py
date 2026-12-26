"""Self-built operations: labels from effects, rule values, building from failures, revision, and no leak of hidden outputs."""
from types import SimpleNamespace

import numpy as np
import pytest

from swm2.sl import rules as R
from swm2.sl.goals import Goal, goals, label
from swm2.sl.ops import OpsLearner, grow, make_case
from swm2.ws.dsl import PRIMS
from swm2.ws.grid import segment


def scene(rng, n=6, H=14, W=14):
    """Boxes and single cells; returns the grid."""
    x = np.zeros((H, W), dtype=np.int8)
    for _ in range(n):
        h, w = rng.integers(1, 4, 2)
        r, c = rng.integers(0, H - h), rng.integers(0, W - w)
        if not x[max(0, r - 1):r + h + 1, max(0, c - 1):c + w + 1].any():
            x[r:r + h, c:c + w] = rng.integers(1, 5)
    return x


def world(rule, seed, n_sup=7, colour=7):
    """A task: recolour the objects selected by `rule`; demonstrations, supports and a test input."""
    rng, pairs = np.random.default_rng(seed), []
    while len(pairs) < 3 * (n_sup + 1) + 1:
        x = scene(rng)
        V = R.View(x, "cc4")
        s = R.value(rule, V, {})
        if s and s != V.all:
            y = x.copy()
            for i, o in enumerate(V.objs):
                if s >> i & 1:
                    y[o.rows, o.cols] = colour
            pairs.append((x, y))
    d, t = pairs[:3], pairs[-1]
    task = SimpleNamespace(uid=f"w{seed}", demo_in=[a for a, _ in d], demo_out=[b for _, b in d], test_in=[t[0]],
                           alt_demos=[pairs[3 + 3 * i:6 + 3 * i] for i in range(n_sup)])
    return task, t[1]


def test_atoms_agree_with_the_base_language():
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = scene(rng)
        for seg in ("cc4", "mc8"):
            V, ctx = R.View(x, seg), segment(x, seg)
            for n in ("p_largest", "p_inside", "p_hollow", "p_color_unique", "p_top"):
                f = PRIMS[n].fn()
                assert V.atom(n) == sum(1 << i for i, o in enumerate(ctx.objs) if f(o, ctx))


def test_relations_and_extremes():
    x = np.zeros((9, 12), dtype=np.int8)
    x[1:8, 1:8] = 2
    x[2:7, 2:7] = 0
    x[4, 4] = 3                                  # enclosed
    x[4, 10] = 3                                 # outside
    V = R.View(x, "cc4")
    i = {(o.color, o.c0): 1 << k for k, o in enumerate(V.objs)}
    box, inn, out = i[(2, 1)], i[(3, 4)], i[(3, 10)]
    assert R.value(("enclosed", ("p_true",)), V, {}) == inn
    assert R.value(("same_color", ("enclosed", ("p_true",))), V, {}) == out
    assert R.value(("max_size", ("p_true",)), V, {}) == box
    assert R.value(("and", ("not", ("enclosed", ("p_true",))), ("p_cell",)), V, {}) == out
    assert R.value(("r1",), V, {"r1": ("p_cell",)}) == inn | out


def test_labels_name_the_objects_that_were_changed():
    task, _ = world(("max_size", ("p_true",)), 3)
    G, tried = goals(task.demo_in, task.demo_out)
    g = [g for g in G if g.kind == "apply" and g.seg == "cc4" and g.arg == ("a_recolor", ("c7",))][0]
    assert tried > 0
    for x, p, n in zip(task.demo_in, g.pos, g.neg):
        V = R.View(x, "cc4")
        assert p == R.value(("max_size", ("p_true",)), V, {}) and p | n == V.all
    assert label(g, task.demo_in[0], task.demo_in[0]) is None


def test_search_respects_the_budget_and_charges_every_rule():
    V, seen = [R.View(scene(np.random.default_rng(1)), "cc4")], []
    n, stop = R.search(V, R.costs(R.INNATE, {}), {}, 137, lambda e, v, ev: seen.append(ev) and False)
    assert n == 137 and not stop and max(seen) <= 137


def test_grow_separates_and_refuses_contradictions():
    pool = [("a", (0b0011,), 1), ("b", (0b0110,), 1), ("c", (0b1000,), 1)]
    e = grow([0b0010], [0b1101], pool)
    assert e in (("and", "a", "b"), ("and", "b", "a"))
    assert grow([0b1000, 0b10], [0b0111, 0b01], [("a", (0b0111, 0b01), 1)]) == ("not", "a")
    assert grow([0b0001], [0b0010], [("a", (0b0011,), 1)]) is None


HARD = ("or", ("and", ("p_line",), ("not", ("beyond_right", ("p_largest",)))), ("and", ("p_cell",), ("beyond_up", ("p_largest",))))


def test_a_rule_built_from_a_failure_solves_another_task():
    (a, _), (b, truth) = world(HARD, 5), world(HARD, 6, colour=8)
    plain, own = OpsLearner(), OpsLearner(store=True, build=True)
    ca, cb = make_case(a), make_case(b)
    A = own.solve(ca, 300)
    assert not A.solved                                               # out of reach at this budget
    did = own.observe(ca, A)
    assert did.get("how") == "built" and own.build_evals > 0
    plain.observe(ca, plain.solve(ca, 300))
    Z = own.solve(cb, 300)
    assert Z.solved and Z.evals < 60 and (Z.preds[0] == truth).all()
    assert not plain.solve(cb, 300).solved


def test_a_failure_is_tried_again_once_its_part_is_known():
    part = ("and", ("beyond_up", ("p_largest",)), ("not", ("p_rect",)))
    whole = ("or", ("same_rows", part), ("and", ("p_line",), ("p_border",)))
    hard, easy = make_case(world(whole, 41)[0]), make_case(world(part, 42, colour=8)[0])   # scenes on which the part is learned exactly
    got = {}
    for n in (0, 3):
        L = OpsLearner(store=True, build=True, retry=n)
        for c in (hard, easy):
            got[n, c.uid] = L.observe(c, L.solve(c, 200))
        got[n] = L
    assert not got[0, "w41"] and not got[3, "w41"] and got[3, "w42"].get("new")
    assert not got[0].open and len(got[0].ops) == 1                          # without retry the first failure is lost
    assert got[3, "w42"]["retried"] and not got[3].open and any("r1" in R.symbols(o.expr) for o in got[3].ops.values())
    assert got[3].build_evals > got[0].build_evals                            # retrying is charged


def test_random_labels_do_not_yield_the_rule():
    (a, _), (b, _) = world(HARD, 5), world(HARD, 6, colour=8)
    L = OpsLearner(store=True, build=True, permute=1)
    c = make_case(a)
    L.observe(c, L.solve(c, 300))
    assert not L.solve(make_case(b), 300).solved


def test_revision_replaces_a_rule_only_if_the_old_evidence_still_holds():
    from swm2.sl.ops import Op
    old, wide = ("p_cell",), ("or", ("r1",), ("p_line",))
    x = np.zeros((6, 6), dtype=np.int8)
    x[0, 0] = 1
    x[3:5, 3:5] = 2
    V = R.View(x, "cc4")
    keeps = [(x, (V.atom("p_cell"), 0b11 & ~V.atom("p_cell")))]
    c = make_case(world(("p_line",), 9)[0])
    for ep, revised in ((keeps, True), ([(x, (0b11, 0))], False)):       # second case: the new rule does not explain the old pairs
        L = OpsLearner(store=True, build=True)
        L.F.append(c.feats)
        L.ops["r1"] = Op("r1", old, "t0", "solved", [("cc4", ep)])
        L.ops["r2"] = Op("r2", ("not", ("r1",)), "t0", "solved", [])
        r = L._adopt(wide, c, "built", ("cc4", keeps))
        assert ("revised" in r) == revised
        assert L.ops["r1"].expr == (("or", ("p_cell",), ("p_line",)) if revised else old)
        assert R.expand(("r2",), L.names) == ("not", ("p_cell",))        # what was built on the old version keeps its meaning


def test_learning_never_sees_the_test_output_and_untrained_never_learns():
    t, _ = world(HARD, 5)
    c = make_case(t)
    assert not hasattr(c, "test_out")
    L = OpsLearner(count_a=None, store=True, build=True)
    L.observe(c, L.solve(c, 200))
    assert not L.ops and not L.mem
