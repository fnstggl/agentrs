"""The richer substrate: semantics, isolation from the base DSL, and reach the base language does not have."""
import numpy as np

from swm2.sl.enum import search
from swm2.sl.substrate import EXTRA, rich_language
from swm2.ws import dsl
from swm2.ws.program import parse


def test_sort_and_arrange_keeps_span_and_gaps():
    g = np.zeros((4, 14), dtype=np.int8)
    g[0:3, 1:4] = 2                      # size 9
    g[2, 5] = 3                          # size 1
    g[1:3, 8:10] = 4                     # size 4
    L = rich_language()
    out = L.run(parse("(arrange (l_sort (l_objs x s_cc8 p_true) k_size) d_right)"), g)
    assert out[2, 1] == 3 and (out[1:3, 3:5] == 4).all() and (out[0:3, 7:10] == 2).all() and (out > 0).sum() == 14
    rev = L.run(parse("(arrange (l_sort (l_objs x s_cc8 p_true) k_size) d_left)"), g)
    assert (rev[0:3, 1:4] == 2).all() and (rev[1:3, 5:7] == 4).all() and rev[2, 9] == 3


def test_masks_compose_into_operations_the_base_dsl_lacks():
    g = np.zeros((7, 8), dtype=np.int8)
    g[1:6, 1:6] = 5
    L = rich_language()
    corners = L.run(parse("(erase x (m_few (m_objs x s_cc4 p_true) i2))"), g)
    assert corners[1, 1] == corners[1, 5] == corners[5, 1] == corners[5, 5] == 0 and (corners > 0).sum() == 21
    eroded = L.run(parse("(erase x (m_few (m_objs x s_cc4 p_true) i3))"), g)
    assert (eroded[2:5, 2:5] == 5).all() and (eroded > 0).sum() == 9
    stripes = L.run(parse("(paint x (m_alt x s_cc4 p_true d_up) c3)"), g)
    assert (stripes[[1, 3, 5], 1:6] == 3).all() and (stripes[[2, 4], 1:6] == 5).all()


def test_pack_and_isolation():
    g = np.zeros((6, 9), dtype=np.int8)
    g[4, 1:3], g[0:2, 6] = 1, 2
    out = rich_language().run(parse("(pack (l_sort (l_objs x s_cc8 p_true) k_width) d_down d_right)"), g)
    assert (out[0:2, 8] == 2).all() and (out[2, 7:9] == 1).all() and (out > 0).sum() == 4
    assert not set(EXTRA) & set(dsl.PRIMS) and "M" not in dsl.TYPES


def test_the_generic_search_finds_a_mask_program():
    rng, xs = np.random.default_rng(0), []
    for _ in range(4):
        g = np.zeros((9, 10), dtype=np.int8)
        r, c = int(rng.integers(1, 3)), int(rng.integers(1, 4))
        g[r:r + int(rng.integers(3, 6)), c:c + int(rng.integers(3, 6))] = int(rng.integers(1, 8))
        xs.append(g)
    L = rich_language()
    ys = [L.run(parse("(erase x (m_few (m_objs x s_cc4 p_true) i2))"), x) for x in xs]
    r = search(xs[:3], ys[:3], xs[3:], L, 20000, accept=lambda e, p: np.array_equal(p[0], ys[3]))
    assert r.accepted is not None


def test_two_queues_share_one_budget_exactly():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/swm3/phase8"))
    from p8_base import interleave
    a = {"budget": 100, "found": [(10, "x1", False), (40, "x2", True)]}
    b = {"budget": 200, "found": [(15, "y1", True), (20, "y2", False)]}
    r = interleave(a, b, 1000)
    assert r["budget"] == 200 and r["found"] == [(20, "x1", False), (30, "y1", True)]


def test_substrate_queue_has_no_base_grid_operations():
    from swm2.sl.substrate import SUB_G, substrate_language
    L = substrate_language()
    assert {n for n, p in L.prims.items() if p.ret == "G"} == set(SUB_G)
    assert "arrange" not in dsl.PRIMS


def test_uncached_two_queue_search_equals_the_interleaved_cache_and_counts_adapt_both_languages():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/swm3/phase8"))
    from p8_base import interleave
    from swm2.sl.enum import Language
    from swm2.sl.learner import Policy, StructureLearner
    from swm2.sl.solver import SolverConfig, base_record
    from swm2.sl.substrate import substrate_language
    from test_learner import make
    for p, s in (("(map_fg (rot90 x) c3)", 50), ("(flip_lr x)", 51)):
        t, _ = make(p, s)
        a = StructureLearner(SolverConfig(tpl_share=0, macro_share=0), Policy("ignore"), lang=rich_language)
        b = StructureLearner(SolverConfig(tpl_share=0, macro_share=0), Policy("ignore"), lang=rich_language)
        a.solver.two_queues = (Language, substrate_language)
        b.solver.cache = {t.uid: interleave(base_record(t, Language(), 2000), base_record(t, substrate_language(), 2000), 4000)}
        x, y = a.solve(t, 4000, verify=True), b.solve(t, 4000, verify=True)
        assert (x.expr, x.verified, x.evals) == (y.expr, y.verified, y.evals)
    L = substrate_language()
    before = {n: q for n, _, q in L.productions([0, 1])["K"]}
    L.adapt({"k_width": 5.0})
    after = {n: q for n, _, q in L.productions([0, 1])["K"]}
    assert after["k_width"] > before["k_width"] and after["k_size"] < before["k_size"]
