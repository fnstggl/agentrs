"""Edge-cost search: same search without evidence, proper probabilities, and earlier discovery of known relations."""
import numpy as np

from swm2.sl.context import ROOT, EdgeCounts, edge_costs, edges, search_edges
from swm2.sl.enum import Language, search
from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.solver import SolverConfig
from swm2.sl.substrate import rich_language, substrate_language
from swm2.ws.program import SCALE, parse, to_str
from test_learner import make

RELATED = "(gravity (map_fg (flip_lr x) c3) d_up)"


def test_without_evidence_it_is_the_operation_search():
    for prog, seed in (("(gravity (flip_lr x) d_up)", 81), ("(map_fg (rot90 x) c5)", 82), ("(flip_ud (gravity x d_left))", 83)):
        t, _ = make(prog, seed)
        for lang in (Language, substrate_language):
            a = search(t.demo_in, t.demo_out, t.test_in, lang(), 3000, colors=t.colors())
            b = search_edges(t.demo_in, t.demo_out, t.test_in, lang(), 3000, None, colors=t.colors())
            assert b.evals == a.evals and abs(b.levels - a.levels) <= 1
            fa, fb = (sorted(to_str(f.expr) for f in r.found[:3]) for r in (a, b))
            assert bool(fa) == bool(fb)
            if fa:
                assert abs(a.first_evals - b.first_evals) <= 0.35 * max(a.first_evals, b.first_evals) + 20


def test_costs_are_probabilities_in_every_slot_and_follow_the_evidence():
    ev = EdgeCounts()
    for _ in range(4):
        ev.add(edges(parse(RELATED)))
    prods, cost = edge_costs(rich_language(), {0, 1, 3}, ev)
    for ctx, t in ((ROOT, "G"), (("gravity", 0), "G"), (("map_fg", 1), "C"), (("rot90", 0), "G")):
        assert abs(sum(2 ** (-c / SCALE) for c in cost(ctx, t).values()) - 1) < 0.25          # integer rounding of many small terms
    inside, elsewhere = cost(("gravity", 0), "G"), cost(("rot90", 0), "G")
    assert inside["map_fg"] < elsewhere["map_fg"] and inside["rot90"] > elsewhere["rot90"]


def test_a_known_relation_is_found_earlier():
    t, _ = make(RELATED, 84)
    ev = EdgeCounts()
    ev.add(edges(parse("(gravity (map_fg (flip_lr x) c5) d_left)")), 2.0)
    lang = Language()
    ok = lambda e, _p: True
    counts = {}
    for _, n in edges(parse("(gravity (map_fg (flip_lr x) c5) d_left)")):
        counts[n] = counts.get(n, 0) + 2.0
    lang.adapt(counts)
    a = search(t.demo_in, t.demo_out, t.test_in, lang, 20000, colors=t.colors(), accept=ok)
    b = search_edges(t.demo_in, t.demo_out, t.test_in, lang, 20000, ev, colors=t.colors(), accept=ok)
    assert b.first_evals is not None and (a.first_evals is None or b.first_evals < a.first_evals)


def test_the_learner_uses_its_own_edges_and_the_control_keeps_the_counts():
    for mode in ("true", "broken"):
        L = StructureLearner(SolverConfig(tpl_share=0.0, macro_share=0.0), Policy("ignore"), count_read=True, lang=rich_language, edge_read=mode)
        L.solver.two_queues = (Language, substrate_language)
        for i, c in enumerate(("c3", "c5", "c7")):
            t, _ = make(f"(map_fg (flip_lr x) {c})", 90 + i, uid=str(i))
            A = L.solve(t, 8000, verify=True)
            assert A.evals <= 8000
            L.observe(t, A)
        assert L.edge_mem and len(L.edge_mem) == len(L.progs)
        for (_, es), (_, c) in zip(L.edge_mem, L.progs):
            assert len(es) == sum(c.values())


def test_the_reading_rule_can_be_replaced_and_restored():
    L = StructureLearner(SolverConfig(tpl_share=0.0, macro_share=0.0), Policy("ignore"), count_read=True, lang=rich_language, edge_read="true")
    rng = np.random.default_rng(0)
    for i, p in enumerate(("(rot90 x)", "(flip_lr x)", "(gravity x d_up)")):
        f = rng.random(51)
        L.F.append(f)
        L.progs.append((f, {n: 1 for _, n in edges(parse(p))}))
        L._remember_edges(f, parse(p))
    f = L.F[0] + 0.01
    old = (L._counts(f), {c: dict(v) for c, v in L._edges(f).c.items()})
    L.set_rule({"lt": np.log(0.25), "la": np.log(2.0), "le": 0.0, "lr": -np.inf, "s": np.zeros(51)})
    assert L._counts(f) == old[0] and {c: dict(v) for c, v in L._edges(f).c.items()} == old[1]
    L.set_rule({"lt": 0.0, "la": 0.5, "le": -1.0, "lr": np.log(0.5), "s": np.full(51, -50.0)})      # irrelevant features, only recency
    w = L._weights(f, L.progs)
    assert np.allclose(w, np.exp(-0.5 * np.array([2, 1, 0]))) and L.solver.edge_a == np.exp(-1.0) and L.solver.count_a == np.exp(0.5)
    L.set_rule(None)
    assert L._counts(f) == old[0] and (L.solver.count_a, L.solver.edge_a) == (2.0, 1.0)


def test_a_cheaper_equivalent_takes_the_place_of_the_first_program():
    """(flip_lr (flip_ud x)) equals (rot180 x). Evidence says flip_lr goes inside gravity, so that form must be used there."""
    ev = EdgeCounts()
    ev.add([(ROOT, "gravity"), (("gravity", 0), "flip_lr"), (("flip_lr", 0), "flip_ud"), (("flip_ud", 0), "x"), (("gravity", 1), "d_up")], 200.0)
    t, _ = make("(gravity (rot180 x) d_up)", 85)
    got = {}
    for al in (False, True):
        seen = []
        r = search_edges(t.demo_in, t.demo_out, t.test_in, Language(), 4000, ev, colors=t.colors(), accept=lambda e, _p: True, aliases=al)
        got[al] = r
    assert got[True].first_evals is not None and got[True].first_evals <= (got[False].first_evals or 10 ** 9)
    assert to_str(got[True].found[0].expr) == "(gravity (flip_lr (flip_ud x)) d_up)"


def test_aliases_change_nothing_without_evidence():
    t, _ = make("(gravity (flip_lr x) d_up)", 86)
    a, b = (search_edges(t.demo_in, t.demo_out, t.test_in, Language(), 3000, None, colors=t.colors(), aliases=al) for al in (False, True))
    assert (a.evals, a.first_evals, a.levels) == (b.evals, b.first_evals, b.levels) and [f.expr for f in a.found] == [f.expr for f in b.found]
