"""crucible6.formal.gen (FG foundations, N9) and crucible6.formal.provers (trivial / reference provers, 5.7)."""
from __future__ import annotations

import numpy as np
import pytest

from crucible6 import rng as crng
from crucible6.formal import gen, rand
from crucible6.formal.kernel import PROVABLE, Budget, Foundation, verify
from crucible6.formal.logic import Grammar, node_theorem
from crucible6.formal.provers import Saturation, derive, materialize, reference_theorems
from formal_helpers import empty, f0fd, f0_valid

SEEDS = range(9_910_000, 9_910_006)          # development seeds (>= 9,000,000: never E8 seeds)


def test_rand_matches_crucible6_rng():
    for seed, tick, stream, idx in [(0, 0, 6, 0), (12345, 3, 6, 7), (2**32 - 1, 2**40 + 5, 6, 2**32 - 1),
                                    (9_910_000, 1, 6, 123456)]:
        want = int(crng.hash4(np, np.uint32(seed & 0xFFFFFFFF), np.int64(tick), stream, np.uint32(idx)))
        assert rand.hash4(seed, tick, stream, idx) == want
    assert rand.STREAM_FORMAL not in (crng.STREAM_ORDER, crng.STREAM_GEN, crng.STREAM_INIT, crng.STREAM_ENV,
                                      crng.STREAM_LEARNER)


@pytest.mark.parametrize("seed", SEEDS)
def test_generated_foundation_sound_and_deterministic(seed):
    G = gen.foundation(seed)
    assert G.scope == "generated-theory mathematics"
    assert gen.foundation(seed).foundation.hash == G.foundation.hash
    fd, g = G.foundation, Grammar(G.foundation)
    assert Foundation(fd.text).hash == fd.hash
    # every unconditional axiom is true in the drawn model; every Horn rule is a valid implication there
    for ax in fd.axioms:
        if ax.stmt[0] == PROVABLE and not ax.ehyps:
            assert gen.model_holds(g, G.model, ax.stmt)
    # x = y (distinct variables) is not derivable: false in the model, and not found by the trivial prover
    for s in range(G.meta["n_sorts"]):
        a, b = gen._vars(s, 2)
        assert not gen.model_holds(g, G.model, (PROVABLE, a, "=", b))
    assert G.meta["admission"]["x_eq_y_trivial"] == []


def test_different_seeds_differ():
    hashes = {gen.foundation(s, admit=False).foundation.hash for s in SEEDS}
    assert len(hashes) == len(SEEDS)


def test_saturation_cost_accounting_matches_kernel_f0():
    fd = f0fd()
    sat = Saturation(fd, 400)
    assert sat.complete and len(sat.items) >= 30
    costs = [it.cost for it in sat.items]
    assert costs == sorted(costs)                                     # breadth-first by kernel cost
    for it in sat.items:
        t = node_theorem(sat.g, sat.rule_by_label, materialize(it, {}))
        v = verify(fd, empty(fd), t)
        assert v.accepted and v.steps == it.cost
        assert f0_valid(t.stmt)
    # identity: trivial at its cheapest proof cost (272) but not below
    s300 = Saturation(fd, 300)
    got = s300.find(("|-", "(", "ph", "->", "ph", ")"))
    assert got is not None and got[0] == 272
    assert Saturation(fd, 271).find(("|-", "(", "ph", "->", "ph", ")")) is None
    # an instance proof costs what the profile predicts
    got = s300.find(("|-", "(", "(", "f", "x", ")", "->", "(", "f", "x", ")", ")"))
    assert got is None or verify(fd, empty(fd), got[1]).steps == got[0]
    got = sat.find(("|-", "(", "ch", "->", "(", "(", "ph", "->", "ps", ")", "->", "ch", ")", ")"))
    assert got is not None and verify(fd, empty(fd), got[1], Budget(steps=got[0])).accepted


@pytest.mark.parametrize("seed", list(SEEDS)[:3])
def test_saturation_and_reference_on_fg(seed):
    G = gen.foundation(seed)
    fd, g = G.foundation, Grammar(G.foundation)
    sat = Saturation(fd, 150)
    for it in sat.items:
        t = node_theorem(sat.g, sat.rule_by_label, materialize(it, {}))
        v = verify(fd, empty(fd), t)
        assert v.accepted and v.steps == it.cost
        assert gen.model_holds(g, G.model, t.stmt)
    refs = reference_theorems(fd, seed, 6, 150, sat=sat)
    assert len(refs) >= 3
    for t, steps in refs:
        assert steps > 150 and sat.find(t.stmt) is None
        assert gen.model_holds(g, G.model, t.stmt)
    assert [t for t, _ in refs] == [t for t, _ in reference_theorems(fd, seed, 6, 150, sat=Saturation(fd, 150))]


def test_derive_items_are_kernel_valid_with_exact_costs():
    G = gen.foundation(SEEDS[0])
    fd = G.foundation
    e = derive(fd, 1, 300, 4000)
    assert len(e.items) > 20
    for it in e.items:
        t = node_theorem(e.g, e.rule_by_label, materialize(it, {}))
        v = verify(fd, empty(fd), t)
        assert v.accepted and v.steps == it.cost, (v, it.cost)


def test_model_holds_fast_equals_reference_definition():
    """gen.model_holds (broadcast tables) agrees with the assignment-by-assignment definition."""
    n = 0
    for seed in (SEEDS[0], SEEDS[2]):
        G = gen.foundation(seed)
        g = Grammar(G.foundation)
        e = derive(G.foundation, 5, 150, 3000)
        for it in e.items:
            st = g.stmt(it.stmt)
            if len({s for s in st if s in G.foundation.var_index}) > 4:
                continue
            for cand in (st, tuple("a1" if s == "a0" else s for s in st)):
                if g.parse_stmt(cand) is not None:
                    assert gen.model_holds(g, G.model, cand) == gen.model_holds_slow(g, G.model, cand)
                    n += 1
    assert n >= 50


def _mutants(toks, r):
    """The statement and a few corrupted variants (dropped, duplicated, swapped tokens)."""
    out = [toks]
    for _ in range(6):
        if len(toks) < 2:
            break
        i, j = int(r.integers(len(toks))), int(r.integers(len(toks)))
        out += [toks[:i] + toks[i + 1:], toks[:i] + (toks[i],) + toks[i:],
                tuple(toks[j] if k == i else toks[i] if k == j else s for k, s in enumerate(toks))]
    return out


def test_linear_oracle_parsers_equal_grammar_parse():
    """gen.parse_fg and f0.parse_f0 (the semantic oracle's linear-time parsers, R2 N12) return exactly what
    logic.Grammar.parse returns, on derived statements and corrupted variants."""
    from crucible6.formal import f0
    r = np.random.default_rng(0)
    n = 0
    for seed in (SEEDS[0], SEEDS[1], SEEDS[3]):
        G = gen.foundation(seed)
        g = Grammar(G.foundation)
        for it in derive(G.foundation, 5, 150, 3000).items[:60]:
            for m in _mutants(g.stmt(it.stmt)[1:], r):
                for tc in ("wff", *sorted(set(G.foundation.sort.values()) - {"wff"})):
                    assert gen.parse_fg(g, tc, m) == g.parse(tc, m), (seed, tc, m)
                    n += 1
    fd = f0.load_f0()
    g0 = Grammar(fd)
    _items, reg = f0.corpus()
    for e in reg.entries[:150]:
        for m in _mutants(e.stmt[1:], r):
            for tc in ("wff", "term"):
                assert f0.parse_f0(tc, m) == g0.parse(tc, m), (tc, m)
                n += 1
    assert n >= 2000
