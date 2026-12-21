"""The generalised search equals L1's enumerator on the base language; macros are charged for what they execute."""
import numpy as np

from swm2.sl.enum import Language, search
from swm2.ws import dsl
from swm2.ws.program import Grammar, Registry, enumerate_programs, parse, run


def _task(prog, seed):
    rng = np.random.default_rng(seed)
    e, reg, xs = parse(prog), Registry(), []
    while len(xs) < 6:
        g = np.zeros((int(rng.integers(5, 9)), int(rng.integers(5, 9))), dtype=np.int8)
        for _ in range(4):
            r, c = int(rng.integers(g.shape[0] - 1)), int(rng.integers(g.shape[1] - 1))
            g[r:r + int(rng.integers(1, 3)), c:c + int(rng.integers(1, 3))] = int(rng.integers(1, 5))
        try:
            run(e, g, reg)
        except Exception:
            continue
        xs.append(g)
    return xs[:3], [run(e, x, reg) for x in xs[:3]], xs[3:]


def test_identical_to_l1_enumerator_on_the_base_language():
    for k, p in enumerate(("(apply x s_cc4 p_largest a_delete)", "(rot90 (gravity x d_down))", "(map_fg x c3)")):
        xi, yo, xt = _task(p, k)
        a = enumerate_programs(xi, yo, xt, Grammar(Registry(), dict(dsl.INNATE_LOGW)), 3000)
        b = search(xi, yo, xt, Language(), 3000)
        assert (a.evals, a.first_evals, a.levels, a.bank_sizes) == (b.evals, b.first_evals, b.levels, b.bank_sizes)
        assert [(f.text, f.lp, f.evals, f.dup) for f in a.found] == [(f.text, f.lp, f.evals, f.dup) for f in b.found]


def test_macro_is_cheaper_to_find_but_charged_per_operation_and_expands():
    xi, yo, xt = _task("(rot90 (gravity x d_down))", 1)
    plain = search(xi, yo, xt, Language(), 5000, accept=lambda e, p: True)
    L = Language()
    L.add_macro("m0", ("G", "D"), "G", parse("(rot90 (gravity $0 $1))"), 2.0)
    assert L.charge["m0"] == 2
    r = search(xi, yo, xt, L, 5000, accept=lambda e, p: True)
    assert r.accepted is not None and r.evals < plain.evals
    e = L.expand(r.found[r.accepted].expr)
    assert "m0" not in str(e)
    assert all(np.array_equal(Language().run(e, x), y) for x, y in zip(xi, yo))
    assert "m0" not in dsl.PRIMS                       # the global table is never touched


def test_accept_stops_and_budget_is_respected():
    xi, yo, xt = _task("(map_fg x c3)", 2)
    r = search(xi, yo, xt, Language(), 5000, accept=lambda e, p: True)
    assert r.accepted == 0 and r.evals == r.first_evals < 5000
    r = search(xi, yo, xt, Language(), 700)
    assert 700 <= r.evals <= 701
