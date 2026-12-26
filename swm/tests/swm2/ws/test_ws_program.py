"""Tests for expressions, the PCFG and the bottom-up enumerator."""
import numpy as np

from swm2.ws import dsl
from swm2.ws.program import Grammar, Registry, context_heuristic, enumerate_programs, parse, run, size, to_str


def G(rows):
    return np.array(rows, dtype=np.int8)


def rand_grid(rng, h, w, k=4):
    g = np.zeros((h, w), dtype=np.int8)
    for _ in range(k):
        r, c = rng.integers(h - 2), rng.integers(w - 2)
        g[r:r + rng.integers(1, 3), c:c + rng.integers(1, 3)] = rng.integers(1, 9)
    return g


def make_task(prog, n=4, seed=0, reg=None):
    reg = reg or Registry()
    rng = np.random.default_rng(seed)
    e = parse(prog)
    ins, outs = [], []
    while len(ins) < n:
        x = rand_grid(rng, int(rng.integers(6, 10)), int(rng.integers(6, 10)))
        try:
            y = run(e, x, reg)
        except Exception:
            continue
        if not (y.shape == x.shape and (y == x).all()):
            ins.append(x)
            outs.append(y)
    return ins[:3], outs[:3], ins[3:], outs[3:]


def test_parse_roundtrip():
    s = "(apply x s_cc8 (p_size_lt i2) a_delete)"
    e = parse(s)
    assert to_str(e) == s and size(e) == 6
    assert parse("x") == ("x",)


def test_grammar_normalised():
    g = Grammar(Registry(), dict(dsl.INNATE_LOGW))
    prods = g.productions({0, 1, 2})
    for t, lst in prods.items():
        z = sum(np.exp(lp) for _, _, lp in lst)
        assert abs(z - 1) < 1e-9, t
    lits = [n for n, _, _ in prods["C"] if dsl.is_color_lit(n)]
    assert sorted(lits) == ["c0", "c1", "c2"]


def test_heuristic_children_before_parents():
    import math
    g = Grammar(Registry(), dict(dsl.INNATE_LOGW))
    plist = []
    for t, lst in g.productions({0, 1}).items():
        for n, a, lp in lst:
            plist.append((t, n, a, max(1, int(round(-lp / math.log(2) * 2))), lp, None))
    h = context_heuristic(plist)
    assert h["G"] == 0
    assert all(0 <= h[t] < 10 ** 6 for t in dsl.TYPES)
    minc = {t: 10 ** 9 for t in dsl.TYPES}
    for _ in range(20):
        for t, n, args, pc, lp, _ in plist:
            minc[t] = min(minc[t], pc + sum(minc[a] for a in args))
    # defining inequality => a child (own cost ci) is scheduled at ci + h[child] <= c_parent - 1 + h[parent]
    for t, n, args, pc, lp, _ in plist:
        for j, a in enumerate(args):
            others = sum(minc[b] for k, b in enumerate(args) if k != j)
            assert h[a] <= pc - 1 + h[t] + others


def _solve(prog, budget=20000, seed=0):
    din, dout, tin, tout = make_task(prog, seed=seed)
    g = Grammar(Registry(), dict(dsl.INNATE_LOGW))
    res = enumerate_programs(din, dout, tin, g, budget)
    return res, tout


def test_enumerator_finds_one_step():
    res, tout = _solve("(flip_lr x)", 2000)
    assert res.found and res.first_evals is not None
    best = res.found[0]
    assert all((p == o).all() for p, o in zip(best.preds, tout))


def test_enumerator_finds_two_step():
    res, tout = _solve("(rot90 (recolor x c3 c7))", 60000, seed=1)
    assert res.found
    assert any(all(p is not None and p.shape == o.shape and (p == o).all() for p, o in zip(f.preds, tout))
               for f in res.found)


def test_enumerator_finds_object_program():
    res, tout = _solve("(apply x s_cc4 p_largest (a_recolor c1))", 60000, seed=2)
    assert res.found
    assert any(all(p is not None and p.shape == o.shape and (p == o).all() for p, o in zip(f.preds, tout))
               for f in res.found)


def test_enumerator_three_step_and_budget_respected():
    res, tout = _solve("(flip_ud (keep x s_cc8 p_largest))", 30000, seed=3)
    assert res.evals <= 30000
    assert res.found
    for f in res.found:
        assert f.lp < 0 and f.evals <= res.evals
    # consistent programs are distinct on the test inputs
    keys = {b"".join((p.tobytes() + bytes(p.shape)) if p is not None else b"-" for p in f.preds) for f in res.found}
    assert len(keys) == len(res.found)


def test_observational_equivalence_prunes():
    din, dout, tin, _ = make_task("(flip_lr x)", seed=5)
    g = Grammar(Registry(), dict(dsl.INNATE_LOGW))
    res = enumerate_programs(din, dout, tin, g, 3000)
    # rot180(rot180 x) == x, flip twice == x: no duplicate grid values survive in the bank
    assert res.bank_sizes["G"] < 3000
