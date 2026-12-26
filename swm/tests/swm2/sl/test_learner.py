"""Store, solver and update rule: empty-store identity, binding, macros, revision with provenance, isolation."""
import copy

import numpy as np

from swm2.sl.enum import Language, search
from swm2.sl.learner import StructureLearner, apply_success, useful_fragments
from swm2.sl.solver import SolverConfig
from swm2.sl.store import Store, color_roles
from swm2.sl.templates import abstract
from swm2.ws import dsl
from swm2.ws.data import Task
from swm2.ws.features import task_features
from swm2.ws.program import Registry, names, parse, run


def grid(rng, k=5):
    g = np.zeros((int(rng.integers(6, 10)), int(rng.integers(6, 10))), dtype=np.int8)
    for _ in range(k):
        r, c = int(rng.integers(g.shape[0] - 2)), int(rng.integers(g.shape[1] - 2))
        g[r:r + int(rng.integers(1, 3)), c:c + int(rng.integers(1, 3))] = int(rng.integers(1, 6))
    return g


def make(prog, seed, uid=None):
    rng, e, reg, pairs = np.random.default_rng(seed), parse(prog), Registry(), []
    while len(pairs) < 12:
        x = grid(rng)
        try:
            y = run(e, x, reg)
        except Exception:
            continue
        if y.shape != x.shape or (y != x).any():
            pairs.append((x, y))
    t = Task(uid or f"t{seed}", [a for a, _ in pairs[:3]], [b for _, b in pairs[:3]], [a for a, _ in pairs[9:]],
             [pairs[3:6], pairs[6:9]])
    return t, [b for _, b in pairs[9:]]


def test_empty_store_is_exactly_the_base_search():
    t, _ = make("(map_fg (rot90 x) c3)", 1)
    A = StructureLearner().solve(t, 4000)
    r = search(t.demo_in, t.demo_out, t.test_in, Language(), 4000, colors=t.colors(), accept=lambda e, p: True)
    assert A.evals == r.evals and A.expr == r.found[0].expr and A.source == "base" and A.spent["template"] == 0


def write(L, prog, seed, action):
    """Put a verified program into the store the way `observe` does, without paying for a search."""
    t, _ = make(prog, seed)
    f = task_features(t.demo_in, t.demo_out)
    apply_success(L.store, action, parse(prog), t.uid, f, color_roles(t), {"source": "test"})
    L.F.append(f)


def test_learns_an_ordered_template_and_rebinds_its_constants_cheaply():
    L = StructureLearner(SolverConfig(macro_share=0.0))
    t, _ = make("(map_fg (rot90 x) c3)", 2)
    A = L.solve(t, 6000, verify=True)
    assert A.verified and A.source == "base"
    L.observe(t, A)
    assert len(L.store) == 1 and L.store.items[0].support == [t.uid]
    q, outs = make("(map_fg (rot90 x) c5)", 3)
    B = L.solve(q, 6000)
    assert B.source == "template" and B.evals < A.evals / 5
    assert all(np.array_equal(p, o) for p, o in zip(B.preds, outs))


def test_order_decides_which_stored_program_fits():
    """Both orders have the same operation counts; the store separates them and picks the right one."""
    L = StructureLearner(SolverConfig(macro_share=0.0))
    write(L, "(rot90 (gravity x d_down))", 4, "template")
    write(L, "(gravity (rot90 x) d_down)", 5, "template")
    for p, s in (("(rot90 (gravity x d_left))", 6), ("(gravity (rot90 x) d_left)", 7)):
        q, outs = make(p, s)
        B = L.solve(q, 200)
        assert B.source == "template" and all(np.array_equal(a, o) for a, o in zip(B.preds, outs))


def test_fragments_help_inside_a_larger_program_without_solving_a_task_alone():
    fr = [t for t, _ in useful_fragments(parse("(rot90 (gravity (map_fg x c3) d_down))"))]
    assert parse("(rot90 (gravity ?G ?D0))") in fr
    L = StructureLearner(SolverConfig(tpl_share=0.0, macro_share=0.9))
    write(L, "(rot90 (gravity (map_fg x c3) d_down))", 4, "fragments")
    write(L, "(rot90 (gravity (flip_lr x) d_left))", 5, "fragments")
    q, _ = make("(rot90 (gravity (sym_lr x) d_up))", 6)
    base = StructureLearner().solve(q, 4000, verify=True)
    B = L.solve(q, 4000, verify=True)
    assert not base.verified and B.verified and B.source == "macro"
    assert not any(n[0] == "m" and n[1:].isdigit() for n in names(B.expr))         # expressed in the base language


def test_revision_specialises_retires_and_restores_with_provenance():
    S = Store()
    t, b = abstract(parse("(map_fg x c3)"))
    f0, f1, bad = np.zeros(4), np.array([0.1, 0, 0, 0]), np.array([0, 5.0, 0, 0])
    h = S.add("template", t, b, "a", f0, {"c3": {"added"}})
    S.add("template", t, b, "b", f1, {"c3": {"added"}})
    assert h.status == "active" and len(S) == 1 and h.roles["?C0"]["added"] == 2
    S.conflict(h, "z", bad)
    assert S.specialize(h) and h.version == 1 and not h.applies(bad) and h.applies(f0) and h.applies(f1)
    S.relax(h, np.array([0, 5.0, 0, 0]))
    assert h.applies(bad) and h.version == 2
    S.retire(h, "test")
    assert S.active() == [] and h.support == ["a", "b"] and h.counter == ["z"]     # knowledge and provenance kept
    S.add("template", t, b, "c", f0, {})
    assert h.status == "probation" and [l["what"] for l in S.log] == ["create", "promote", "counterexample", "specialize",
                                                                       "relax", "retire", "restore"]


def test_roles_order_slot_values_and_no_global_state_changes():
    before = dict(dsl.PRIMS)
    t, _ = make("(map_fg x c7)", 9)
    assert "added" in color_roles(t)["c7"]
    L = StructureLearner()
    L.observe(t, L.solve(t, 5000, verify=True))
    snap = copy.deepcopy(L.store)
    L.solve(make("(map_fg x c8)", 10)[0], 500)
    assert [h.tree for h in snap.items] == [h.tree for h in L.store.items] and dsl.PRIMS == before


def test_generalisation_makes_a_typed_hole_and_promotes_only_on_an_independent_task():
    L = StructureLearner(SolverConfig(macro_share=0.0))
    write(L, "(apply x s_cc8 p_largest a_delete)", 20, "generalize")
    write(L, "(apply x s_cc8 p_smallest a_delete)", 21, "generalize")
    par = [h for h in L.store.items if h.values]
    assert len(par) == 1 and par[0].tree == parse("(apply x s_cc8 ?P0 a_delete)") and par[0].status == "probation"
    assert set(par[0].proposers) == {"t20", "t21"} and par[0].support == []
    q, _ = make("(apply x s_cc8 p_top a_delete)", 22)                      # a predicate never stored
    A = L.solve(q, 300, verify=True)
    assert A.verified and A.source == "template" and A.hid == par[0].hid
    L.observe(q, A)
    assert par[0].status == "active" and par[0].support == ["t22"]
    assert "generalize" in [l["what"] for l in L.store.log] and L.store.log[-1]["what"] in ("promote", "create")


def test_lgg_shares_equal_differences_and_refuses_grid_holes():
    from swm2.sl.templates import lgg
    ty = {n: p.ret for n, p in dsl.PRIMS.items()}
    t, holes = lgg(parse("(overlay (keep x s_cc4 p_top) (crop_sel x s_cc4 p_top))"),
                   parse("(overlay (keep x s_cc4 p_left) (crop_sel x s_cc4 p_left))"), ty)
    assert t == parse("(overlay (keep x s_cc4 ?P0) (crop_sel x s_cc4 ?P0))") and len(holes) == 1
    assert lgg(parse("(rot90 (flip_lr x))"), parse("(rot90 (flip_ud x))"), ty) is None


def test_cached_base_search_replays_exactly_for_every_smaller_budget():
    from swm2.sl.solver import base_record
    for p, s in (("(map_fg (rot90 x) c3)", 30), ("(flip_lr x)", 31), ("(rot90 (gravity (map_fg x c3) d_down))", 32)):
        t, _ = make(p, s)
        rec = base_record(t, Language(), 4000)
        for B in (60, 500, 2500, 4000):
            for verify in (True, False):
                a, b = StructureLearner(), StructureLearner()
                b.solver.cache = {t.uid: rec}
                x, y = a.solve(t, B, verify), b.solve(t, B, verify)
                assert (x.expr, x.verified, x.evals, x.source) == (y.expr, y.verified, y.evals, y.source)


def test_solver_keeps_the_store_it_was_given_even_when_empty():
    L = StructureLearner()
    assert L.solver.store is L.store


def test_a_cache_entry_from_another_task_is_refused():
    import pytest
    from swm2.sl.solver import base_record
    a, _ = make("(flip_lr x)", 40, uid="same")
    b, _ = make("(rot180 (map_fg x c3))", 41, uid="same")                 # colliding identifier
    L = StructureLearner()
    L.solver.cache = {"same": base_record(a, Language(), 500)}
    assert L.solve(a, 500, verify=True).verified
    with pytest.raises(RuntimeError, match="does not fit"):
        L.solve(b, 500, verify=True)


def test_constants_stay_fixed_until_a_supporting_task_disagrees():
    S = Store()
    for uid, c, d in (("a", "c3", "d_up"), ("b", "c5", "d_up")):
        t, b = abstract(parse(f"(gravity (map_fg x {c}) {d})"))
        h = S.add("template", t, b, uid, np.zeros(3), {})
    assert S.settled(h) == {"?D0": "d_up"}                                 # colour varied, direction never did
    t, b = abstract(parse("(gravity (map_fg x c3) d_left)"))
    S.add("template", t, b, "c", np.zeros(3), {})
    assert S.settled(h) == {}                                              # new evidence reopens the slot
