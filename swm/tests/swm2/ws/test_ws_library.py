"""Tests for library learning by compression."""
import numpy as np

from swm2.ws.library import Library, ProbeSet, anti_unify, count_uses, inline, match, rewrite
from swm2.ws.program import Registry, parse, run, to_str


def G(rows):
    return np.array(rows, dtype=np.int8)


GRIDS = [G([[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 2], [3, 0, 0, 0, 2], [0, 0, 0, 0, 0]]),
         G([[5, 0, 0, 0], [5, 0, 4, 4], [0, 0, 4, 4], [0, 0, 0, 0]]),
         G([[0, 0, 6, 0, 0, 0], [0, 0, 6, 0, 0, 0], [7, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0]])]

CORPUS = [
    ("t1", parse("(flip_lr (apply x s_cc4 p_largest (a_move d_down)))")),
    ("t2", parse("(apply x s_cc4 p_largest (a_move d_up))")),
    ("t3", parse("(rot90 (apply (flip_ud x) s_cc4 p_largest (a_move d_left)))")),
]


def test_anti_unify_and_match():
    reg = Registry()
    a = parse("(apply x s_cc4 p_largest (a_move d_down))")
    b = parse("(apply x s_cc4 p_largest (a_move d_up))")
    pat, holes = anti_unify(a, b, reg)
    assert to_str(pat) == "(apply $0 s_cc4 p_largest (a_move $1))"
    assert holes == ["G", "D"]
    bind = {}
    assert match(pat, parse("(apply (rot90 x) s_cc4 p_largest (a_move d_left))"), bind)
    assert to_str(bind["$0"]) == "(rot90 x)"
    assert count_uses(CORPUS[0][1], pat, 2) == 1


def test_compression_discovers_shared_abstraction_and_rewrites_identically():
    lib = Library()
    reg0 = Registry()
    outs0 = {t: [run(e, g, reg0) for g in GRIDS] for t, e in CORPUS}

    def verify(t, e2, reg):
        return all((run(e2, g, reg) == o).all() for g, o in zip(GRIDS, outs0[t]))

    new = lib.compress(CORPUS, max_new=2, verify=verify, probes=ProbeSet(GRIDS))
    assert new, lib.log
    a = new[0]
    assert to_str(a.body) == "(apply $0 s_cc4 p_largest (a_move $1))"
    assert a.args == ("G", "D") and a.ret == "G"
    assert sorted(a.tasks) == ["t1", "t2", "t3"] and a.uses == 3
    reg = lib.registry()
    rew = lib.rewrite_corpus(CORPUS)
    assert all(a.name in to_str(e) for _, e in rew)
    for (t, e), (_, e2) in zip(CORPUS, rew):
        for g, o in zip(GRIDS, outs0[t]):
            assert (run(e2, g, reg) == o).all()
        assert inline(e2, lib.by_name()) == e
    # versions and rollback
    v = len(lib.versions) - 1
    assert v >= 1
    lib.rollback(0)
    assert lib.items == []


def test_single_task_patterns_not_abstracted():
    lib = Library()
    corpus = [("t1", parse("(apply x s_cc4 p_largest (a_move d_down))")),
              ("t1b", parse("(flip_lr x)"))]
    new = lib.compress(corpus, max_new=2)
    assert new == []


def test_probe_alias_recorded_not_merged_silently():
    lib = Library()
    corpus = [(f"t{i}", parse(f"(apply x s_cc4 p_largest (a_move {d}))"))
              for i, d in enumerate(["d_down", "d_up", "d_left", "d_right"])]
    lib.compress(corpus, max_new=1, probes=ProbeSet(GRIDS))
    first = lib.items[0]
    # an equivalent-on-probes candidate with a different body: rot180(rot180(...)) wrapper
    corpus2 = [(f"u{i}", parse(f"(rot180 (rot180 (apply x s_cc4 p_largest (a_move {d}))))"))
               for i, d in enumerate(["d_down", "d_up", "d_left"])]
    reg = lib.registry()
    from swm2.ws.library import Abstraction
    cand = Abstraction("fz", ("G", "D"), "G", parse("(rot180 (rot180 (apply $0 s_cc4 p_largest (a_move $1))))"))
    name = lib._probe_alias(cand, reg, ProbeSet(GRIDS))
    assert name == first.name
    assert first.aliases and first.aliases[-1][1] > 0
    other = Abstraction("fy", ("G", "D"), "G", parse("(apply $0 s_cc4 p_smallest (a_move $1))"))
    assert lib._probe_alias(other, reg, ProbeSet(GRIDS)) is None
    assert first.witnesses


def test_probe_comparison_handles_failures_and_mixed_kinds():
    from swm2.ws.library import _same
    g = G([[1, 2], [3, 4]])
    assert _same(g, g.copy())
    assert not _same(None, g) and not _same(g, None) and not _same(g, 3) and not _same(None, None)
    assert _same(3, 3) and not _same(3, 4)
