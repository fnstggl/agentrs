"""Ordered structure: what operation counts cannot represent, and what templates and fragments keep."""
import numpy as np

from swm2.ng import prior as PR
from swm2.sl import templates as T
from swm2.ws.data import Task
from swm2.ws.program import Registry, parse, run

A = parse("(rot90 (gravity x d_down))")
B = parse("(gravity (rot90 x) d_down)")
G = np.array([[1, 0, 0], [0, 0, 2], [0, 0, 0]], dtype=np.int8)


def test_counts_cannot_encode_order_but_templates_can():
    reg = Registry()
    assert not np.array_equal(run(A, G, reg), run(B, G, reg))          # different behaviour ...
    assert PR.counts(A) == PR.counts(B)                                # ... identical evidence for the fast state
    for ev in ({}, dict(PR.counts(A)), {"rot90": 5.0, "gravity": 1.0}):
        P = PR.posterior(ev, PR.innate(), 2.0)
        assert PR.bits(A, P) == PR.bits(B, P)                          # equal cost under any common grammar
    ta, tb = T.abstract(A)[0], T.abstract(B)[0]
    assert ta != tb                                                    # the ordered template keeps the difference
    assert ta == parse("(rot90 (gravity x ?D0))")


def test_shared_constants_become_one_slot_and_bind_from_the_demonstrations():
    e = parse("(overlay (map_fg x c3) (recolor x c3 c5))")
    t, b = T.abstract(e)
    assert T.slots(t) == ["?C0", "?C1"] and b == {"?C0": "c3", "?C1": "c5"}
    assert T.fill(t, b) == e
    t2, _ = T.abstract(e, share=False)
    assert len(T.slots(t2)) == 3


def test_fragments_keep_order_and_recompose():
    e = parse("(rot90 (gravity (map_fg x c4) d_down))")
    fr = {T.text(c): T.text(i) for c, i in T.fragments(e)}
    assert "(rot90 (gravity ?G d_down))" in fr and fr["(rot90 (gravity ?G d_down))"] == "(map_fg x c4)"
    for c, i in T.fragments(e):
        sub = T.fill(c, {}, hole=i)
        assert T.text(sub) in T.text(e)


def test_charged_execution_shares_subexpressions_and_finds_the_binding():
    reg = Registry()
    xs = [G, np.rot90(G).copy(), np.array([[0, 3, 0], [0, 0, 0], [4, 0, 0]], dtype=np.int8)]
    truth = parse("(rot90 (gravity x d_left))")
    task = Task("t", xs, [run(truth, x, reg) for x in xs], [G], [])
    t, b = T.abstract(A)
    ex = T.Exec(task.demo_in)
    hits = [T.fill(t, bd) for bd in T.bindings(t, T.domains(task), b) if T.same(ex.vals(T.fill(t, bd)), task.demo_out)]
    assert truth in hits
    assert ex.evals <= 2 * 8                                           # two operations x eight directions at most
    before = ex.evals
    ex.vals(truth)
    assert ex.evals == before                                          # memoised: nothing is charged twice
