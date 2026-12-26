"""Tests for the controlled task-family generator (swm2.ng.synth): determinism, non-degeneracy, no metadata in the
learner-facing Task objects, shared structure within template families, and oracle reach on a tiny sample."""
import dataclasses
import re

import numpy as np
import pytest

from swm2.ng import synth as SY
from swm2.ws.data import Task
from swm2.ws.program import parse, run

FAST = SY.SynthConfig(check="none", n_support=3, n_query=2)


@pytest.fixture(scope="module")
def fams():
    return {k: SY.make_family(k, 0, FAST) for k in SY.KINDS}


def _same_task(a: Task, b: Task) -> bool:
    eq = lambda xs, ys: len(xs) == len(ys) and all(x.shape == y.shape and (x == y).all() for x, y in zip(xs, ys))
    return (a.uid == b.uid and eq(a.demo_in, b.demo_in) and eq(a.demo_out, b.demo_out) and eq(a.test_in, b.test_in)
            and len(a.alt_demos) == len(b.alt_demos))


def test_determinism(fams):
    for k in ("template", "negative"):
        again = SY.make_family(k, 0, FAST)
        assert [t.program for t in again.tasks] == [t.program for t in fams[k].tasks]
        assert all(_same_task(a.task, b.task) for a, b in zip(again.tasks, fams[k].tasks))


def test_non_degenerate(fams):
    for k, fam in fams.items():
        assert fam is not None and len(fam.tasks) == FAST.n_tasks
        srcs = [t.src for t in fam.tasks]
        assert len(set(srcs)) == len(srcs)                      # different EXPERIENCE input sets per task
        for st in fam.tasks:
            e = parse(st.program)
            t = st.task
            assert len(t.demo_in) == 3 and len(t.test_in) == 3 and len(t.alt_demos) == 2
            pairs = list(zip(t.demo_in, t.demo_out)) + [p for s in t.alt_demos for p in s] + \
                list(zip(t.test_in, st.test_out))
            for x, y in pairs:
                assert (run(e, x, SY._REG) == y).all()          # outputs are the program's outputs
                assert not (x.shape == y.shape and (x == y).all())   # never identity
                assert not (y == y.flat[0]).all()                # never uniform
            assert len({y.tobytes() + bytes(y.shape) for y in t.demo_out}) > 1
            cols = t.colors()
            for n in SY._names(e):
                if len(n) == 2 and n[0] == "c" and n[1].isdigit():
                    assert int(n[1]) in cols
            assert FAST.bits_lo <= st.bits_innate <= FAST.bits_hi
            if k != "compose":
                assert SY._slots_matter(e, SY.slots(e), t.demo_in, t.demo_out)


def test_no_metadata_in_tasks(fams):
    fields = {f.name for f in dataclasses.fields(Task)}
    assert fields == {"uid", "demo_in", "demo_out", "test_in", "alt_demos"}
    for fam in fams.values():
        for st in fam.tasks:
            t = st.task
            assert type(t) is Task
            assert re.fullmatch(r"t[0-9a-f]{12}", t.uid)
            assert fam.kind not in t.uid and fam.fid not in t.uid
            assert st.query_task().alt_demos == []
            assert not hasattr(t, "program") and not hasattr(t, "test_out")


def test_template_shares_structure(fams):
    fam = fams["template"]

    def mask(e):
        e = parse(e) if isinstance(e, str) else e
        for p in SY.slots(e):
            e = SY.set_at(e, p, "SLOT")
        return e
    assert len({mask(t.program) for t in fam.tasks}) == 1
    assert mask(fam.info["template"]) == mask(fam.tasks[0].program)


def test_oracle_reach_tiny():
    """Checked generation of a tiny template family: every task innate-hard at 5k, the family oracle (support program
    counts) selects the right program on the query at 5k; re-verified here independently."""
    cfg = SY.SynthConfig(n_support=2, n_query=1, check="task")
    fam = SY.make_family("template", 1, cfg)
    assert fam is not None
    q = fam.queries[0]
    inn = SY.search_outcome(q.query_task(), q.test_out, SY.INNATE_G, 5000)
    assert not inn["reach"]
    G = SY.oracle_grammar([s.program for s in fam.support], cfg.oracle_a)
    orc = SY.search_outcome(q.query_task(), q.test_out, G, 5000, patience=1000)
    assert orc["correct"]
