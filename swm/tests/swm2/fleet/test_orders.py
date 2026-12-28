import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import orders as O  # noqa: E402

from swm2.fleet import engine as F  # noqa: E402
from swm2.investigation import sources as S  # noqa: E402


def test_only_the_order_of_practice_changes(monkeypatch):
    monkeypatch.setattr(S, "rng", O.other(S.rng, 3))
    assert F.S.rng is S.rng                                                                   # the engine asks through the module
    new = [tuple(S.rng("fleet shape", "wide", "shape", "sub", a).integers(9, size=4)) for a in range(30)]
    same = [tuple(S.rng(*k).integers(99, size=4)) for k in (("fleet target", "wide", ("learn", 0), 5), ("fleet shape", "wide", "orders", 2))]
    monkeypatch.undo()
    old = [tuple(S.rng("fleet shape", "wide", "shape", "sub", a).integers(9, size=4)) for a in range(30)]
    assert sum(a == b for a, b in zip(new, old)) < 3
    assert same == [tuple(S.rng(*k).integers(99, size=4)) for k in (("fleet target", "wide", ("learn", 0), 5), ("fleet shape", "wide", "orders", 2))]
    zero = O.other(S.rng, 0)
    assert zero("fleet shape", "wide", "shape", "sub", 1).integers(99) == S.rng("fleet shape", "wide", "shape", "sub", 1).integers(99)


def test_the_unit_is_the_order():
    r, L = np.random.default_rng(0), {}
    block = r.normal(.84, .02, 16)
    make = lambda s, n=8: block + s + r.normal(0, .002, (n, 1)) + r.normal(0, .002, (n, 16))
    for o in range(7):
        L[f"written {o}"], L[f"12 numbers {o}"] = make(0), make(.017 if o < 4 else -.03)      # reversed in half of the new orders, very sure within each
    L["rule"] = make(.02, 1)
    x = O.read(L)
    assert x["orders"]["12 numbers"]["holds"] != "YES" and x["orders"]["rule"]["holds"] == "YES" and "equal machine time" not in x
    L |= {"written, 32 seeds": make(0, 32), "12 numbers, 32 seeds": make(.017, 32), "12 numbers, 1024 steps": make(.001, 32)}
    y = O.read(L)
    assert y["four times the updates"]["holds"] == "NO" and y["four times the updates"]["what longer practice adds to the 12 numbers"][0] > .01
    assert y["equal machine time"].startswith("not said") and O.read(L, ratio=[1.0, 1.05])["equal machine time"] == "NO" and O.read(L, ratio=[1.5, 1.6])["equal machine time"].startswith("not said")
    assert O.dear([.45, .5], "YES").startswith("not said") and O.dear([1.0, 1.5], "YES").startswith("one-sided: YES") and O.dear([.45, .9], "NO").startswith("one-sided: NO")
    assert O.dear(None, "YES").startswith("not said") and O.dear([.95, 1.05], "YES") == "YES" and O.dear([.6, 1.5], "YES").startswith("not said") and O.dear([.6, 1.5], "NO").startswith("not said")
    assert "withheld" in O.read(L, bad=["x"])["orders"]


def test_every_score_belongs_to_its_own_order_step_by_step():
    """R000028/F75, R000029/F75: a pair copied under six names, reversed lessons with the same total, other problems, exchanged weights."""
    def run(o, form, rows=8):
        w = {"step": 256, "rows": [f"{form}{o}{i}" for i in range(rows)]}
        return [{"practice": "p", "weights": w}, {"order": o, "weights": w, "trace": [[1, a, l, T, f"{o}-{a}"] for a, (l, T) in enumerate(O.sequence(o))]}, list(w["rows"])]
    good = lambda: {o: {k: run(o, k) for k in ("written", "12 numbers")} for o in range(1, 7)}
    assert O.bound(good()) == []
    assert len(O.bound({o: good()[1] for o in range(1, 7)})) >= 5

    def spoiled(change):
        g = good()
        change(g[2]["written"])
        return O.bound(g)

    def reverse(r):
        r[1]["trace"] = [[1, a, x[2], x[3], x[4]] for a, x in enumerate(r[1]["trace"][::-1])]

    def swap(r):
        r[2][0], r[2][1] = r[2][1], r[2][0]

    def problems(r):
        r[1]["trace"][7][4] = "others"

    def depth(r):
        r[1]["trace"][3][2] += 1
    for change in (reverse, swap, problems, depth, lambda r: r.__setitem__(1, None), lambda r: r[0].update(practice="q")):
        assert spoiled(change)
    assert sum(T + 16 for _, T in O.sequence(0)) * 16 * 64 == 16973824 and sum(T + 16 for _, T in O.sequence(1)) * 16 * 8 == 2064384      # the updates of 48_write and of the first run of order 1


def test_the_trace_is_what_the_engine_drew(monkeypatch):
    import torch

    def init(self, pool, streams, shape, *a):
        self.layers, self.T, self.ix = 2, 32 + shape[-1], torch.arange(3)
    monkeypatch.setattr(F.Targets, "__init__", init)
    with O.traced(F) as t:
        F.Targets(None, [], ("shape", "practice", 1, 0))
        F.Targets(None, [], ("orders", 4))
        F.Targets(None, [], ("shape", "practice", 1, 8))
    assert F.Targets.__init__ is init and [x[:4] for x in t] == [[1, 0, 2, 32], [1, 8, 2, 40]] and t[0][4] == t[1][4]
