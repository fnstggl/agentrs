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
    y = O.read(L)["equal machine time"]
    assert y["holds"] == "NO" and y["what longer practice adds to the 12 numbers"][0] > .01
