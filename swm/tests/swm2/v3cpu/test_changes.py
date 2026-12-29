"""Listed changes: the right one is found when it is on the list, and the lock is taken from practice groups only."""
import importlib.util
import json
import os

import numpy as np

from swm2.investigation import episodes as E

spec = importlib.util.spec_from_file_location("changes", os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu", "changes.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def test_ideas_and_answers():
    rng = np.random.default_rng(0)
    X, k = rng.normal(0, 1, (400, 5)).astype(np.float32), 3
    a = np.array([1., -.5, 0, 0, 0])
    f = lambda Z: np.searchsorted([-.5, .5], Z @ a)
    law = lambda Z: .97 * np.eye(3)[f(Z)] + .01
    P = law(X)
    I = C.ideas(X, law, P, k)
    assert I["renamings"].shape == (5, 400, 3) and I["maps"].shape == (26, 400, 3) and I["exchanges"].shape == (10, 400, 3) and all(np.allclose(v.sum(-1), 1) for v in I.values())
    s, rows, at = np.r_[-np.ones(8), np.ones(392)], np.arange(32), np.arange(32, 400)
    loss = lambda way, y: -np.log(C.answer(way, I, P, X, y[rows], rows, at, s, k)[np.arange(368), y[at]]).mean()
    y0, inside = f(X), s < 0
    merged = np.where(inside, y0, np.array([0, 2, 2])[y0])
    swapped = np.where(inside, y0, f(X[:, [0, 3, 2, 1, 4]]))
    turned = np.where(inside, y0, 2 - y0)
    assert loss("maps", merged) < .1 < loss("renamings", merged) and loss("exchanges", swapped) < .15 < loss("maps", swapped) and loss("renamings", turned) < .1
    assert loss("maps and exchanges", swapped) < .2 and loss("maps and exchanges", merged) < .15 and loss("maps", y0) < .1


def test_practice_groups_hold_no_novel_kind_and_the_lock_is_applied(tmp_path):
    p, t = tmp_path / "p.jsonl", tmp_path / "t.jsonl"
    p.write_text(json.dumps(C.group("practice", 0, 0, E.TRAIN_FAM, C.RW.PRACTISED)) + "\n")
    t.write_text("".join(json.dumps(C.group("test", 0, i, E.HELD_FAM, C.KINDS)) + "\n" for i in range(2)))
    k = C.lock(p)
    assert set(k["kinds"]) == set(C.RW.PRACTISED) and "exchanges" not in k["cheap"]
    o = C.read(t, k)
    assert set(o["over"]["exchanges over maps"]) == set(C.KINDS) and o["locked"] is k
    r = json.loads(t.read_text().splitlines()[0])["policies"]
    assert all(v["maps 0"][0] == v["maps 0"][2] for v in r.values())                         # nothing bought, nothing crossed
