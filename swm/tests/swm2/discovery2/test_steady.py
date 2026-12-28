"""Beliefs from parts: nothing from later experiments may leak in, unseen means unseen, trust must be learnable and must fail with exchanged signs."""
import pickle

import numpy as np
import pytest

from swm2.discovery2 import grown, labs as L, steady as Y

NET = "E4.kernel.s0"


@pytest.fixture(scope="module")
def scene():
    with grown.inside("after"):
        w, j, _ = L.cached("dev", "allee", L.usable("dev", "allee", 1, first=7000, limit=400)[0][0])
        lab, r = L.Lab(w, 1e9), Y.rng("test steady", 0)
        yield w, j, lab.spec, [lab.run(L.sample_action(lab.spec, r)) for _ in range(6)]


def test_later_experiments_change_nothing(scene):
    w, j, spec, obs = scene
    f = lambda o: Y.pool(NET, "base", spec, o, 4, (j.y0, j.U, w.T_long), "x", {})
    bad = obs[:4] + [dict(o, y=o["y"] * 50) for o in obs[4:]]
    (P, kinds, e, m), (P2, _, e2, _) = f(obs), f(bad)
    assert np.array_equal(P, P2) and np.array_equal(e, e2) and kinds == ["present"] + ["part"] * 5 + ["earlier"] * 2
    assert np.array_equal(Y.signs(P, kinds, e, 4, obs), Y.signs(P, kinds, e, 4, bad))


def test_parts_and_unseen_experiments_do_not_overlap(scene, monkeypatch):
    w, j, spec, obs = scene
    seen, tested = [], []
    keep = Y.believe
    monkeypatch.setattr(Y, "believe", lambda net, tag, sp, o: seen.append([id(x) for x in o]) or keep(net, tag, sp, o))
    monkeypatch.setattr(Y, "unseen", lambda s, b, o, sp: tested.append((len(b.obs), len(o))) or 1.0)
    Y.pool(NET, "base", spec, obs, 5, (j.y0, j.U, w.T_long), "x", {})
    assert tested[:5] == [(4, 1)] * 5 and tested[5:] == [(4, 1), (3, 2)] and all(len(set(s)) == len(s) for s in seen)
    assert [Y.part(k) for k in (2, 3, 4, 6, 8, 12)] == [1, 2, 3, 4, 6, 8] and Y.part(12, 0.5) == 6


def test_cut_experiments_keep_their_beginning(scene):
    o = max(scene[3], key=lambda q: q["T"])
    c = Y.cut(o, 5)
    assert c["T"] == 5 and np.array_equal(c["y"], o["y"][:6]) and np.array_equal(c["U"], o["U"][:5]) and o["T"] > 5


def made(r, n):
    """Belief worlds in which most beliefs are wrong in the same direction (so the median is too) and the unseen error tells which are right."""
    out = []
    for i in range(n):
        Z, bad = r.normal(size=(12, 9, 2)).astype(np.float32), (r.random(8) < 0.7).astype(int)
        bad[r.integers(8)] = 0
        P = np.stack([Z + b * 2 * np.abs(r.normal(size=(1, 1, 2))) + 0.05 * r.normal(size=Z.shape) for b in bad]).astype(np.float32)
        S = r.normal(size=(8, 12, len(Y.SIGNS))).astype(np.float32)
        S[..., 0] = bad[:, None]
        out.append({"family": f"f{i % 10}", "world": i, "k": 4, "P": P, "Y": Z, "S": S})
    return out


def test_trust_is_learned_from_signs_and_not_without_them(tmp_path, monkeypatch):
    monkeypatch.setattr(Y, "art", lambda n: str(tmp_path / n))
    pickle.dump(made(np.random.default_rng(0), 60), open(tmp_path / "d", "wb"))
    a, b = Y.fit(("d",), "t", epochs=40), Y.fit(("d",), "u", epochs=40, exchanged=True)
    assert a["error left out"] < a["median"] - 0.5 and a["error left out"] < b["error left out"] - 0.5
    D = made(np.random.default_rng(1), 1)[0]
    p = Y.Trust("t")(D["S"])
    assert np.allclose(p.sum(0), 1) and p[D["S"][:, 0, 0] == 1].max() < 0.2


def test_the_examination_repeats_exactly_and_bounds_are_bounds():
    a, b = (Y.exam("allee", NET, n=1, ks=(2, 4)) for _ in range(2))
    assert a == b
    x = a["rows"][0]["x"]
    assert all(q <= p + 1e-9 for q, p in zip(x["best belief (knows the truth)"], x["present"])) and all(q <= p + 1e-9 for q, p in zip(x["best belief per question (knows the truth)"], x["best belief (knows the truth)"]))
