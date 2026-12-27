"""Parts of the learners and the experiments that other tests do not cover."""
import os

import numpy as np
import pytest

from swm2.discovery2 import graph as G, labs as L, probe, rec, sustain, views
from swm2.discovery2.lives import IDEAS

NEED = lambda *a: pytest.mark.skipif(any(not os.path.exists(rec.art(x)) for x in a), reason="artifact not built: " + ", ".join(a))


def test_tasks_of_a_purpose_are_different_usable_worlds():
    for f in ("lotka", "bounce"):
        ks = [probe.nth("train", f, k, 100) for k in range(6)]
        assert len(set(ks)) == 6 and all(isinstance(k, int) and k >= 100 and not L.cached("train", f, k)[2] for k in ks)


def test_practice_development_and_confirmation_share_no_kind_of_world():
    s = [set(L.families(x)) for x in ("train", "dev", "surprise", "confirm")]
    assert all(s) and all(not a & b for i, a in enumerate(s) for b in s[i + 1:])


def test_cost_counts_from_where_the_goal_is_kept():
    ks = (0, 1, 2, 4)
    assert sustain.cost([0, -3, 0, -3], ks, -2) > 2 and sustain.cost([0, -3, -3, -3], ks, -3) == 1 and sustain.cost([0, 0, 0, 0], ks, -2) == sustain.CAP


def test_everybody_starts_from_the_same_prediction():
    r = sustain.exam("base", sets=(("surprise", 1),), ks=(1,))
    assert {x["e"][0] for x in r["rows"]} == {0.01}


@NEED("P_E4.basis.s0.pkl")
def test_a_surprise_becomes_a_program_and_helps_the_same_world():
    from swm2.discovery2 import learner
    i = L.usable("surprise", "longecho", 1)[0][0]
    w, j, _ = L.cached("surprise", "longecho", i)
    a, b = (learner.live(learner.Agent(tries=300, inventing=q), w, j)[0] for q in (True, False))
    assert any(m["used"] for m in a["made"]) and a["error"][-1] < b["error"][-1] - 1


@NEED("P_E4.basis.s0.pkl")
def test_swapping_a_part_takes_the_ability_along():
    from swm2.discovery2 import learner, scholar as Z
    lib = Z.Library(Z.BASE)
    for q in IDEAS["longecho"]:
        lib.add(q, "idea")
    a, b = learner.Agent(library=lib, inventing=False), learner.Agent(inventing=False)
    assert len(b.swap("library", a).library.items) == len(a.library.items) > len(a.reset("library").library.items) == len(b.library.items)


def test_program_language_is_bounded_and_typed():
    assert not G.ok(("exp", ("exp", ("exp", ("exp", ("s", 0))))), 1) or G.size(("exp", ("s", 0))) == 2
    with pytest.raises(Exception):
        G.check(("open", ("k", 1.0)), 1)
    x = np.linspace(-50, 50, 40)[None]
    assert np.isfinite(np.asarray(G.series(("exp", ("sq", ("s", 0))), [x], 0.25))).all()


def test_shape_of_a_curve_is_judged_on_what_was_not_fitted():
    W = [0, 15, 60, 240, 960]
    C = [[10 * np.exp(-0.02 * w) + 3 + e for w in W] for e in (0.1, -0.1, 0.0)]
    f = sustain.fits(W, C)
    assert f["saturating"]["held out"] < f["flat"]["held out"] and f["saturating"]["held out"] < f["power"]["held out"] + 1


def test_views_never_count_an_invalid_record(tmp_path, monkeypatch):
    monkeypatch.setattr(rec, "RUNS", str(tmp_path))
    (tmp_path / "E3.exam.x.json").write_text("{}")
    assert views.have(r"E3\..*") == {}


@pytest.mark.parametrize("kind", ["basis", "slots", "both", "kernel", "hand", "frozen", "attend"])
def test_a_world_is_judged_alone(kind):
    """The answer about a world must not depend on which other worlds share its batch (first version of ``kernel`` scaled its inputs by the largest world of the batch)."""
    import torch

    from swm2.discovery2 import attend, fixed, kernel, nets as N, packs                       # noqa: F401
    D = packs.load("dev")
    torch.manual_seed(1)
    net = N.KIND[kind]().eval()
    small, big = int(np.argmin(D["N"] + D["M"])), int(np.argmax(D["N"] + D["M"]))
    a = N.table(net, D, (3,), idx=np.array([small]))
    b = N.table(net, D, (3,), idx=np.array([small, big]))
    assert abs(a[0, 0] - b[0, 0]) < 2e-3


def test_the_grown_learner_is_the_trained_network():
    """``grown`` rebuilds ``kernel`` in numpy (best alternative instead of the average, 64 functions instead of all): on a world without programs both must say nearly the same."""
    import pickle

    import torch

    from swm2.discovery2 import grown, kernel, limits, nets as N
    torch.manual_seed(0)
    net = kernel.Kernel(only=(3,)).eval()
    pickle.dump({"cfg": net.cfg, "state": net.state_dict(), "steps": 0, "seed": 0}, open(rec.art("P_test_grown.pkl"), "wb"), 4)
    try:
        s = grown.quiet("test_grown")
        i = L.usable("dev", "controller", 1, first=21000)[0][0]
        w = L.cached("dev", "controller", i, "d2")[0]
        D = limits.stack("dev", ("controller",), 1, 21000, 6, 1.0)
        n, m, z, T = w.N, w.M, w.spec()["size"], int(D["TL"][0])
        b = s.begin(w.spec())
        for k in range(6):
            t = int(D["n"][0, k])
            b.add({"y": D["y"][0, k, :t + 1, :n] * z, "U": D["U"][0, k, :t, :m], "T": t, "sigma": D["sig"][0, k, :n] * z})
        s.update(b)
        a = s.rollout(b, [h for h in b.hyps if h["net"] is not None and not h["draw"] and not any(q["w"][0] for q in h["eq"])][0], D["q"][0, :, 0, :n], D["V"][0, :, :T, :m], T)
        ev = N.Ev(D, np.array([0]), 6, np.arange(D["q"].shape[1]))
        with torch.no_grad():
            c = net.rollout(net.infer(ev, 6), ev, ev.q[:, :, 0], ev.QU, T)[0].numpy()
        assert np.sqrt(np.mean((a - c) ** 2)) < 0.03
    finally:
        os.remove(rec.art("P_test_grown.pkl"))
