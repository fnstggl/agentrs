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
