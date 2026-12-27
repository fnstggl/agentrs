"""Regression tests for the defects of the first cycle (``PREVIOUS_EXPERIMENT_AUDIT.md``): each shows the old behaviour where the old code still has it, and that the new code does not."""
import inspect
import os

import numpy as np
import pytest

from swm2.discovery2 import fix, graph as G, improve as V, labs as L, policy as Q, probe, rec, review, revise, targets as T

NEED = lambda *a: pytest.mark.skipif(any(not os.path.exists(rec.art(x)) for x in a), reason="artifact not built: " + ", ".join(a))
S, K = lambda i: ("s", i), lambda v: ("k", float(v))


# §8, §9: the committed tables ---------------------------------------------------------------------------------------------------------------------------------------------------------
def test_advantage_by_kind_of_generalisation_is_reproduced():
    a = review.advantage()
    for k, claimed in (("laws", 0.463), ("simulators", 0.309), ("crucible", -0.558)):
        assert a[k]["all"][0] == pytest.approx(claimed, abs=0.03)
    assert a["laws"]["worst law"][0] == "gate3" and a["laws"]["worst law"][1] < 0
    assert np.allclose([a["laws"]["by runs"][k] for k in (0, 1, 2, 3)], [0.331, 0.636, 0.485, 0.477], atol=0.03)


def test_revision_helps_two_laws_and_harms_the_rest():
    r = review.revision()
    assert r["known"]["after 10"]["regime"] > 1 and r["known"]["after 10"]["cut"] > 0.2
    assert r["laws"]["laws harmed after 10"] == r["laws"]["of"] == 10 and r["known"]["laws harmed after 10"] == 9


# §10: credit for every number of runs --------------------------------------------------------------------------------------------------------------------------------------------------
def test_old_schedule_never_credits_one_nine_ten():
    c = review.prefixes(4000)["share of episodes with credit"]
    assert c[1] == c[9] == c[10] == 0 and c[4] > 0.2


def test_new_schedule_credits_everything_and_is_the_same_for_every_learner():
    r, seen = np.random.default_rng(0), set()
    for _ in range(4000):
        n = int(np.exp(r.uniform(0, np.log(32.4))))
        seen |= set(fix.credited(r, max(n, 1), "strata"))
    assert {1, 2, 3, 4, 6, 8, 9, 10, 12, 16, 24, 32} <= seen
    g = {("kin", 1): {"n": np.zeros(20), "after": np.zeros(20), "y": np.zeros((20, 32, 1))}}
    a, b = (fix.plan(g, 6, 4, (1, 32), "strata", 3) for _ in range(2))
    assert all(x[0] == y[0] and np.array_equal(x[1], y[1]) and np.array_equal(x[2], y[2]) and x[3] == y[3] for x, y in zip(a, b))


# §11: weights that are not a preference for the recent ----------------------------------------------------------------------------------------------------------------------------------
@NEED("P_E4.basis.s0.pkl")
def test_one_bad_run_is_set_aside_without_losing_older_ones():
    from swm2.discovery2.hybrid import Prior
    pr, W = Prior("E4.basis.s0"), []
    for f in L.families("dev"):
        h = revise.history("dev", f, 0, "apparent")
        if h:
            b, bad = revise.Belief(h, pr), h["changed"][0]
            a, c = (revise.weights(m, b, 10, revise.START[m]).mean(1) for m in ("part", "recency"))
            assert np.all(np.diff(c) >= -1e-9)                                                # the old idea can only forget everything before a moment
            W.append([a[bad], np.delete(a, bad).mean(), c[bad], np.delete(c, bad).mean(), a[:bad].mean()])
    W = np.mean(W, 0)
    assert W[0] < 0.7 * W[1] and W[4] > 0.75                                                  # the disturbed run counts less, the older good ones are kept
    assert W[2] > 0.85 * W[3]                                                                  # recency does not tell them apart


# §12: growth keeps the learner ------------------------------------------------------------------------------------------------------------------------------------------------------------
@NEED("N_main.law.s0.pkl", "N_main.solve.s0.pkl", "N_main.calm.s0.pkl")
def test_old_growth_replaced_the_trained_updater():
    g = review.growth()
    assert g["main.law.s0"]["updater before"] == "Law" and g["main.law.s0"]["updater after sprout and rejoin"] == "Solve"


@NEED("P_E4.basis.s0.pkl")
def test_new_growth_changes_nothing_before_adoption():
    from swm2.discovery2 import growth
    from swm2.discovery2.hybrid import Prior
    i = L.usable("surprise", "tripwire", 1, first=6000)[0][0]
    w = L.cached("surprise", "tripwire", i)[0]
    r = growth.preserved(Prior("E4.basis.s0"), revise.START["both"], w, growth.evidence(L.Lab(w, 1e9), rec.rng("t"), 6))
    for u in growth.UPDATERS:
        assert r[u]["belief"] < 1e-9 and r[u]["36 step prediction"] < 1e-9 and r[u]["weights of old runs"] < 1e-9 and len(set(r[u]["class before and after"])) == 1


# §13: the planner --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_real_and_simulated_runs_are_the_same_function():
    for split, f in (("dev", "vardelay"), ("surprise", "tripwire"), ("train", "lotka")):
        w = L.cached(split, f, L.usable(split, f, 1)[0][0])[0]
        lab, st, r = L.Lab(w), L.fresh_state(w), rec.rng("parity", f)
        for k in range(3):
            a = dict(L.sample_action(lab.spec, r), fine=bool(k % 2))
            before = dict(st)
            st2, sim = L.transition(w, st, a)
            real = lab.run(a)
            assert st == before                                                              # a branch does not touch the state it starts from
            assert all(np.array_equal(sim[q], real[q]) for q in ("y", "U", "sigma")) and all(sim[q] == real[q] for q in ("price", "spent", "T"))
            assert real["sigma"] == pytest.approx(w.sigma * (0.25 if a["fine"] else 1))
            st = st2


def test_depth_changes_transitions_ranking_and_behaviour():
    """Two-step tasks: scan tells which instrument is the true one and nothing else. Expected value over 120 tasks (inside one task the branch knows the truth, so a lucky read looks as good as a scan)."""
    V_, calls = {1: [], 3: []}, {1: 0, 3: 0}
    for i in range(120):
        m = Q.Puzzle(("depth test", i), chain=2)
        s, step = m.start(), m.step
        for d in (1, 3):
            def counted(*a, **k):
                calls[d] += 1
                return step(*a, **k)
            m.step = counted
            v = dict(zip(m.names, Q.branch(m, s, m.names, probe.Chooser("script", n=8), i, tapes=1, depths=(d,))[:, 0]))
            m.step = step
            V_[d].append([v["scan"], np.mean([v[q] for q in v if q.startswith("read")]), v["toy"]])
    one, three = np.mean(V_[1], 0), np.mean(V_[3], 0)
    assert calls[3] > 1.5 * calls[1]
    assert one[0] < one[1] + 0.3                                                              # one step ahead the scan is worth no more than a blind read ...
    assert three[0] > three[1] + 1 and three[0] > three[2] + 1                                # ... three steps ahead it is the best experiment by far


# §14, §61: records and data -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def _measure(x=1):
    return {"x": x, "price": 2.0}


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(rec, "RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(rec, "ART", str(tmp_path / "art"))
    monkeypatch.setattr(rec, "LEDGER", str(tmp_path / "ledger"))
    os.makedirs(rec.RUNS), os.makedirs(rec.ART)
    return rec


def test_a_file_is_not_a_result(desk):
    open(desk.path("a"), "w").write("{}")
    assert not desk.done("a")

    def crash():
        raise RuntimeError("no")
    desk.execute("b", crash)
    assert not desk.done("b") and "crash" in desk.problems(desk.get("b"), "b")[0]


def test_changed_checkpoint_changed_record_and_renamed_record_are_noticed(desk):
    p = os.path.join(desk.ART, "c.pkl")
    open(p, "w").write("one")
    desk.execute("a", _measure, reads=("c.pkl",))
    assert desk.done("a")
    os.link(desk.path("a"), desk.path("z"))
    assert not desk.done("z")
    open(p, "w").write("two")
    assert "artifact changed" in desk.problems(desk.get("a"), "a")[0]
    open(p, "w").write("one")
    s = open(desk.path("a")).read().replace('"x":1', '"x":9').replace('"x": 1', '"x": 9')
    open(desk.path("a"), "w").write(s)
    assert "contents changed" in desk.problems(desk.get("a"), "a")[0]


def test_text_parts_are_disjoint_and_statistics_come_from_training_only():
    from swm2.discovery2 import ml
    t = ml.Task("confirm", 0, "test", source="text", arch="attention")
    a, b, c = ({bytes(x) for x in np.asarray(x.numpy())} for x in t.X)
    assert not a & b and not a & c and not b & c
    t = ml.Task("train", 1, "test", source="cancer", arch="mlp")
    x = [np.asarray(x) for x in t.X]
    assert not np.allclose(x[1].mean(0) / (x[1].std(0) + 1e-9), 0, atol=1e-3)                    # the parts not trained on are not centred by themselves


# §53: improving the learner -------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_old_seeds_depended_on_the_order_of_asking():
    assert review.rsi_seeds()["depends on order"]


def test_old_lineages_credited_edits_that_changed_nothing():
    n = review.no_ops()
    assert n["no-ops"] == 14 and n["no-ops with positive gain"] == 8 and n["no-ops chosen"] == 4


def test_identity_edit_order_and_repetition():
    r = V.identity("fast", 12)
    assert r["identity gain"] == 0 and r["order"] == 0 and r["same behaviour found"] and r["repeatable"]


def test_interrupted_search_gives_the_same_result(monkeypatch):
    t = T.target("fast")
    a = V.improve(t, V.Improver(), 14, ("resume",), trace=True)
    n, score = [0], t.score

    def tired(*x, **k):
        n[0] += 1
        if n[0] == 6:
            raise KeyboardInterrupt
        return score(*x, **k)
    t.score = tired
    with pytest.raises(KeyboardInterrupt):
        V.improve(t, V.Improver(), 14, ("resume",), trace=True)
    t.score = score
    b = V.improve(t, V.Improver(), 14, ("resume",), trace=True)
    assert a["log"] == b["log"] and a["programs"] == b["programs"]


def test_every_measurement_is_charged_and_nothing_is_measured_twice():
    t, n = T.target("fast"), [0]
    score = t.score

    def counted(*x, **k):
        n[0] += 1
        return score(*x, **k)
    t.score = counted
    z = V.improve(t, V.Improver(), 14, ("charge",), trace=True)
    assert z["spent"] == n[0] <= 14
    assert len({(x["slot"], x["program"], x["n"]) for x in z["log"]}) == len(z["log"])


def test_algebraic_and_behavioural_no_ops():
    p = ("tanh", S(0))
    assert G.canon(("add", p, K(0.0))) == G.canon(p) or V.same_behaviour(("add", p, K(0.0)), p, 1, False)
    assert V.same_behaviour(("mul", S(0), S(1)), ("mul", S(1), S(0)), 2, False)
    assert not V.same_behaviour(("tanh", S(0)), S(0), 1, False)


@pytest.mark.parametrize("name", ["ridge", "tracer", "fast", "echo", "neighbour", "twospeed", "training"])
def test_every_editable_operation_reaches_the_measured_result(name):
    t = T.target(name)
    a = np.asarray(t.score(t.start, 0))
    for s, (n, _, _) in t.slots.items():
        moved = [not np.allclose(np.asarray(t.score({**t.start, s: q}, 0)), a) for q in (K(0.0), K(0.3), ("mul", K(0.3), S(0)))]
        assert any(moved), s


@pytest.fixture(scope="module")
def little_practice():
    from swm2.discovery2 import repair as Q
    return Q.practise(V.Improver(), 4, 20, tag="test", bases=("fast", "ridge"))[0].table


@pytest.mark.parametrize("role", list(V.ROLES))
def test_every_operation_of_the_improver_changes_what_it_does(role, little_practice):
    """After some practice: ``screen`` has nothing to judge by before that."""
    t, n, table = T.target("fast"), V.ROLES[role][0], little_practice
    a = V.improve(t, V.Improver(None, table), 30, ("path",), trace=True)
    alt = [K(-1.0), K(1.0), ("neg", S(0))] + [("mul", K(5.0), S(n - 1))]
    assert any((z := V.improve(t, V.Improver({role: q}, table), 30, ("path",), trace=True))["log"] != a["log"] or z["credit"] != a["credit"] for q in alt)


def test_training_in_pieces_equals_training_in_one_piece():
    o = review.optimizer()
    assert o["difference one piece / two pieces with carried state"] == 0 and o["difference one piece / two pieces with new optimizer"] > 1e-3


def test_old_depth_is_stored_but_never_used_for_a_choice():
    from swm2.discovery import planner as P
    assert ".depth" not in inspect.getsource(P.Planner.choose)


def test_damaged_learners_have_something_to_win_and_experience_is_used():
    from swm2.discovery2 import repair as Q
    d = [Q.Damaged("fast", s) for s in range(3)]
    for t, s in zip(d, range(3)):
        assert Q.LOST[0] <= t.lost <= Q.LOST[1] and t.start == Q.Damaged("fast", s).start and t.start != {k: G.canon(v) for k, v in t.base.start.items()}
    r = np.random.default_rng(0)
    slot, rows = ("fast", V.tokens(T.target("fast").slots["write"]), 6), []
    old, good = G.canon(("mul", K(0.0), S(0))), G.canon(("mul", K(0.1), ("mul", S(0), S(1))))
    for i in range(40):                                                                      # made-up experience: products of error and input help, everything else hurts
        q = G.canon(("mul", K(float(r.uniform(0.05, 0.3))), ("mul", S(0), S(1)))) if i % 2 else G.canon(("mul", K(float(r.uniform(0.05, 0.3))), S(int(r.integers(2, 6)))))
        rows.append((f"l{i}", *slot[1:], old, q, 1.0 if i % 2 else -1.0, 0.1))
    z = V.Taste(rows)
    z.fit()
    m, sd = z([("new", *slot[1:], old, good, 0, 0), ("new", *slot[1:], old, G.canon(("mul", K(0.1), S(3))), 0, 0)], [])
    assert m[0] > 0.5 > -0.5 > m[1] and (sd < 0.8).all()
    other = z([("new", V.tokens((2, "distance rank", False)), 2, S(0), S(1), 0, 0)], [])
    assert other[0][0] == 0                                                                  # nothing is claimed about slots of a kind never seen
    here = ("new", *slot[1:], old, good, -1.0, 0.05)
    assert z([here], [here] * 3)[0][0] < m[0] - 0.2                                          # what is measured here counts against what was learned elsewhere
