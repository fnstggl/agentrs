import math

import numpy as np
import pytest

from swm2.wmeval import evalsuite, metrics
from swm2.wmeval.context import EpisodeContext
from swm2.wmeval.predictors import (ABSTAIN, ActionFrequency, Compositional, FreqBackoff, GlobalFrequency,
                                    RelationalRules, StateActionModel, WMWrapper, ladder)

from .synth import AUTH, Builder, connectivity_world, fetch, noisy_world, provenance_world


def ctx_after(steps):
    c = EpisodeContext()
    for s in steps:
        c.observe(s.action, s.args, s.status == "ok", s.obs)
    return c


def p_err(p, ctx, call):
    d = p.predict_proba(ctx, call[0], call[1], "status")
    return None if d is ABSTAIN else d["err"]


# ------------------------------------------------------------------------------------------ W0 / W1
def test_untrained_predictors_abstain():
    call = fetch("get", "foo/v1/items")
    for p in ladder(with_w5=False):
        assert p.predict_proba(EpisodeContext(), call[0], call[1], "status") is ABSTAIN, p.name


def test_w0_is_the_global_frequency():
    b = noisy_world(2000)
    p = GlobalFrequency().fit(b.steps())
    rate = np.mean([s.status == "err" for s in b.steps()])
    d = p.predict_proba(None, *fetch("get", "svc/v1/a"))
    assert abs(d["err"] - rate) < 0.01 and abs(sum(d.values()) - 1) < 1e-9
    assert p.predict_proba(None, *fetch("post", "never/seen")) == d  # no conditioning at all


def test_w1_conditions_on_action_and_backs_off():
    b = Builder()
    for i in range(30):
        b.episode()
        for _ in range(4):
            b.add(*fetch("get", "svc/v1/a", params={"q": "x"}), ok=False)  # always fails
            b.add(*fetch("get", "svc/v1/b", params={"q": "x"}), ok=True)  # always works
            b.add(*fetch("post", "other/v1/c", body={"name": "n"}), ok=True)
    p = ActionFrequency().fit(b.steps())
    seen_bad = p_err(p, None, fetch("get", "svc/v1/a", params={"q": "y"}))
    seen_good = p_err(p, None, fetch("get", "svc/v1/b", params={"q": "y"}))
    assert seen_bad > 0.9 and seen_good < 0.1
    # unseen argument pattern of a seen key -> the key's rate
    new_pattern = p_err(p, None, fetch("get", "svc/v1/a", params={"q": "y", "limit": 3}))
    assert new_pattern > 0.8 and p.support(*fetch("get", "svc/v1/a", params={"limit": 3}))[0] == 2
    # unseen key of a seen service+method -> that service+method's rate (half of svc GETs fail)
    new_key = p_err(p, None, fetch("get", "svc/v1/zzz"))
    assert 0.3 < new_key < 0.7 and p.support(*fetch("get", "svc/v1/zzz"))[0] == 1
    # unseen service -> global rate (one third)
    new_svc = p_err(p, None, fetch("get", "nowhere/v1/x"))
    assert 0.2 < new_svc < 0.45 and p.support(*fetch("get", "nowhere/v1/x"))[0] == 0
    # multi-class targets carry mass for unseen values
    d = p.predict_proba(None, *fetch("get", "svc/v1/b", params={"q": "y"}), target="shape")
    assert "<new>" in d and abs(sum(d.values()) - 1) < 1e-6 and max(d, key=d.get) == "obj{ok}"


def test_freqbackoff_blocked_estimates_leave_the_running_group_out():
    t = FreqBackoff(1, closed=("ok", "err"), blocked=True)
    for _ in range(5):
        t.add((("k",),), "ok", group="e1")
    for _ in range(5):
        t.add((("k",),), "err", group="e2")
    full = t.dist((("k",),))
    held = t.dist((("k",),), held_out=True)  # without e2's own five errors
    assert abs(full["err"] - 0.5) < 0.1 and held["err"] < 0.15
    # the tuning history of the e2 items was computed without e2 (c_true = 0 of n = 5 for each of them)
    assert [r[1] for r in t._hist[5:]] == [(0, 5)] * 5


def test_w1_strengths_are_tuned_only_on_past_items():
    b = noisy_world(1500)
    p = ActionFrequency(blocked=False).fit(b.steps())
    tab = p.tabs["status"]
    # every tuning row holds counts that preceded the item: n at the global-most level grows by at most one per row
    ns = [r[1][1] for r in tab._hist]
    assert ns[0] == 0 and all(b_ - a_ <= 1 for a_, b_ in zip(ns, ns[1:]))
    assert all(m in FreqBackoff.GRID or m == 3.0 for m in tab.m)


# ------------------------------------------------------------------------------------------ context-dependent rule
def test_context_dependent_rule_that_frequency_cannot_capture():
    train = connectivity_world(60, seed=0)
    test = connectivity_world(40, seed=7, source="syn_test")
    preds = [ActionFrequency(), StateActionModel(), RelationalRules(), Compositional()]
    for p in preds:
        p.fit(train.steps())
    w1, w2, w3, w4 = preds
    assert any(r.text() == "when auth=unit then err" for r in w3.rules)
    call = fetch("get", "foo/v1/items", params={"limit": 5})
    acc = {p.name: [] for p in preds}
    for ep in test.episodes:
        down = ep.steps[1].status == "err"
        ctx = ctx_after(ep.steps[:2])  # bar call + the first foo call have been observed
        for p in preds:
            pe = p_err(p, ctx, call)
            if pe is None:
                continue
            acc[p.name].append((pe >= 0.5) == down)
            if p.name != "W1":
                assert (pe > 0.8) if down else (pe < 0.2), (p.name, down, pe)
    # the frequency baseline says the same thing in every episode, so it is right in only about half of them
    assert 0.3 < np.mean(acc["W1"]) < 0.7
    assert 0.3 < p_err(w1, ctx, call) < 0.7
    for n in ("W2", "W3", "W4"):
        assert np.mean(acc[n]) == 1.0 and len(acc[n]) == len(test.episodes)
    # before any call to foo there is no evidence: W3 has no rule and abstains, W2 stays near the base rate
    fresh = ctx_after(test.episodes[0].steps[:1])
    assert w3.predict_proba(fresh, *call) is ABSTAIN
    assert 0.3 < p_err(w2, fresh, call) < 0.7


def test_unseen_combination_generalises_through_relational_rule():
    train = provenance_world(40, routes=("alpha", "beta"))
    w1, w3, w4 = ActionFrequency().fit(train.steps()), RelationalRules().fit(train.steps()), Compositional().fit(
        train.steps())
    assert any("path_last=unseen" in r.text() and r.then == "err" for r in w3.rules)
    # a route never seen in training (gamma): list it, then GET one returned id and one made-up id
    b = Builder("new").episode()
    lst = b.add(*fetch("get", "shop/v1/gamma"), ok=True, obs={"data": [{"id": "gamma_7_0"}]})
    ctx = ctx_after([lst])
    good = fetch("get", "shop/v1/gamma/{id}", ("gamma_7_0",))
    bad = fetch("get", "shop/v1/gamma/{id}", ("gamma_7_guess",))
    assert w1.support(*good)[0] == 1  # W1 can only back off to method+service: same answer for both calls
    assert p_err(w1, ctx, good) == p_err(w1, ctx, bad)
    assert p_err(w3, ctx, bad) > 0.8 and p_err(w4, ctx, bad) > 0.8
    assert p_err(w4, ctx, good) < 0.05 < 0.1 < p_err(w1, ctx, good)


def test_w3_thresholds_and_abstention():
    train = connectivity_world(60)
    strict = RelationalRules(min_support=10 ** 6).fit(train.steps())
    assert strict.rules == []
    ctx = ctx_after(train.episodes[0].steps[:2])
    assert strict.predict_proba(ctx, *fetch("get", "foo/v1/items", params={"limit": 5})) is ABSTAIN
    loose = RelationalRules().fit(train.steps())
    for r in loose.rules:
        assert r.n >= loose.min_support and r.gain >= loose.min_gain
        assert r.p >= (loose.min_conf if r.then == "err" else loose.ok_conf) and 0 < r.p < 1
    # deterministic induction
    again = RelationalRules().fit(train.steps())
    assert [r.to_dict() for r in again.rules] == [r.to_dict() for r in loose.rules]


# ------------------------------------------------------------------------------------------ calibration
def test_calibration_sanity_on_stochastic_outcomes():
    train, test = noisy_world(3000, seed=2), noisy_world(3000, seed=3, source="syn_test")
    preds = ladder(with_w5=False)
    evalsuite.fit_all(preds, train.episodes)
    tab = evalsuite.run(preds, test.episodes, ("status",))["status"]
    rep = metrics.summarize(tab.arr, tab.clusters, binary=True, b=100)["predictors"]
    for name in ("W1", "W2", "W4"):
        assert rep[name]["ece"]["est"] < 0.03, (name, rep[name]["ece"])
        assert rep[name]["coverage"]["est"] == 1.0
    a = fetch("get", "svc/v1/a")
    bb = fetch("get", "svc/v1/b")
    for p in preds[1:3]:
        assert abs(p_err(p, EpisodeContext(), a) - 0.3) < 0.05 and abs(p_err(p, EpisodeContext(), bb) - 0.05) < 0.03
    # conditioning on the action must help the log loss; context has nothing to add here
    assert rep["W1"]["log_loss"]["est"] < rep["W0"]["log_loss"]["est"]
    assert abs(rep["W2"]["log_loss"]["est"] - rep["W1"]["log_loss"]["est"]) < 0.01
    for name in rep:
        for v in tab.arr[name]["p_pos"]:
            assert 0.0 <= v <= 1.0


# ------------------------------------------------------------------------------------------ W4 composition
def test_w4_sequence_rolls_the_context_forward():
    train = connectivity_world(80)
    w1, w4 = ActionFrequency().fit(train.steps()), Compositional().fit(train.steps())
    call = fetch("get", "foo/v1/items", params={"limit": 5})
    ctx = ctx_after(connectivity_world(1, source="x").episodes[0].steps[:1])  # nothing known about foo yet
    s1 = w1.predict_sequence(ctx, [call, call, call])
    s4 = w4.predict_sequence(ctx, [call, call, call])
    truth = np.mean([e.steps[1].status == "ok" for e in train.episodes])  # all three succeed iff foo is connected
    assert abs(s1["p_all_ok"] - (1 - p_err(w1, ctx, call)) ** 3) < 1e-9  # independence: about 1/8
    assert abs(s4["p_all_ok"] - truth) < 0.15 < abs(s1["p_all_ok"] - truth)
    assert len(s4["p_err"]) == 3 and all(0.3 < p < 0.7 for p in s4["p_err"])  # marginals stay near one half
    assert s4["p_prefix_ok"][0] >= s4["p_prefix_ok"][1] >= s4["p_prefix_ok"][2]
    # the roll-out must not change the real context
    assert ctx.n == 1 and not ctx.auth_units


def test_w4_write_effect_composition():
    b = Builder()
    for i in range(30):
        b.episode()
        ok = i % 3 != 0  # a third of the writes fail (service down in that episode)
        if not ok:
            b.add(*fetch("get", "crm/v1/deals"), ok=False, obs=AUTH % "crm")
        b.add(*fetch("patch", "crm/v1/deals/{id}", (f"deal_{i}",), body={"stage": f"stage_{i}"}), ok=ok,
              obs={"id": f"deal_{i}"} if ok else AUTH % "crm")
        b.add(*fetch("get", "ref/v1/deals/{id}", (f"deal_{i}",)), ok=True, obs={"id": f"deal_{i}"})
        b.add(*fetch("get", "crm/v1/deals/{id}", (f"deal_{i}",)), ok=ok,
              obs={"id": f"deal_{i}", "stage": f"stage_{i}"} if ok else AUTH % "crm")
    inst = [x for e in b.episodes for x in evalsuite.effect_instances(e)]
    assert len(inst) == 20 and all(x["visible"] and x["write_ok"] for x in inst)  # failed writes have no read-back
    preds = [ActionFrequency(), Compositional()]
    evalsuite.fit_all(preds, b.episodes, effects=True)
    w = fetch("patch", "crm/v1/deals/{id}", ("deal_x",), body={"stage": "s"})
    up = EpisodeContext()
    down = EpisodeContext()
    down.observe(*fetch("get", "crm/v1/deals"), False, AUTH % "crm")
    assert preds[0].predict_effect(up, w[0], w[1], "stage")["y"] > 0.8
    assert preds[1].predict_effect(up, w[0], w[1], "stage")["y"] > 0.6
    # after a 401 the write will fail, so the value will not be there: only the composed model can say so
    assert preds[1].predict_effect(down, w[0], w[1], "stage")["y"] < preds[1].predict_effect(up, w[0], w[1],
                                                                                           "stage")["y"] - 0.2
    assert preds[0].predict_effect(down, w[0], w[1], "stage") == preds[0].predict_effect(up, w[0], w[1], "stage")


# ------------------------------------------------------------------------------------------ W5
def test_w5_wraps_the_existing_world_model():
    train = connectivity_world(25)
    p = WMWrapper()
    call = fetch("get", "foo/v1/items", params={"limit": 5})
    assert p.predict_proba(EpisodeContext(), *call) is ABSTAIN
    p.fit(train.steps())
    assert len(p.wm.store) == len(train.steps())
    ctx = ctx_after(train.episodes[0].steps[:1])
    raw = p.raw_proba(ctx, *call)
    assert set(raw) == {"ok", "err"} and abs(sum(raw.values()) - 1) < 1e-6
    d = p.predict_proba(ctx, *call)
    assert d is ABSTAIN or d == raw
    bar = p.raw_proba(ctx, *fetch("get", "bar/v1/things"))
    assert bar["ok"] > 0.8
    shape = p.raw_proba(ctx, *fetch("get", "bar/v1/things"), target="shape")
    assert max(shape, key=shape.get) == "obj{things}"
    p.wm.close()


# ------------------------------------------------------------------------------------------ no peeking
@pytest.mark.parametrize("online", [False, True])
def test_prediction_of_a_step_never_depends_on_its_own_outcome(online):
    train = connectivity_world(30)
    test_a = connectivity_world(6, seed=5, source="t")
    test_b = connectivity_world(6, seed=5, source="t")
    last = test_b.episodes[-1].steps[-1]
    flipped = "ok" if last.status == "err" else "err"
    last.status, last.ok, last.obs = flipped, flipped == "ok", '{"ok": true}' if flipped == "ok" else AUTH % "foo"
    out = []
    for test in (test_a, test_b):
        preds = ladder(with_w5=False, online=online)
        evalsuite.fit_all(preds, train.episodes)
        tab = evalsuite.run(preds, test.episodes, ("status",), online=online, seq=True)
        out.append(tab)
    for t in ("status", "status+1", "status+2", "allok2", "allok3"):
        for name in out[0][t].arr:
            a, b_ = out[0][t].arr[name]["p_pos"], out[1][t].arr[name]["p_pos"]
            if t == "status":
                assert np.array_equal(a, b_), (t, name)  # identical everywhere, including the flipped last step
            else:
                assert np.array_equal(a, b_), (t, name)  # look-ahead predictions never read the future outcomes
    assert out[0]["status"].arr["W1"]["y"][-1] != out[1]["status"].arr["W1"]["y"][-1]


def test_online_run_improves_over_frozen_untrained_start():
    world = connectivity_world(40)
    preds = ladder(with_w5=False, online=True)
    tab = evalsuite.run(preds, world.episodes, ("status",), online=True)["status"]
    assert tab.arr["W1"]["abst"][0] and not tab.arr["W1"]["abst"][1:].any()  # only the very first call is unanswerable
    rep = metrics.summarize(tab.arr, tab.clusters, binary=True, b=50)["predictors"]
    assert rep["W4"]["log_loss"]["est"] < rep["W1"]["log_loss"]["est"] - 0.1
    assert math.isfinite(rep["W4"]["ece"]["est"])
