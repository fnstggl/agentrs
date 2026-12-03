"""Deterministic cases for the second-generation strategic mathematics (predict.ms2; docs/MULTISCALE2.md)."""
import random

from cam_live.predict.ms2 import (DelayModel, Evidence2, InfoGate, MilestoneModel, PolicyTest, Strategy2, decide2,
                                  estimate2, parse_generated2, relevance_tilt, returns_from, stopping_value2,
                                  strategy_goal2, time_pmf)


def test_strategy_text_and_goal_use_consequences_not_tools():
    s = Strategy2("s", "the feature is served by the managed platform", "the platform hosts it once deployed",
                  ["access granted", "deployment complete"], tools=["access.request", "platform.deploy"])
    assert "deployment complete" in s.text and "platform.deploy" not in s.text
    g = strategy_goal2("Get X working", s)
    assert "expected intermediate outcomes" in g and "platform.deploy" not in g


def test_parse_generated2_cross_family_tools():
    out = parse_generated2("STRATEGY: host it on the platform | WHY: it serves features | EXPECT: token; deployed | "
                           "TOOLS: access.request, platform.deploy, config | P: 70",
                           ["access.request", "platform.deploy", "config.set"], 3)
    assert len(out) == 1 and out[0].p0 == 0.7
    assert out[0].tools == ["access.request", "config.", "platform.deploy"]
    assert out[0].milestones == ["token", "deployed"]


def test_relevance_tilt_bounded_and_never_excludes():
    q = relevance_tilt([0.5, 0.3, 0.2], [1.0, 0.0, 0.0], 3.0)
    assert all(x > 0 for x in q)
    assert abs((q[0] / q[1]) / (0.5 / 0.3) - 3.0) < 1e-9


def test_censored_pursuits_are_not_failures():
    """Missing outcomes are censored: the cure model keeps effective-but-slow strategies possible."""
    d = DelayModel()
    for _ in range(8):
        d.observe(6)                    # effective strategies of this kind take 6 productive steps
    for _ in range(8):
        d.observe(None, 3)              # pursuits abandoned after 3 steps: uninformative about D > 3
    S = d.survival()
    assert S[5] > 0.75 and S[6] < 0.4
    e = estimate2(Evidence2(k_prod=4, k_max=4), 0.5, d, None, 0.95, 16, 0.0)
    assert e.p_eff > 0.45               # 4 steps without evidence is expected under a 6-step delay


def test_execution_failure_is_not_strategic_failure():
    d = DelayModel()
    poor = Evidence2(k_prod=0, k_max=0, attempts=4, exec_ok=0, exec_fail=4, last_exec_failed=True)
    e2 = estimate2(poor, 0.6, d, None, 0.95, 16, 0.0)
    assert abs(e2.p_eff - 0.6) < 1e-9 and e2.c_exec < 0.5
    # generation 1's confusion: failed attempts counted as steps without evidence lower effectiveness
    confused = Evidence2(k_prod=4, k_max=4, attempts=4, exec_ok=0, exec_fail=4)
    e1 = estimate2(confused, 0.6, d, None, 0.95, 16, 0.0, exec_split=False)
    assert e1.p_eff < e2.p_eff


def test_superficial_success_does_not_establish_a_strategy():
    m = MilestoneModel()
    ev = Evidence2(k_prod=3, k_max=3, attempts=3, exec_ok=3, milestones=["lab.setup.a", "lab.setup.b"])
    e0 = estimate2(ev, 0.5, DelayModel(), m, 0.95, 16, 0.0)
    e_none = estimate2(Evidence2(k_prod=3, k_max=3, attempts=3, exec_ok=3), 0.5, DelayModel(), m, 0.95, 16, 0.0)
    assert abs(e0.p_eff - e_none.p_eff) < 1e-9          # unlearned: intermediate successes carry no weight
    for _ in range(6):                                  # experience: "setup" occurs in failing and achieving pursuits,
        m.observe_pursuit(["lab.setup.a"], False)       # "core" only in achieving ones
        m.observe_pursuit(["lab.setup.a", "lab.core.x"], True)
    assert 0.6 < m.bf("lab.setup.a") < 1.4 and m.bf("lab.core.x") > 2.5
    e1 = estimate2(Evidence2(k_prod=3, k_max=3, milestones=["lab.core.x"]), 0.5, DelayModel(), m, 0.95, 16, 0.0)
    assert e1.p_eff > e_none.p_eff


def test_confirmed_failure_terminates():
    r = decide2([{"sid": "a", "v": 0.0, "sd": 0.0, "confirmed_fail": True}, {"sid": "b", "v": 0.3, "sd": 0.1}], "a",
                0.03, 1.0)
    assert r["kind"] == "terminate" and r["sid"] == "b"


def test_suspend_while_outcome_pending():
    r = decide2([{"sid": "a", "v": 0.6, "sd": 0.1, "complete": True, "pending": 1}, {"sid": "b", "v": 0.2, "sd": 0.1}],
                "a", 0.03, 1.0)
    assert r["kind"] == "suspend" and r["sid"] == "b"


def test_adapt_after_execution_failure():
    r = decide2([{"sid": "a", "v": 0.5, "sd": 0.1, "last_exec_failed": True}, {"sid": "b", "v": 0.3, "sd": 0.1}],
                "a", 0.03, 1.0)
    assert r["kind"] == "adapt"


def test_time_pmf_and_stopping():
    pt = time_pmf([(2, 1.0)], 0.5, 10)
    assert abs(sum(pt) - sum(pt[:11])) < 1e-12 and pt[1] == 0.0 and abs(pt[2] - 0.25) < 1e-9
    v, ps = stopping_value2(1.0, pt, 1.0, 10, 0.0)
    assert abs(v - sum(pt)) < 1e-9


def test_info_gate_decays_on_reading_streaks_and_reopens_on_action():
    g = InfoGate(decay=0.5, floor=0.05)
    assert g.factor() == 1.0
    g.after_info("install a", "install a")
    g.after_info("install a", "install b")             # a changed preference does not reopen it (noise at debug scale)
    assert abs(g.factor() - 0.25) < 1e-9
    g.after_action()                                   # acting on what was learned reopens it
    assert g.factor() == 1.0


def _policy_run(delta: float, n_obj: int, seed: int) -> float:
    """Each objective: 3 disagreement points; following the learned choice adds ``delta`` to the eventual return."""
    t = PolicyTest(alpha=0.05, q_min=0.5, k_rand=3, seed=seed, mode="points")
    rng = random.Random(seed)
    for _ in range(n_obj):
        gain = 0.0
        for k in range(3):
            i, q = t.choose(k, t.level(), 0.5, 0.5)
            gain += delta if i else 0.0
        y = min(1.0, max(0.0, 0.2 + gain + rng.uniform(-0.1, 0.1)))
        t.close([y, y, y])
    return t.level()


def test_policy_authority_earned_only_by_effectiveness():
    assert _policy_run(0.2, 80, 1) > 0.5              # a better strategic policy earns authority
    assert _policy_run(0.0, 80, 2) < 0.5              # an equal one does not
    assert _policy_run(-0.15, 80, 3) == 0.0           # a worse one never


def test_returns_from():
    assert returns_from([0.0, 1.0], 0.5) == [0.5, 1.0, 0.0]


def test_read_only_approach_loses_value_without_being_refuted():
    """Information decisions do not refute an approach, but an approach that only reads never reaches its outcome:
    its value falls with its productivity while its effectiveness stays."""
    d = DelayModel()
    fresh = estimate2(Evidence2(), 0.6, d, None, 0.95, 16, 0.0)
    reading = estimate2(Evidence2(n=6, info=6), 0.6, d, None, 0.95, 16, 0.0)
    assert abs(reading.p_eff - fresh.p_eff) < 1e-9
    assert reading.prod < 0.3 and reading.v < 0.5 * fresh.v


def test_parse_generated2_markdown():
    txt = ("Here are approaches:\n1. **STRATEGY:** the feature runs on our own service | **WHY:** its components "
           "pass the check | **EXPECT:** components healthy; route active | **TOOLS:** servicelab, config.set | "
           "**P:** 0.7\n- STRATEGY: host it on the platform | WHY: deployment serves it | TOOLS: platform.deploy | P: 55%")
    out = parse_generated2(txt, ["servicelab.install_cache", "config.set", "platform.deploy"], 3)
    assert [s.effect for s in out] == ["the feature runs on our own service", "host it on the platform"]
    assert out[0].tools == ["config.set", "servicelab."] and out[0].p0 == 0.7 and out[1].p0 == 0.55


def test_policy_remainder_mode_measures_the_policy():
    """A learned policy that is better only when it controls the rest of the objective (one deviation alone gains
    nothing): the remainder design earns authority, the per-point design does not."""
    def run(mode: str, seed: int) -> float:
        t = PolicyTest(alpha=0.05, q_min=0.5, seed=seed, mode=mode, k_rand=2)   # fair coins: test power only
        rng = random.Random(seed)
        for _ in range(120):
            picks = [t.choose(k, t.level(), 0.5, 0.5)[0] for k in range(3)]
            y = 0.35 + (0.25 if all(picks) else 0.0) + rng.uniform(-0.1, 0.1)
            t.close([y, y, y])
        return t.level()
    assert run("remainder", 1) > 0.9
    assert run("points", 1) < 0.5


def test_authority_raises_the_learned_policys_share():
    t = PolicyTest(alpha=0.05, q_min=0.2, seed=3)
    shares = []
    for lam in (0.0, 1.0):
        k = 0
        for _ in range(400):
            k += 1 if t.choose(0, lam, 0.5, 0.5)[0] else 0
            t.controller, t.points = None, []
        shares.append(k / 400)
    assert 0.15 < shares[0] < 0.25 and 0.75 < shares[1] < 0.85
