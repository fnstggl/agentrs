"""LA (predict.trust): estimators, provable bounds and the decision rule ``calibrated_residual``.

* KL trust region: KL(pi || pi0) <= budget exactly, KL nondecreasing in alpha, dKL/dalpha = alpha Var(V) (finite
  differences), pi = pi0 when the value is flat or the budget is 0, zero-prior candidates stay at 0;
* the reliability mixture: under the null its false-trust rate is below pi0 (1 - tau) / ((1 - pi0) tau) (Monte
  Carlo); it recovers from an early bad phase that a plain likelihood ratio does not;
* the off-policy increment is bounded and unbiased (exact enumeration); its test keeps type I error under the null;
* the experiment budget never exceeds rate_max * n + 1; the rate decays when raw knowledge underperforms;
* the baselines' predictive distributions are normalised; the relevance check validates a consistent family and
  contradicts an anti-related one; the whole state round-trips.
"""
from __future__ import annotations

import json
import math
import random
from types import SimpleNamespace

import pytest

from cam_live.contracts import OutcomeQuery
from cam_live.predict import trust as T


# ---------------------------------------------------------------------------------------------- KL trust region
def _rand_case(r, n=6):
    p0 = [r.random() + 0.05 for _ in range(n)]
    s = sum(p0)
    return [x / s for x in p0], [r.gauss(0, 1) for _ in range(n)]


def test_kl_tilt_respects_the_budget_and_is_monotone():
    r = random.Random(0)
    for _ in range(200):
        p0, v = _rand_case(r)
        budget = r.choice([0.01, 0.05, 0.1, 0.5, 2.0])
        p, a, k = T.kl_tilt(p0, v, budget, alpha_max=4.0)
        assert k <= budget + 1e-9 and 0.0 <= a <= 4.0
        assert abs(sum(p) - 1) < 1e-12
        assert abs(T.kl(p, p0) - k) < 1e-12
        if a < 4.0 - 1e-9:                           # the budget binds: the largest admissible alpha
            assert k == pytest.approx(budget, rel=1e-6, abs=1e-9)
        ks = [T.kl(T.tilt(p0, v, x), p0) for x in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]]
        assert all(b >= a_ - 1e-12 for a_, b in zip(ks, ks[1:]))


def test_kl_derivative_finite_differences():
    r = random.Random(1)
    for _ in range(50):
        p0, v = _rand_case(r)
        a = r.uniform(0.1, 3.0)
        h = 1e-5
        fd = (T.kl(T.tilt(p0, v, a + h), p0) - T.kl(T.tilt(p0, v, a - h), p0)) / (2 * h)
        pa = T.tilt(p0, v, a)
        m = sum(x * y for x, y in zip(pa, v))
        var = sum(x * (y - m) ** 2 for x, y in zip(pa, v))
        assert fd == pytest.approx(a * var, rel=1e-5, abs=1e-8)


def test_kl_tilt_identity_cases():
    p0 = [0.5, 0.3, 0.2, 0.0]
    assert T.kl_tilt(p0, [1.0, 1.0, 1.0, 5.0], 0.5, 4.0)[0] == p0          # flat on the support
    assert T.kl_tilt(p0, [3.0, -1.0, 0.0, 9.0], 0.0, 4.0)[0] == p0         # no budget
    p, _, _ = T.kl_tilt(p0, [0.0, 0.0, 0.0, 9.0], 1.0, 4.0)                 # zero-prior candidate stays at 0
    assert p[3] == 0.0
    p, a, _ = T.kl_tilt(p0, [-1.0, 0.0, 2.0, 0.0], 1.0, 4.0)
    assert p[2] > p0[2] and a > 0


# ---------------------------------------------------------------------------------------------- reliability
def test_start_mixture_false_trust_rate_below_bound():
    """Null: y ~ Bernoulli(0.5) = the reference; the 'model' predicts a random q_t (a fixed noisy function).
    P(exists t <= 300: rho_t >= tau) <= pi0 (1 - tau) / ((1 - pi0) tau)."""
    pi0, tau = 0.05, 0.5
    bound = pi0 * (1 - tau) / ((1 - pi0) * tau)
    r = random.Random(2)
    hits, runs = 0, 600
    for _ in range(runs):
        e = T.StartMixture(pi0, 12)
        hit = False
        for _t in range(300):
            y = r.random() < 0.5
            q = min(0.95, max(0.05, 0.5 + r.gauss(0, 0.15)))
            e.update(T.bernoulli_logp(q, y) - math.log(0.5))
            hit = hit or e.reliability >= tau
        hits += hit
    assert hits / runs <= bound + 3 * math.sqrt(bound * (1 - bound) / runs)


def test_start_mixture_recovers_after_an_early_bad_phase():
    r = random.Random(3)
    e = T.StartMixture(0.05, 12)
    cum = 0.0
    for t in range(150):
        y = r.random() < 0.8
        q = 0.2 if t < 60 else 0.8                       # wrong for 60 outcomes, then right (the truth is 0.8)
        x = T.bernoulli_logp(q, y) - math.log(0.5)       # reference: 0.5
        e.update(x)
        cum += x
    assert cum < 0                                       # a plain likelihood ratio from t = 0 still distrusts it
    assert e.reliability > 0.9


def test_reliability_shrinks_to_parent_and_starts_conservative():
    cal = T.LocalCalibrator(0.05, 12, 8.0)
    assert cal.reliability("m", "op", 0) == pytest.approx(0.05)
    r = random.Random(4)
    for t in range(80):                                   # a model that knows which actions succeed (region 0)
        q = 0.9 if t % 2 else 0.1                         # the reference knows only the overall rate (~0.5)
        y = float(r.random() < q)
        cal.observe("m", "binary", "op", f"k{t % 2}", 0, T.bernoulli_logp(q, y), y, q)
    assert cal.reliability("m", "op", 0) > 0.9
    # an unseen region of the same operation inherits the parent's reliability, not the prior
    assert cal.reliability("m", "op", 5) == pytest.approx(cal.reliability("m", "op", 0), abs=0.05)
    sk = cal.skill()["m"]
    assert sk["n"] == 80 and "gain_vs_hier" in sk and "gain_vs_last" in sk


def test_a_model_worse_than_the_reference_gets_no_trust():
    cal = T.LocalCalibrator(0.05, 12, 8.0)
    r = random.Random(5)
    for _ in range(100):
        y = float(r.random() < 0.5)
        cal.observe("m", "binary", "op", "k", 0, T.bernoulli_logp(0.9 if y < 0.5 else 0.1, y), y, 0.5)
    rho_raw, rho_cal = cal.reliabilities("m", "op", 0)
    assert rho_raw < 0.01                                 # the registered (confidently wrong) forecasts: no trust
    assert rho_raw + rho_cal <= 0.05                      # the recalibration at a constant x knows nothing either
    assert cal.skill()["m"]["auc"] is not None


def test_calibration_map_rescales_an_informative_but_miscalibrated_model():
    """The model's means are informative but on the wrong scale (y ~ 4 x + noise): the registered forecast loses to
    the reference, its online recalibration wins and carries the trust."""
    cal = T.LocalCalibrator(0.05, 12, 8.0)
    r = random.Random(11)
    for t in range(120):
        x = r.choice([0.2, 0.5, 1.0, 1.5])
        y = max(0, round(4 * x + r.gauss(0, 0.5)))
        cal.observe("u.{action}", "count", "op", f"k{x}", 0, T.count_logp(x, x * 1.01 + 1e-3, y), y, x)
    rho_raw, rho_cal = cal.reliabilities("u.{action}", "op", 0)
    assert rho_cal > 0.9 and rho_raw < 0.05
    assert cal.slope("u.{action}") == pytest.approx(4.0, abs=0.5)
    assert cal.calibrated("u.{action}", 1.5) - cal.calibrated("u.{action}", 0.2) == pytest.approx(5.2, abs=0.8)


# ---------------------------------------------------------------------------------------------- baselines
def test_baseline_distributions_are_normalised():
    for m, v in [(0.3, 0.3), (2.0, 2.0), (2.0, 7.0), (6.5, 20.0)]:
        assert sum(math.exp(T.count_logp(m, v, k)) for k in range(400)) == pytest.approx(1.0, abs=1e-6)
    xs = [i * 0.01 - 60 for i in range(12000)]
    assert sum(math.exp(T.student_logp(1.0, 2.0, 3.0, x)) * 0.01 for x in xs) == pytest.approx(1.0, abs=2e-3)
    for p in (0.1, 0.7):
        assert math.exp(T.bernoulli_logp(p, 1)) + math.exp(T.bernoulli_logp(p, 0)) == pytest.approx(1.0)
    b = T.FamilyBaselines("count")
    for y in [0, 3, 5, 2, 0, 7]:
        b.add(y, "op", "a" if y else "b")
    for w in ("reference", "hier", "last"):
        assert sum(math.exp(b.logp(w, k, "op", "a")) for k in range(400)) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------------------------- off-policy test
def test_policy_increment_is_bounded_and_unbiased():
    r = random.Random(6)
    for _ in range(100):
        n = 5
        p0, _ = _rand_case(r, n)
        pt, _ = _rand_case(r, n)
        pb = [0.5 * a + 0.5 * b for a, b in zip(pt, p0)]
        y = [r.uniform(-1, 1) for _ in range(n)]
        bmax = max(abs(a - c) / q for a, c, q in zip(pt, p0, pb))
        exp = sum(pb[i] * T.PolicyComparison.increment(pt, p0, pb, i, y[i]) for i in range(n))
        truth = sum((a - c) * yy for a, c, yy in zip(pt, p0, y)) / bmax
        assert exp == pytest.approx(truth, abs=1e-12)
        assert all(-1 <= T.PolicyComparison.increment(pt, p0, pb, i, y[i]) <= 1 for i in range(n))
        assert bmax <= 2 + 1e-12                         # the balance mixture bounds the importance weights


def test_doubly_robust_increment_is_bounded_and_unbiased_for_any_control_variate():
    r = random.Random(15)
    for _ in range(100):
        n = 5
        p0, _ = _rand_case(r, n)
        pt, _ = _rand_case(r, n)
        pb = [0.5 * a + 0.5 * b for a, b in zip(pt, p0)]
        y = [r.uniform(-1, 1) for _ in range(n)]
        m = [r.uniform(-1, 1) for _ in range(n)]
        xs = [T.PolicyComparison.increment(pt, p0, pb, i, y[i], m) for i in range(n)]
        dm = sum((a - c) * v for a, c, v in zip(pt, p0, m))
        b = max(abs(dm - (a - c) / q * v) + abs(a - c) / q for a, c, q, v in zip(pt, p0, pb, m))
        truth = sum((a - c) * yy for a, c, yy in zip(pt, p0, y)) / b
        for i in range(n):                                # the bound is attained: some (action, outcome) hits +-1
            for yy in (-1.0, 1.0):
                assert abs(T.PolicyComparison.increment(pt, p0, pb, i, yy, m)) <= 1 + 1e-12
        assert sum(q * x for q, x in zip(pb, xs)) == pytest.approx(truth, abs=1e-12)
        assert all(-1 <= x <= 1 for x in xs)


def test_policy_comparison_type_one_error_and_power():
    r = random.Random(7)
    rejected, runs = 0, 400
    for _ in range(runs):                                # null: the outcome does not depend on the action
        pc = T.PolicyComparison(0.5)
        for _t in range(150):
            p0, _ = _rand_case(r, 4)
            pt, _ = _rand_case(r, 4)
            pb = [0.5 * a + 0.5 * b for a, b in zip(pt, p0)]
            i = r.choices(range(4), pb)[0]
            x = T.PolicyComparison.increment(pt, p0, pb, i, r.uniform(-1, 1))
            if x is not None:
                pc.update(x)
            if pc.better.rejected:
                break
        rejected += pc.better.rejected
    assert rejected / runs <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / runs)
    pc = T.PolicyComparison(0.5)                         # alternative: the target prefers the better action
    for _t in range(150):
        p0 = [0.25] * 4
        pt = [0.55, 0.15, 0.15, 0.15]
        pb = [0.5 * a + 0.5 * b for a, b in zip(pt, p0)]
        i = r.choices(range(4), pb)[0]
        pc.update(T.PolicyComparison.increment(pt, p0, pb, i, 0.8 if i == 0 else -0.2 + r.uniform(-0.2, 0.2)))
    assert pc.better.rejected and not pc.worse.rejected


# ---------------------------------------------------------------------------------------------- experiment budget
def test_experiment_budget_hard_cap_and_decay():
    for rate in (0.05, 0.1, 0.15, 1.0):
        b = T.ExperimentBudget(rate, min(0.02, rate), seed=1)
        for n in range(1, 3000):
            b.draw(1.0)
            assert b.n_exp <= rate * b.n_eligible + 1
    b = T.ExperimentBudget(0.1, 0.02)
    assert b.rate(1.0) == 0.1 and b.rate(2.0) == pytest.approx(0.05) and b.rate(100.0) == 0.02
    b2 = T.ExperimentBudget(0.1, 0.02, seed=3)
    for _ in range(4000):
        b2.draw(10.0)
    assert b2.n_exp / b2.n_eligible == pytest.approx(0.02, abs=0.01)


# ---------------------------------------------------------------------------------------------- relevance
def test_relevance_check():
    good, bad, noise = T.RelevanceCheck(), T.RelevanceCheck(), T.RelevanceCheck()
    r = random.Random(8)
    v = vb = vn = 0.0
    for k in range(8):
        y = r.randrange(1, 12)
        for c in (good, bad, noise):
            c.add_outcome(y)
        v += y                                            # the verified total moves with the family's outcomes
        vb -= y                                           # ... against them
        vn += r.randrange(0, 12)                          # ... unrelated
        good.verified(v, k + 1.0)
        bad.verified(vb, k + 1.0)
        noise.verified(vn, k + 1.0)
    assert good.status == "validated"
    assert bad.status == "contradicted"
    assert noise.posterior()[1] > good.posterior()[1]     # an unrelated family stays uncertain
    n = len(good.segments)
    good.verified(0.0, 100.0, "next objective")           # a new objective's metric starts again at 0: no segment
    assert len(good.segments) == n
    st = T.RelevanceCheck.from_state(json.loads(json.dumps(good.state_dict())))
    assert st.status == "validated" and st.posterior() == pytest.approx(good.posterior())


# ---------------------------------------------------------------------------------------------- the rule
def _ev(op, args, preds, prior, feasible=True, region=0):
    action = SimpleNamespace(operation=op, arguments=args, action_id=f"a_{op}_{json.dumps(args, sort_keys=True)}")
    ps = [SimpleNamespace(prediction_id=f"p{i}_{action.action_id}",
                          query=OutcomeQuery(query_id=f"q{i}", kind="count" if goal else "binary", horizon_s=0.0,
                                             issued_at=0.0, goal_relevant=goal,
                                             metric=f"units.from.{action.action_id}" if goal else "action.succeeded"),
                          dist=SimpleNamespace(family="neg_binomial" if goal else "bernoulli", mean=m, epistemic_std=s),
                          action_id=action.action_id)
          for i, (goal, m, s) in enumerate(preds)]
    return SimpleNamespace(action=action, predictions=ps, feasible=feasible,
                           extras={"prior_logp": prior, "la_region": float(region)})


def _evs(means, priors, feasible=None):
    feasible = feasible or [True] * len(means)
    return [_ev("run", {"k": i}, [(True, m, 0.5), (False, 0.7, 0.1)], p, f)
            for i, (m, p, f) in enumerate(zip(means, priors, feasible))]


def test_untrusted_knowledge_barely_moves_the_prior_and_flat_knowledge_not_at_all():
    la = T.EarnedTrust(T.TrustConfig())
    evs = _evs([1.0, 1.0, 1.0, 1.0], [0.0, -1.0, -2.0, -0.5])
    p, info = la.decide(evs, [e.extras["prior_logp"] for e in evs], [True] * 4)
    assert info["pi_learned"] == info["pi0"]              # no outcome of the family yet: Q = 0
    assert p == T.sharpen(info["pi0"], la.cfg.follow_temperature)
    la.cal.observe("units.from.{action}", "count", "run", "x", 0, -2.0, 1.0)      # one outcome, rho ~ pi0
    evs = _evs([1.0, 9.0, 1.0, 1.0], [0.0, -1.0, -2.0, -0.5])
    p, info = la.decide(evs, [e.extras["prior_logp"] for e in evs], [True] * 4)
    assert info["kl"] <= la.cfg.kl0 + 1e-12
    assert max(abs(a - b) for a, b in zip(info["pi_learned"], info["pi0"])) < 0.2
    assert all(r == pytest.approx(0.05, abs=0.02) for r in info["reliability"])


def test_trusted_goal_knowledge_moves_the_choice_within_the_budget_and_never_to_infeasible():
    cfg = T.TrustConfig()
    la = T.EarnedTrust(cfg)
    r = random.Random(9)
    for _ in range(60):                                   # a reliable count model of the family
        y = r.choice([0, 1, 7, 8])
        la.cal.observe("units.from.{action}", "count", "run", f"k{y}", 0, T.count_logp(y + 0.1, y + 0.5, y), y)
    evs = _evs([1.0, 8.0, 1.0, 9.0], [0.0, -0.5, -0.2, 0.0], feasible=[True, True, True, False])
    p, info = la.decide(evs, [e.extras["prior_logp"] for e in evs], [e.feasible for e in evs])
    assert p[3] == 0.0 and info["pi0"][3] == 0.0
    assert p[1] > info["pi0"][1]
    assert info["kl"] <= info["kl_budget"] + 1e-12 and info["kl_budget"] == cfg.kl0      # unvalidated: capped
    assert not info["experiment"]


def test_experiment_decisions_are_explicit_mixtures_over_authorized_candidates():
    la = T.EarnedTrust(T.TrustConfig(experiments=True, exp_rate=1.0, exp_min_rate=1.0))
    la.cal.observe("units.from.{action}", "count", "run", "x", 0, -2.0, 1.0)
    evs = _evs([1.0, 8.0, 1.0, 9.0], [0.0, -0.5, -0.2, 0.0], feasible=[True, True, True, False])
    p, info = la.decide(evs, [e.extras["prior_logp"] for e in evs], [e.feasible for e in evs])
    assert info["experiment"] and p[3] == 0.0
    assert p == pytest.approx([0.5 * a + 0.5 * b for a, b in zip(info["pi_experimental"], info["pi0"])])
    la2 = T.EarnedTrust(T.TrustConfig(experiments=True, exp_rate=1.0, exp_min_rate=1.0))
    la2.experiments_allowed = False                       # the task forbids experiments
    _, info2 = la2.decide(evs, [e.extras["prior_logp"] for e in evs], [e.feasible for e in evs])
    assert not info2["experiment"]


def test_note_refresh_close_and_round_trip():
    la = T.EarnedTrust(T.TrustConfig())
    evs = _evs([1.0, 3.0], [0.0, -0.5])
    p, info = la.decide(evs, [0.0, -0.5], [True, True])
    la.note("dec1", 1, p, evs, info)

    class Reg:
        def __init__(self):
            self.recs = {}

        def get(self, pid):
            return self.recs[pid]
    reg = Reg()
    for pr in evs[1].predictions:
        reg.recs[pr.prediction_id] = SimpleNamespace(resolved_at=None)
    assert la.refresh(reg) == 0 and "dec1" in la.pending
    for pr in evs[1].predictions:
        goal = pr.query.goal_relevant
        reg.recs[pr.prediction_id] = SimpleNamespace(resolved_at=1.0, resolved_value=4.0 if goal else 1.0,
                                                     resolved_status="observed", nll=1.7)
    assert la.refresh(reg) == 2 and "dec1" not in la.pending
    assert la.history[-1]["y"] == 4.0
    d = json.loads(json.dumps(la.state_dict()))
    la2 = T.EarnedTrust(T.TrustConfig())
    la2.load_state_dict(d)
    assert la2.summary()["skill"] == la.summary()["skill"]
    assert la2.scale.sd == pytest.approx(la.scale.sd)


def test_two_forecaster_calibrator_false_trust_rate_below_bound():
    """Null: the outcome is drawn from the calibrator's own reference forecaster (the family's running rate
    with its pseudo-count), the registered model and its recalibration are noise around it. The total trust
    rho_raw + rho_cal of the family level exceeds tau with probability <= pi0 (1 - tau) / ((1 - pi0) tau)."""
    pi0, tau = 0.05, 0.5
    bound = pi0 * (1 - tau) / ((1 - pi0) * tau)
    r = random.Random(12)
    hits, runs = 0, 300
    for _ in range(runs):
        cal = T.LocalCalibrator(pi0, 12, 8.0)
        hit = False
        for _t in range(120):
            b = cal.base.get("m")
            p_ref = b._g_mean() if b is not None else 0.5        # the reference's predictive probability
            y = float(r.random() < p_ref)
            q = min(0.95, max(0.05, p_ref + r.gauss(0, 0.15)))
            cal.observe("m", "binary", "op", "k", 0, T.bernoulli_logp(q, y), y, q)
            hit = hit or cal.reliability("m", "op", 0) >= tau
        hits += hit
    assert hits / runs <= bound + 3 * math.sqrt(bound * (1 - bound) / runs)


# ---------------------------------------------------------------------------------------------- value model Q
def test_value_model_relevance_is_learned_from_realised_consequences_with_sign():
    vm = T.ValueModel(min_obs=8)
    vm.note_family("units.{action}", True, 0.0)
    for f in ("ok", "refused", "noise"):
        vm.note_family(f, False, 0.5)
    r = random.Random(13)
    for _ in range(60):
        refused = float(r.random() < 0.3)
        ok = 1.0 - refused
        noise = float(r.random() < 0.5)
        g = ok * r.choice([0, 2, 4, 6])                  # refused runs produce nothing
        vm.add({"units.{action}": 3.0 * ok, "ok": 0.7, "refused": 0.3, "noise": 0.5},
               {"ok": ok, "refused": refused, "noise": noise}, g)
    rel = vm.relevance()
    assert rel["ok"]["status"] == "validated+" and rel["refused"]["status"] == "validated-"
    assert rel["noise"]["status"] == "unvalidated"
    coef = vm.coefficients()
    assert "units.{action}" in coef and "noise" not in coef
    draws = [vm.coefficients(sample=True, rng=random.Random(k)) for k in range(5)]
    assert all("noise" in d for d in draws)                # experiments may test an unvalidated proxy


def test_value_model_stacking_does_not_double_count():
    """The undeclared prediction carries the same information as the declared one: its stacking weight stays
    near 0 and the declared weight near 1."""
    vm = T.ValueModel(min_obs=8)
    vm.note_family("units.{action}", True, 0.0)
    vm.note_family("ok", False, 0.5)
    r = random.Random(14)
    for _ in range(200):
        p_ok = r.choice([0.1, 0.5, 0.9])
        mu = 4.0 * p_ok
        ok = float(r.random() < p_ok)
        vm.add({"units.{action}": mu, "ok": p_ok}, {"ok": ok}, ok * 4.0 + r.gauss(0, 0.5))
    fit = vm.summary()["value_coef"]
    assert fit["units.{action}"][0] + fit["ok"][0] / 4.0 == pytest.approx(1.0, abs=0.15)   # one combined weight
    st = T.ValueModel()
    st.load_state_dict(json.loads(json.dumps(vm.state_dict())))
    assert {k: v[0] for k, v in st.summary()["value_coef"].items()} == pytest.approx({k: v[0] for k, v in fit.items()})


def test_tests_apply_increments_in_decision_order():
    la = T.EarnedTrust(T.TrustConfig())
    evs = _evs([1.0, 3.0], [0.0, -0.5])
    for k in range(3):
        p, info = la.decide(evs, [0.0, -0.5], [True, True])
        la.note(f"d{k}", 1, p, evs, info)

    class Reg:
        recs = {}

        def get(self, pid):
            return self.recs[pid]
    reg = Reg()
    # the three notes share prediction ids (same candidates): resolve them all at once, then check the order
    for pr in evs[1].predictions:
        reg.recs[pr.prediction_id] = SimpleNamespace(resolved_at=1.0, resolved_value=2.0, resolved_status="observed",
                                                     nll=1.0)
    la.pending["d0"]["age"] = 0
    first = la.pending.pop("d0")                          # d0's outcome is late
    la.refresh(reg)
    assert [h["decision_id"] for h in la.history] == []   # d1, d2 wait for d0
    la.pending["d0"] = first
    la.refresh(reg)
    assert [h["decision_id"] for h in la.history] == ["d0", "d1", "d2"]


def test_a_declared_family_keeps_its_prior_weight_before_it_appears_in_an_observation():
    vm = T.ValueModel()
    vm.note_family("level", True, 0.0)
    for k in range(5):                                    # decisions without the attributed family (e.g. reads)
        vm.add({"level": 0.0}, {}, 0.0)
    vm.note_family("units.{action}", True, 0.0)
    assert vm.coefficients()["units.{action}"] == 1.0
    assert "units.{action}" in vm.coefficients(sample=True, rng=random.Random(0))


def test_unobservable_level_outcome_does_not_hide_the_observed_attributed_one():
    la = T.EarnedTrust(T.TrustConfig())
    ev = _ev("run", {"k": 1}, [(True, 3.0, 0.5)], 0.0)
    # a second declared goal prediction of the objective metric's level (no action placeholder)
    lvl = SimpleNamespace(prediction_id="p_level", query=OutcomeQuery(query_id="ql", kind="count", horizon_s=0.0,
                                                                     issued_at=0.0, goal_relevant=True,
                                                                     metric="total"),
                          dist=SimpleNamespace(family="neg_binomial", mean=10.0, epistemic_std=1.0), action_id="x")
    ev.predictions.append(lvl)
    p, info = la.decide([ev], [0.0], [True])
    la.note("d", 0, p, [ev], info)

    class Reg:
        def get(self, pid):
            if pid == "p_level":
                return SimpleNamespace(resolved_at=1.0, resolved_value=None, resolved_status="unobservable", nll=None)
            return SimpleNamespace(resolved_at=1.0, resolved_value=4.0, resolved_status="observed", nll=1.5)
    la.refresh(Reg())
    assert la.history and la.history[-1]["y"] == 4.0
    assert len(la.value.val) == 1                          # the decision taught Q (the level part unknown, not 0)


def test_a_decision_whose_outcome_never_arrives_does_not_stall_the_tests():
    la = T.EarnedTrust(T.TrustConfig(max_lag=3))
    evs = _evs([1.0, 3.0], [0.0, -0.5])

    class Reg:
        def __init__(self):
            self.ok = set()

        def get(self, pid):
            if pid in self.ok:
                return SimpleNamespace(resolved_at=1.0, resolved_value=2.0, resolved_status="observed", nll=1.0)
            return SimpleNamespace(resolved_at=None)
    reg = Reg()
    p, info = la.decide(evs, [0.0, -0.5], [True, True])
    la.note("never", 1, p, evs, info)                     # its predictions never resolve
    evs2 = [_ev("run", {"k": 10 + i}, [(True, 2.0, 0.5)], 0.0) for i in range(2)]
    for k in range(6):
        p, info = la.decide(evs2, [0.0, 0.0], [True, True])
        la.note(f"d{k}", 0, p, evs2, info)
        reg.ok |= {pr.prediction_id for pr in evs2[0].predictions}
        la.refresh(reg)
    assert "never" not in la.pending
    assert [h["decision_id"] for h in la.history][:2] == ["d0", "d1"]


def test_q_is_fitted_on_its_own_families_so_an_excluded_collinear_one_does_not_take_its_weight():
    vm = T.ValueModel(min_obs=8)
    vm.note_family("units.{action}", True, 0.0)
    vm.note_family("new", False, 0.5)
    r = random.Random(16)
    for _ in range(80):
        run = r.random() < 0.5
        x = {"units.{action}": 3.0 if run else 0.0, "new": 0.9 if run else 0.1}    # collinear features
        g = float(r.choice([0, 2, 4, 6])) if run else 0.0
        vm.add(x, {"new": float(run)}, g)
    vm.rel.names.clear()                                   # relevance of "new" not validated (no realised data)
    vm._rel_cache = None
    coef = vm.coefficients()
    assert set(coef) == {"units.{action}"} and coef["units.{action}"] == pytest.approx(1.0, abs=0.25)


def test_an_attributed_outcome_the_environment_never_declares_is_zero_not_pending():
    la = T.EarnedTrust(T.TrustConfig())
    evs = _evs([1.0, 3.0], [0.0, -0.5])
    p, info = la.decide(evs, [0.0, -0.5], [True, True])
    la.note("refused", 1, p, evs, info)
    assert la.result("refused", set()) == 1                # a refused run: no outcome declared, nothing produced

    class Reg:
        def get(self, pid):
            return SimpleNamespace(resolved_at=1.0, resolved_value=1.0, resolved_status="observed", nll=0.5)
    la.refresh(Reg())
    assert "refused" not in la.pending and la.history[-1]["y"] == 0.0


def test_calibration_map_rescues_an_overconfident_binary_model_and_never_diverges():
    """Logits inflated x5 (a head overconfident on unseen operations, ranking right): the registered forecast loses
    to the reference, its recalibration (damped Newton, never diverging) approaches slope 1/5 and wins."""
    cal = T.LocalCalibrator(0.05, 12, 8.0)
    r = random.Random(17)
    for t in range(300):
        tp = r.choice([0.3, 0.7])
        y = float(r.random() < tp)
        p = 1 / (1 + math.exp(-5 * math.log(tp / (1 - tp))))
        cal.observe("ok", "binary", "op", "k", 0, T.bernoulli_logp(p, y), y, p)
    sk = cal.skill()["ok"]
    assert sk["gain_vs_reference"] < 0 < sk["cal_gain_vs_reference"]
    assert 0.05 < cal.slope("ok") < 0.5
    rho_raw, rho_cal = cal.reliabilities("ok", "op", 0)
    assert rho_cal > 0.5 > rho_raw


def test_count_calibration_map_never_makes_an_outcome_impossible():
    cm = T.CalibrationMap("count")
    for _ in range(3):
        cm.add(2.0, 3.0)                                  # identical pairs: zero empirical variance
    assert cm.logp(2.0, 0.0) > -10.0 and cm.logp(2.0, 9.0) > -20.0
    cal = T.LocalCalibrator()
    r = random.Random(18)
    worst = 0.0
    for _ in range(80):
        lam = r.choice([0.5, 3.0, 6.0])
        y = sum(1 for _ in range(30) if r.random() < lam / 30)
        out = cal.observe("u.{action}", "count", "op", "k", 0, T.count_logp(lam, lam, y), y, lam)
        worst = min(worst, out["log_lr_cal"])
    assert worst > -15.0


def test_conditional_relevance_of_execution_through_the_attributed_consequence():
    """Reads always execute and produce nothing; runs produce units only when they execute. 'Executed' is not
    marginally associated with the goal signal, but it is through the attributed consequence (interaction)."""
    vm = T.ValueModel(min_obs=8)
    vm.note_family("units.{action}", True, 0.0)
    r = random.Random(19)
    for _ in range(80):
        run = r.random() < 0.5
        ok = 1.0 if not run else float(r.random() < 0.5)
        xd = 3.0 if run else 0.0
        g = (r.choice([2, 3, 4]) if (run and ok) else 0.0)
        real = {"ok": ok, T.DECLARED_KEY: xd, "ok" + T.INTERACTION: ok * xd}
        vm.add({"units.{action}": xd, "ok": 0.75, "ok" + T.INTERACTION: 0.75 * xd}, real, g)
    rel = vm.relevance()
    assert rel["ok"]["status"] == "unvalidated" or abs(rel["ok"]["r"]) < 1.0
    assert rel["ok" + T.INTERACTION]["status"] == "validated+"
    assert "ok" + T.INTERACTION in vm.coefficients()


# ---------------------------------------------------------------------------------------------- relevance transfer
def _trained_value_state(sign=1.0, n=80, seed=20):
    """An EarnedTrust whose value model validated 'ok*declared' with the given sign."""
    la = T.EarnedTrust(T.TrustConfig())
    vm = la.value
    vm.note_family("units.{action}", True, 0.0)
    r = random.Random(seed)
    for _ in range(n):
        run = r.random() < 0.6
        ok = 1.0 if not run else float(r.random() < 0.5)
        xd = 3.0 if run else 0.0
        g = (r.choice([2, 3, 4]) if (run and (ok if sign > 0 else 1 - ok)) else 0.0)
        vm.add({"units.{action}": xd, "ok" + T.INTERACTION: 0.7 * xd},
               {"ok": ok, T.DECLARED_KEY: xd, "ok" + T.INTERACTION: ok * xd}, g)
    return la


def test_transferred_relevance_is_a_bounded_prior_and_off_by_default():
    old = _trained_value_state(+1.0)
    assert old.value.relevance()["ok" + T.INTERACTION]["status"] == "validated+"
    new_off = T.EarnedTrust(T.TrustConfig())
    assert new_off.transfer_from(old.state_dict())                     # priors recorded ...
    assert "ok" + T.INTERACTION not in new_off.value.coefficients()    # ... but unused unless the flag is on
    new = T.EarnedTrust(T.TrustConfig(relevance_transfer=True))
    got = new.transfer_from(old.state_dict())
    pm, psd = got["ok" + T.INTERACTION]["relevance_prior"]
    m_old = old.value.relevance()["ok" + T.INTERACTION]["r"]
    assert pm == pytest.approx(0.5 * m_old) and psd > old.value.relevance()["ok" + T.INTERACTION]["sd"]
    new.value.note_family("units.{action}", True, 0.0)
    rel = new.value.relevance()
    assert rel["ok" + T.INTERACTION]["status"] == "transferred+"
    coef = new.value.coefficients()
    assert "ok" + T.INTERACTION in coef and new.value.transferred_only(coef)


def test_a_transferred_prior_contradicted_by_the_new_objective_is_dropped():
    old = _trained_value_state(+1.0)
    new = T.EarnedTrust(T.TrustConfig(relevance_transfer=True))
    new.transfer_from(old.state_dict())
    new.value.note_family("units.{action}", True, 0.0)
    flipped = _trained_value_state(-1.0, seed=21)                       # executing now prevents the units
    for (xr, g), (xv, _) in zip(flipped.value.rel.obs, flipped.value.val.obs):
        new.value.add(xv, xr, g)
    rel = new.value.relevance()
    assert "ok" + T.INTERACTION in new.value.dropped
    assert not rel["ok" + T.INTERACTION]["status"].startswith("transferred")
    assert rel["ok" + T.INTERACTION]["status"] in ("validated-", "unvalidated")


def test_digest_lists_only_reliable_predictions_as_data():
    la = T.EarnedTrust(T.TrustConfig(digest=True))
    evs = _evs([1.0, 8.0], [0.0, 0.0])
    la.decide(evs, [0.0, 0.0], [True, True])
    assert la.digest_text() == ""                          # nothing reliable yet
    r = random.Random(22)
    for t in range(80):                                    # a reliable count model of the attributed family
        y = r.choice([0, 1, 7, 8])
        la.cal.observe("units.from.{action}", "count", "run", f"k{y}", 0, T.count_logp(y + 0.1, y + 0.5, y), y, y)
    la.decide(evs, [0.0, 0.0], [True, True])
    txt = la.digest_text()
    assert "predicted goal-relevant outcome of run" in txt and "reliability" in txt
    assert txt.splitlines()[0].find('{"k": 1}') > 0          # the highest predicted consequence first


# ------------------------------------------------------------------- pi0 over the offered set (OC selection defect)
def _act(op, args, prov):
    return SimpleNamespace(operation=op, arguments=args, provenance=prov, steps=[])


def test_classes_give_near_duplicate_variants_their_operation_prior_once():
    gen = _act("write", {"c": 1}, "backbone")
    one = [gen, _act("wait", {"s": 0}, "schema_walker")]
    three = one + [_act("wait", {"s": 0, "b": True}, "schema_walker"), _act("wait", {"s": 0, "b": False}, "schema_walker")]
    lp1, lp3 = [-0.1, -1.3], [-0.1, -1.3, -1.33, -1.36]
    flat3, _ = T.prior_distribution(lp3, [True] * 4, three, pool="flat")
    c1, _ = T.prior_distribution(lp1, [True] * 2, one, pool="classes")
    c3, info = T.prior_distribution(lp3, [True] * 4, three, pool="classes")
    assert info["classes"] == 2 and sum(c3) == pytest.approx(1.0)
    assert sum(c3[1:]) == pytest.approx(c1[1]) and c3[0] == pytest.approx(c1[0])   # duplicates add no mass
    assert sum(flat3[1:]) > 2 * c1[1]                                               # the flat prior's defect
    assert c3[1] > c3[2] > c3[3]                                                     # split by the members' scores


def test_generated_prior_is_a_dirichlet_posterior_over_the_backbones_own_calls():
    acts = [_act("write", {"c": 1}, "backbone"), _act("python", {"c": 2}, "backbone+skill"),
            _act("wait", {"s": 0}, "schema_walker"), _act("inspect", {"w": "x"}, "schema_walker"),
            _act("click", {"i": 3}, "grounded")]
    lp, feas = [-0.4, -1.5, -0.5, -7.0, -2.0], [True, True, True, True, False]
    ps, _ = T.prior_distribution(lp, feas, acts, pool="classes")
    for m in (0.5, 1.0, 2.0):
        p, info = T.prior_distribution(lp, feas, acts, pool="generated", strength=m)
        assert info["generated"] == 2 and sum(p) == pytest.approx(1.0) and p[4] == 0.0
        for i in (0, 1):
            assert p[i] == pytest.approx((m * ps[i] + 1.0) / (m + 2.0))
        for i in (2, 3):                                  # walker-only: only their share of the scored prior
            assert p[i] == pytest.approx(m * ps[i] / (m + 2.0))
    big, _ = T.prior_distribution(lp, feas, acts, pool="generated", strength=1e9)
    assert big == pytest.approx(ps)                       # m -> infinity: the scored prior
    walk = [_act("wait", {"s": 0}, "schema_walker"), _act("inspect", {"w": "x"}, "schema_walker")]
    p, info = T.prior_distribution([-0.5, -7.0], [True, True], walk, pool="generated")
    assert info["generated"] == 0 and p == pytest.approx(T.prior_distribution([-0.5, -7.0], [True, True], walk,
                                                                              pool="classes")[0])
    with pytest.raises(ValueError):
        T.prior_distribution(lp, feas, acts, pool="nope")


def test_sharpen_and_the_follow_temperature_of_the_rule():
    assert T.sharpen([0.2, 0.5, 0.3], 1.0) == [0.2, 0.5, 0.3]
    assert T.sharpen([0.2, 0.5, 0.3], 0.0) == [0.0, 1.0, 0.0]
    assert T.sharpen([0.4, 0.4, 0.2, 0.0], 0.0) == [0.5, 0.5, 0.0, 0.0]
    h = T.sharpen([0.2, 0.5, 0.3], 0.5)
    assert h == pytest.approx([0.04 / 0.38, 0.25 / 0.38, 0.09 / 0.38])
    evs = _evs([1.0, 1.0, 1.0], [0.0, -1.0, -2.0])
    la = T.EarnedTrust(T.TrustConfig(follow_temperature=0.0))
    p, info = la.decide(evs, [0.0, -1.0, -2.0], [True] * 3)
    assert p == [1.0, 0.0, 0.0] and info["pi_rule"] == info["pi0"]    # no authority: pi0's mode
    la = T.EarnedTrust(T.TrustConfig(follow_temperature=0.0, experiments=True, exp_rate=1.0, exp_min_rate=1.0))
    la.cal.observe("units.from.{action}", "count", "run", "x", 0, -2.0, 1.0)
    p, info = la.decide(evs, [0.0, -1.0, -2.0], [True] * 3)
    assert info["experiment"] and "pi_rule" not in info                # experiments are never sharpened
    assert p == pytest.approx([0.5 * a + 0.5 * b for a, b in zip(info["pi_experimental"], info["pi0"])])


def test_the_default_rule_follows_the_backbones_own_calls_not_walker_variants():
    """OC obj01 decision 0 (CAM on Ornith): one generated call; the walker's http.get and three wait variants."""
    cfg = T.TrustConfig()
    assert (cfg.prior_pool, cfg.prior_strength, cfg.follow_temperature, cfg.sharpen_level) == \
        ("generated", 1.0, 0.5, "class")
    acts = [_act("browser.navigate", {"url": "u"}, "backbone"), _act("http.get", {"url": "u"}, "schema_walker"),
            _act("wait", {"seconds": 0.0}, "schema_walker"), _act("wait", {"block": True, "seconds": 0.0}, "schema_walker"),
            _act("wait", {"block": False, "seconds": 0.0}, "schema_walker")]
    lp = [-0.70, -1.09, -4.67, -4.82, -4.84]
    evs = [SimpleNamespace(action=a, predictions=[], feasible=True, extras={"prior_logp": v}) for a, v in zip(acts, lp)]
    flat = T.EarnedTrust(T.TrustConfig(prior_pool="flat", follow_temperature=1.0)).decide(evs, lp, [True] * 5)[0]
    p, info = T.EarnedTrust(cfg).decide(evs, lp, [True] * 5)
    assert flat[0] < 0.6 and sum(flat[2:]) > 0.02
    assert p[0] > 0.9 and sum(p[2:]) < 0.001 and info["prior"]["generated"] == 1


def test_class_level_sharpening_follows_the_generators_majority_operation():
    """Live attempt 5, decision 11: two navigate calls (different URLs) held the largest class mass, split in two."""
    p = [0.239, 0.177, 0.172, 0.168, 0.241, 0.003]
    keys = ["browser.navigate", "discord.get_guild_settings", "discord.get_guild_stats", "discord.list_channels",
            "browser.navigate", "internal.inspect"]
    per_cand = T.sharpen(p, 0.5)
    hier = T.sharpen_classes(p, keys, 0.5)
    split = T.sharpen_classes(p, keys, 0.5, within=False)
    nav = lambda q: q[0] + q[4]  # noqa: E731
    assert nav(per_cand) < 0.6 < 0.7 < nav(hier) == pytest.approx(nav(split))
    assert sum(hier) == pytest.approx(1.0) and sum(split) == pytest.approx(1.0)
    assert split[0] / split[4] == pytest.approx(p[0] / p[4])                        # shares within a class unchanged
    assert hier[0] / hier[4] == pytest.approx((p[0] / p[4]) ** 2)                    # ... or sharpened with the same t
    assert T.sharpen_classes(p, keys, 1.0) == p
    mode = T.sharpen_classes(p, keys, 0.0)
    assert mode[4] == pytest.approx(1.0) and sum(mode) == pytest.approx(1.0)        # the mode class, its mode member
    acts = [_act(k, {"i": i}, "backbone") for i, k in enumerate(keys)]
    evs = [SimpleNamespace(action=a, predictions=[], feasible=True, extras={"prior_logp": 0.0}) for a in acts]
    lp = [math.log(x) for x in p]
    for level in ("class", "class_split"):
        la = T.EarnedTrust(T.TrustConfig(prior_pool="flat", follow_temperature=0.5, sharpen_level=level))
        q, info = la.decide(evs, lp, [True] * 6)
        assert q == pytest.approx(T.sharpen_classes(info["pi_learned"], keys, 0.5, within=level == "class"))
        assert info["sharpen_level"] == level
    with pytest.raises(ValueError):
        T.EarnedTrust(T.TrustConfig(sharpen_level="nope")).decide(evs, lp, [True] * 6)
    q, info = T.EarnedTrust(T.TrustConfig(prior_pool="flat")).decide(evs, lp, [True] * 6)   # the default: class
    assert info["sharpen_level"] == "class" and q[0] + q[4] > 0.7
