"""LA: the workshop environment (eval.workshop) and rule ``calibrated_residual`` in the integrated agent path (tiny
CPU configuration, the real LiveRuntime through ``eval.competence.run_one``).

* the workshop: hidden mechanics fixed per seed, every run declares its attributed goal-relevant outcome (observed
  by the environment, unverified), the verifier signs the objective metric only every ``audit_every`` runs and
  never a single run, the allow-list policy denies anything but the workshop's operations;
* the rule in the real path: every decision records the LA diagnostics, its probabilities are the floored
  KL-bounded tilt of the backbone prior (zero outside the feasible set), the old ``experiment_rate`` bypass never
  runs, outcomes are scored against the reference and the state survives a checkpoint.
"""
from __future__ import annotations

import math
import os

import pytest

from cam_live.contracts import ActionSpec, AuthVerdict, Modality, OutcomeStatus, SimClock
from cam_live.eval import workshop as W


def _act(op, **args):
    return ActionSpec(action_id=f"a{op}{sorted(args.items())}".replace(" ", ""), operation=op, arguments=args,
                      modality=Modality.API)


def test_workshop_mechanics_attribution_and_sparse_audits():
    clock = SimClock()
    comp = W.WorkshopComputer(3, clock, audit_every=3)
    env, policy, ver, task = comp.open("HMX", "3", 3, "o1", max_decisions=10)
    assert W.mechanics(3) == W.mechanics(3) and W.mechanics(3) != W.mechanics(4)
    v0 = ver.verify(task)
    assert ver.check_signature(v0) and v0.value == 0.0
    deny = policy.authorize(_act("sandbox.write", path="x"), task)
    assert deny.verdict == AuthVerdict.DENY
    units = 0.0
    for i, (s, r) in enumerate([("S1", "R1"), ("S2", "R3"), ("S3", "R2"), ("S4", "R4")]):
        a = _act("workshop.run", station=s, recipe=r)
        res = env.execute(a, policy.authorize(a, task))
        assert len(res.expected_outcomes) == 1 and res.expected_outcomes[0].goal_relevant
        clock.advance(2.0)
        o = env.measure(res.expected_outcomes)[0]
        assert o.status == OutcomeStatus.OBSERVED and not o.verified
        units += o.value
        if i == 2:
            at_audit = units
        assert ver.measure(res.expected_outcomes)[0].status == OutcomeStatus.UNOBSERVABLE   # never a single run
        v = ver.verify(task)
        if i < 2:
            assert v.evaluated_at == v0.evaluated_at                                        # between audits
    assert v.value == at_audit and v.evaluated_at > v0.evaluated_at                       # the audit after 3 runs
    m = W.objective_measures(comp.world, "o1")
    assert m["n_runs"] == 4 and m["units"] == units and 0 <= m["mean_quality"] <= 1


@pytest.mark.timeout(900)
def test_calibrated_residual_in_the_runtime_path(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    from cam_live.eval.competence import arm_config, build_arm, run_one
    from cam_live.validation import OffsetClock
    clock = OffsetClock()
    cfg = arm_config("Bp", 0, real=False, sets=["agent.selection_rule=calibrated_residual", "la.experiments=true",
                                                "la.exp_rate=0.3", "agent.proposer_max_new_tokens=24"])
    agent = build_arm("Bp", cfg, str(tmp_path / "agent"), clock)
    comp = W.WorkshopComputer(0, clock, audit_every=2)
    try:
        r = run_one(agent, comp, "HMX", "0", 0, "o-la", str(tmp_path / "obj0"), clock, max_decisions=6, k=6,
                    budget_s=600, learn_budget_s=5.0)
        assert "error" not in r
        recs = [x for x in agent.store.trajectory("o-la") if x.decision is not None]
        assert len(recs) >= 4
        for x in recs:
            d = x.decision
            assert d.exploration == "calibrated_residual" and not d.experiment_id   # no old bypass
            la = d.diagnostics["selection"]["la"]
            eps = float(d.diagnostics["eps_floor"])
            feas = [c.feasible for c in d.candidates]
            assert la["kl"] <= la["kl_budget"] + 1e-9
            from cam_live.predict.trust import sharpen_classes, _class_key
            lc = agent.decider.la.cfg
            base = [0.5 * a + 0.5 * b for a, b in zip(la["pi_experimental"], la["pi0"])] if la["experiment"] \
                else sharpen_classes(la["pi_learned"], [_class_key(c.action) for c in d.candidates],
                                     lc.follow_temperature, within=True)      # class-level pi^(1/t), never experiments
            assert lc.sharpen_level == "class"
            n_f = sum(feas)
            exp = [(1 - eps) * b + (eps / n_f if f else 0.0) for b, f in zip(base, feas)]
            assert max(abs(p - q) for p, q in zip(d.probabilities, exp)) < 1e-9
            assert all(p == 0.0 for p, f in zip(d.probabilities, feas) if not f)
        assert agent.decider.la.summary()["counters"]["decisions"] == len(recs)
        agent.decider.la.refresh(agent.predictions)               # outcomes resolved after the last decision's refresh
        s = agent.decider.la.summary()
        assert s["counters"].get("scored", 0) > 0                 # registered predictions were scored
        if any(".from." in r.query.metric for r in agent.predictions.scoreable()):   # (which runs resolve within six
            assert any(f.endswith("{action}") for f in s["skill"])  # decisions depends on learning under load)
        from cam_live.predict.trust import EarnedTrust
        st = agent._json_state()["la"]                            # part of the agent's checkpoint state
        la2 = EarnedTrust()
        la2.load_state_dict(st)
        assert la2.summary()["skill"] == s["skill"]
    finally:
        agent.close()
        comp.close()


def test_workshop_rate_limit_refuses_inside_the_window():
    clock = SimClock()
    comp = W.WorkshopComputer(1, clock, cooldown_s=150.0)
    env, policy, ver, task = comp.open("HMX", "1", 1, "o2", max_decisions=10)
    a = _act("workshop.run", station="S1", recipe="R1")
    assert policy.authorize(a, task).verdict == AuthVerdict.ALLOW
    env.execute(a, policy.authorize(a, task))                      # 60 s
    b = _act("workshop.run", station="S1", recipe="R2")
    d = policy.authorize(b, task)
    assert d.verdict == AuthVerdict.DENY and d.policy_ids == ["L-WORKSHOP-RATE"] and "retry in" in d.reasons[0]
    from cam_live.runtime.loop import refusal_failure_class
    assert refusal_failure_class(d) == "resource_limit"
    c = _act("workshop.run", station="S2", recipe="R1")
    assert policy.authorize(c, task).verdict == AuthVerdict.ALLOW    # another station is free
    clock.advance(100.0)
    assert policy.authorize(b, task).verdict == AuthVerdict.ALLOW    # the window has passed
