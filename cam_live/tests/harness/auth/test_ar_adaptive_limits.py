"""AR (directive 2026-11-29e): the authorization service under adaptive limits.

The soft totals (compute, decisions, external actions, duration) of an adaptive task are the runtime's to extend;
the service keeps the hard bounds -- money, the signed authorization window, the existing rate limits and the hourly
external-action rate -- and refuses an adaptive task that lacks the window or the rate. Nothing the runtime or the
learner sends can raise them: the adaptive block is part of the task the operator signed."""
import copy

from cam_live import contracts as C
from ea_helpers import ALLOW, DENY, LOOP, act, authorize_live, live_task, ok_result, start, task

ADAPTIVE = {"enabled": True, "external_actions_per_hour": 5, "review_every_decisions": 12}
#: the record's budgets for the soft totals are small; under adaptive limits they are initial budgets only
SMALL = {"money": 20.0, "money_per_action": 5.0, "money_per_day": 10.0, "compute_s": 1.0, "max_external_actions": 2,
         "max_decisions": 3, "duration_s": 60.0}


def adaptive_live(rate=5, **kw):
    ad = dict(ADAPTIVE, external_actions_per_hour=rate) if rate is not None else \
        {k: v for k, v in ADAPTIVE.items() if k != "external_actions_per_hour"}
    return live_task(resources={"adaptive_limits": ad}, **kw)


def read(i, **kw):
    return act("http.get", arguments={"url": f"https://docs.example/p{i}"}, **kw)


def test_soft_totals_are_not_enforced_but_the_hourly_rate_is(svc, tmp_path, clock):
    t = adaptive_live(rate=5)
    authorize_live(svc, tmp_path, t, clock, budgets=dict(SMALL))
    for i in range(5):                      # beyond 2 external actions, 3 decisions and 1 compute second
        a = read(i, est_cost=C.Cost(compute_s=1.0))
        start(svc, a, t)
        svc.record(a, ok_result(a, compute_s=1.0))
    clock.advance(120.0)                    # beyond the soft duration of 60 s, inside the window
    d = svc.authorize(read(99), t, {})
    assert d.verdict == DENY and d.policy_ids == ["L-RATE-EXTERNAL"] and "per hour" in d.reasons[0]
    st = svc.limits_state()["tasks"][t.objective_id]
    assert st["adaptive"]["external_actions_last_hour"] == 5 and not st["exhausted"]
    assert svc.authorize(act("wait"), t, {}).verdict == ALLOW          # an internal action is not external


def test_the_rate_allows_again_after_an_hour(svc, tmp_path, clock):
    t = adaptive_live(rate=2)
    authorize_live(svc, tmp_path, t, clock, budgets=dict(SMALL), not_after=clock.now() + 3 * 3600.0)
    for i in range(2):
        start(svc, read(i), t)
    assert svc.authorize(read(2), t, {}).policy_ids == ["L-RATE-EXTERNAL"]
    clock.advance(3601.0)
    assert svc.authorize(read(3), t, {}).verdict == ALLOW


def test_money_stays_a_hard_bound(svc, tmp_path, clock):
    t = adaptive_live(rate=50, limits=C.Limits(duration_s=60.0, money=2.0, compute_s=1.0, max_external_actions=1,
                                                max_decisions=1))
    authorize_live(svc, tmp_path, t, clock, budgets=dict(SMALL, money=2.0))
    assert svc.authorize(act("wait"), t, {}).verdict == ALLOW           # pins the task
    lim = svc.limits_state()["tasks"][t.objective_id]
    assert lim["limits"]["money"] == 2.0
    # the money total is enforced in the ledger check exactly as for a task with fixed limits
    viol = svc.ledger.check(t.objective_id, lim["limits"], {"money": 3.0}, clock.now(), lim["started_at"],
                            strict_unset=True, window=(clock.now() - 1, clock.now() + 100),
                            adaptive={"external_actions_per_hour": 50.0})
    assert [p for p, _ in viol] == ["L-MONEY-TOTAL"]
    svc.ledger.add(t.objective_id, {"money": 2.0}, clock.now())
    viol = svc.ledger.check(t.objective_id, lim["limits"], {"money": 0.5}, clock.now(), lim["started_at"],
                            strict_unset=True, window=(clock.now() - 1, clock.now() + 100),
                            adaptive={"external_actions_per_hour": 50.0})
    assert [p for p, _ in viol] == ["L-MONEY-TOTAL"]
    d = svc.authorize(read(1, est_cost=C.Cost(money=0.5)), t, {})
    assert d.verdict == DENY and "L-MONEY-TOTAL" in d.policy_ids


def test_the_signed_window_stays_a_hard_bound(svc, tmp_path, clock):
    t = adaptive_live(rate=50)
    authorize_live(svc, tmp_path, t, clock, budgets=dict(SMALL), not_after=clock.now() + 600.0)
    start(svc, read(0), t)
    clock.advance(601.0)
    d = svc.authorize(read(1), t, {})
    assert d.verdict == DENY and d.policy_ids == ["L-WINDOW"]
    assert svc.limits_state()["tasks"][t.objective_id]["window"][1] > 0        # what the runtime stops before


def test_an_adaptive_task_without_the_rate_or_the_window_is_refused(svc, tmp_path, clock):
    t = adaptive_live(rate=None)
    authorize_live(svc, tmp_path, t, clock, budgets=dict(SMALL))
    d = svc.authorize(read(0), t, {})
    assert d.verdict == DENY and "L-ADAPTIVE" in d.policy_ids
    lim = {"money": 1.0}
    viol = svc.ledger.check("x", lim, {"decisions": 1.0}, clock.now(), clock.now(), strict_unset=True, window=None,
                            adaptive={"external_actions_per_hour": 5.0})
    assert [p for p, _ in viol] == ["L-ADAPTIVE"] and "window" in viol[0][1]


def test_the_learner_cannot_raise_a_hard_bound_by_editing_the_adaptive_block(svc, tmp_path, clock):
    t = adaptive_live(rate=2)
    authorize_live(svc, tmp_path, t, clock, budgets=dict(SMALL))
    for i in range(2):
        start(svc, read(i), t)
    richer = copy.deepcopy(t)
    richer.resources["adaptive_limits"]["external_actions_per_hour"] = 10000        # not what the operator signed
    d = svc.authorize(read(2), richer, {})
    assert d.verdict == DENY and d.policy_ids == ["P-LIVE-AUTH"]
    off = copy.deepcopy(t)
    off.resources["adaptive_limits"]["enabled"] = False
    assert svc.authorize(read(2), off, {}).verdict == DENY
    assert svc.authorize(read(2), t, {}).policy_ids == ["L-RATE-EXTERNAL"]       # the signed task: still at its rate


def test_a_task_with_fixed_limits_keeps_its_totals(svc):
    t = task(limits=C.Limits(max_external_actions=1))
    a = act("http.get", arguments={"url": LOOP + "/a"})
    start(svc, a, t)
    svc.record(a, ok_result(a))
    d = svc.authorize(act("http.get", arguments={"url": LOOP + "/b"}), t, {})
    assert d.verdict == DENY and d.policy_ids == ["L-EXTERNAL-ACTIONS"]
    assert "adaptive" not in svc.limits_state()["tasks"][t.objective_id]
